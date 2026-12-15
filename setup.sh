#!/usr/bin/env bash
# Guided setup: ./setup.sh asks what you want to do, prepares it and names the one command
# that runs it.
#   1 demo      the whole chain on a small part of Berlin
#   2 maps      the maps of one summer from the published models, without training
#   3 full run  everything of the thesis; prepares the sources that need an account or a
#               file and the Google Cloud project that trains the networks
# Nothing is installed or created without a question first.
set -euo pipefail
cd "$(dirname "$0")"

DEMO_DATA_URL="" # archive of data-demo/raw, set with the data release
LOD_ARCHIVES=(LoD1_2017.zip LoD2_BE_1_33_2021.zip LoD2_2022.zip)
SERVICES=(aiplatform artifactregistry cloudbuild compute storage cloudquotas)

step() { printf '\n== %s\n' "$*"; }
ask() {
    local reply
    read -r -p "$1 [y/N] " reply
    [[ $reply == [yY]* ]]
}
# Show a command and run it on a yes.
offer() {
    printf '  $ %s\n' "$*"
    if ask "  Run it?"; then "$@"; else echo "  skipped"; fi
}

echo "What do you want to do?"
echo "  1  demo      the whole chain on a small part of Berlin, about 10 minutes"
echo "  2  maps      the maps of one summer from the published models, without training"
echo "  3  full run  everything of the thesis, with training in the cloud"
mode=
while [[ $mode != [123] ]]; do read -r -p "Type 1, 2 or 3 and press Enter: " mode; done

step "Python environment"
if ! command -v uv >/dev/null; then
    echo "uv is missing. Install it (https://docs.astral.sh/uv/getting-started/installation/)"
    echo "and start this script again."
    exit 1
fi
echo "uv installs Python $(cat .python-version) and the pinned packages of uv.lock into .venv/"
if ! ask "Install it (uv sync)?"; then
    echo "Nothing installed. Without the environment no command runs; start this script again."
    exit 0
fi
uv sync
uv run blst --help >/dev/null && echo "blst is ready."

if [[ $mode == 1 ]]; then
    step "Demo data"
    if [[ -d data-demo/raw ]]; then
        echo "data-demo/raw is there ($(du -shL data-demo/raw | cut -f1)): the demo runs offline."
    elif [[ -n $DEMO_DATA_URL ]]; then
        echo "The demo reads a small package of the real sources (about 0.9 GB)."
        if ask "Download it to data-demo/raw?"; then
            mkdir -p data-demo
            curl --fail --location "$DEMO_DATA_URL" | tar -xz -C data-demo
        fi
    else
        echo "The demo data (0.9 GB, a small package of the real sources) is published with the"
        echo "data release of the thesis, which is not out yet. Until then the author hands it"
        echo "over on request; unpack it to data-demo/raw and start this script again."
        exit 1
    fi

    step "Ready"
    echo "The demo runs every stage on real data of inner Berlin, with training cut to two"
    echo "epochs: it shows what the chain does, its numbers say nothing about the method."
    echo "Each stage says what it does, what it reads and what came out. At the end the run"
    echo "tidies up: the result tables (data-demo/results) and the season-mean maps"
    echo "(data-demo/maps) stay, next to the demo data."
    echo "Start it with:"
    echo
    echo "  uv run blst demo"
    exit 0
fi

cds() {
    if [[ -f ~/.cdsapirc || -n ${CDSAPI_KEY:-} ]]; then
        echo "Copernicus Climate Data Store: credentials found."
    else
        echo "ERA5-Land needs a free account of the Copernicus Climate Data Store; its key goes"
        echo "to ~/.cdsapirc (https://cds.climate.copernicus.eu/how-to-api)."
    fi
    echo "Landsat and Sentinel-2 (Planetary Computer) and the Berlin geoportal need no account."
    echo "Free disk space here: $(df -h . | awk 'NR==2 {print $4}')."
}

if [[ $mode == 2 ]]; then
    step "Sources"
    cds

    step "Ready"
    echo "The models are fetched, nothing is trained; a GPU is used if there is one. The command"
    echo "asks for the year, fetches its sources and writes a map for every Landsat overpass with"
    echo "a Sentinel-2 partner to data-<year>/maps. The models are published with the thesis;"
    echo "until then the command says so and stops. Start it with:"
    echo
    echo "  uv run blst maps"
    exit 0
fi

step "Sources that need a file or an account"
missing=()
for archive in "${LOD_ARCHIVES[@]}"; do
    [[ -f data/provided/$archive ]] || missing+=("$archive")
done
if ((${#missing[@]})); then
    echo "Missing in data/provided/: ${missing[*]}"
    echo "The earlier building models of Berlin are not on the geoportal; the Senate Department"
    echo "for Urban Development, Building and Housing supplies them on request (README.md,"
    echo "Licence and data)."
else
    echo "data/provided/ holds the three earlier building models."
fi
cds

step "Google Cloud: training and random forests"
if ! command -v gcloud >/dev/null; then
    echo "The gcloud CLI is missing (https://cloud.google.com/sdk/docs/install)."
    echo "Install it, run 'gcloud auth login' and start this script again."
    exit 1
fi
account=$(gcloud config get-value account 2>/dev/null)
[[ -n $account ]] || { echo "Not signed in: run 'gcloud auth login' first."; exit 1; }
echo "Signed in as $account. GPUs need a paid billing account; a free trial has none."
read -r -p "Project id (new or existing): " project
read -r -p "Region [europe-west4]: " region
region=${region:-europe-west4}
read -r -p "Bucket name [$project-run]: " bucket
bucket=${bucket:-$project-run}

if gcloud projects describe "$project" >/dev/null 2>&1; then
    echo "Project $project exists."
else
    offer gcloud projects create "$project"
    if ! gcloud projects describe "$project" >/dev/null 2>&1; then
        echo "There is no project $project: nothing more to set up. Start this script again"
        echo "when you want to create it."
        exit 0
    fi
fi
if [[ $(gcloud billing projects describe "$project" --format='value(billingEnabled)' 2>/dev/null) != True ]]; then
    echo "The project has no billing account yet. Your billing accounts:"
    gcloud billing accounts list --format='table(name.basename(),displayName,open)'
    read -r -p "Billing account id: " billing
    offer gcloud billing projects link "$project" --billing-account="$billing"
fi
offer gcloud services enable "${SERVICES[@]/%/.googleapis.com}" --project="$project"
offer gcloud artifacts repositories create blst --repository-format=docker \
    --location="$region" --project="$project"
offer gcloud storage buckets create "gs://$bucket" --project="$project" --location="$region" \
    --uniform-bucket-level-access --enable-hierarchical-namespace --soft-delete-duration=0
number=$(gcloud projects describe "$project" --format='value(projectNumber)')
offer gcloud projects add-iam-policy-binding "$project" --condition=None \
    --member="serviceAccount:$number-compute@developer.gserviceaccount.com" \
    --role=roles/cloudbuild.builds.builder
# The jobs read and write the bucket as Vertex AI's custom code account; a bucket with
# folders needs the folder rights of this role. The account exists after the first job.
offer gcloud storage buckets add-iam-policy-binding "gs://$bucket" \
    --member="serviceAccount:service-$number@gcp-sa-aiplatform-cc.iam.gserviceaccount.com" \
    --role=roles/storage.objectUser

echo "Quota: a new project has no GPU for training. One run needs one NVIDIA L4, a random"
echo "forest 32 N2 CPUs; the requests are decided by Google, often within hours."
read -r -p "Runs at once [5]: " gpus
gpus=${gpus:-5}
request() {
    offer gcloud quotas preferences create --service=aiplatform.googleapis.com \
        --project="$project" --billing-project="$project" --dimensions="region=$region" \
        --quota-id="$1" --preferred-value="$2" --preference-id="$3-$region" --email="$account" \
        --justification="Training of small U-Nets, one L4 per run; random forests on CPUs."
}
request CustomModelTrainingL4GPUsPerProjectPerRegion "$gpus" l4
request CustomModelTrainingPreemptibleL4GPUsPerProjectPerRegion "$gpus" l4-spot
request CustomModelTrainingN2CPUsPerProjectPerRegion 96 n2-cpus

cat >cloud/env.sh <<EOF
export BLST_PROJECT=$project BLST_REGION=$region BLST_BUCKET=$bucket BLST_JOBS=$gpus
EOF
echo "Wrote cloud/env.sh with project, region, bucket and runs at once."

step "Ready"
echo "The full run goes part by part: data, development, comparison, test year, maps. The"
echo "command shows where the run stands and asks before it starts the next part; training"
echo "runs as jobs in the project above. Start it, and go on later, with:"
echo
echo "  uv run blst full"
