#!/usr/bin/env bash
# Guided setup: ./setup.sh [demo|use|full]
# demo: the Python environment and the demo run on a small part of Berlin.
# use:  the environment and the maps of a year from the published models, without training.
# full: the environment, the sources that need an account or a file, and the Google Cloud
#       project that trains the networks and the random forests.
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

mode=${1:-}
while [[ $mode != demo && $mode != use && $mode != full ]]; do
    echo "demo: the chain on a small part of Berlin; use: maps of a year from the published"
    echo "models; full: the whole thesis run with training in the cloud."
    read -r -p "[demo/use/full] " mode
done

step "Python environment"
if ! command -v uv >/dev/null; then
    echo "uv is missing. Install it (https://docs.astral.sh/uv/getting-started/installation/)"
    echo "and start this script again."
    exit 1
fi
echo "uv installs Python $(cat .python-version) and the pinned packages of uv.lock into .venv/"
offer uv sync
uv run blst --help >/dev/null && echo "blst is ready: uv run blst --help lists the stages"

if [[ $mode == demo ]]; then
    step "Demo data"
    if [[ -d data-demo/raw ]]; then
        echo "data-demo/raw is there ($(du -sh data-demo/raw | cut -f1)): the demo runs offline."
    elif [[ -n $DEMO_DATA_URL ]]; then
        echo "The demo reads a small package of the real sources (about 0.9 GB)."
        if ask "Download it to data-demo/raw?"; then
            mkdir -p data-demo
            curl --fail --location "$DEMO_DATA_URL" | tar -xz -C data-demo
        fi
    else
        echo "data-demo/raw is missing and the data release is not published yet."
        echo "Without it the demo fetches its sources itself and needs what the full run needs."
    fi

    step "Demo run"
    echo "The plan, without computing anything:"
    echo "  uv run snakemake everything --configfile config/demo.yaml -n"
    echo "The run (53 steps, about 10 minutes on a laptop with a GPU). Every stage says what"
    echo "it does, what it reads, which rule a check fixed, and what came out:"
    offer uv run snakemake everything --configfile config/demo.yaml

    step "Tidy up"
    echo "The run left about 3 GB of intermediate files in data-demo. The tables and the"
    echo "reports of the stages (data-demo/results) are all the demo is for:"
    if [[ -n $DEMO_DATA_URL ]]; then
        offer uv run blst clean --config config/full.yaml --config config/demo.yaml --tables-only
    else
        offer uv run blst clean --config config/full.yaml --config config/demo.yaml --tables-only --keep-raw
    fi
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

if [[ $mode == use ]]; then
    step "Sources"
    cds
    step "Maps of a year from the published models"
    echo "The models are fetched, nothing is trained; a GPU is used if there is one. The sources"
    echo "of the year are fetched, the maps are written for every Landsat overpass with a"
    echo "Sentinel-2 partner, and the map checks say how far the maps agree with Landsat."
    read -r -p "Year (May to September must be over): " year
    [[ $year =~ ^20[0-9]{2}$ ]] || { echo "Not a year: $year"; exit 1; }
    file=config/year-$year.yaml
    printf 'extends: use.yaml\ndata: data-%s\nperiod:\n  years: [%s]\n  end: %s-09-30\n' \
        "$year" "$year" "$year" > "$file"
    echo "Wrote $file (years before 2024: see the note on building models in config/use.yaml)."
    offer uv run snakemake products --configfile "$file"
    echo "Maps: data-$year/maps/. Series and checks: data-$year/results/."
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
    echo "for Urban Development, Building and Housing supplies them on request (README.md)."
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
export BLST_PROJECT=$project BLST_REGION=$region BLST_BUCKET=$bucket
EOF
echo "Wrote cloud/env.sh with project, region and bucket."

step "The full run, in this order"
cat <<EOF
  uv run snakemake data/reports/patches.json     # data stages, local
  source cloud/env.sh
  uv run cloud/submit.py image --yes             # build the training image
  uv run cloud/submit.py upload --yes            # what training reads, into the bucket
  uv run cloud/submit.py submit --stage development --jobs $gpus --watch 10 --yes
  uv run cloud/submit.py fetch --yes             # models and curves back
  uv run snakemake development                   # results/development_*.csv decide the training block
  # the same three lines for --stage comparison, maps and reference, then:
  uv run snakemake                               # evaluation of the check year
  uv run snakemake test                          # the test year, once
  uv run snakemake products                      # maps, series, checks
  uv run cloud/submit.py clean --yes             # empty the bucket
Every cloud step prints what it would do when --yes is left out.
EOF
