"""Training and the random forests in the cloud: one Vertex AI custom job per run (GPU) or per
forest (CPU, its years one after the other), each running cloud/job.sh.

`uv run blst full` runs the steps in this order: image, upload, submit --watch, fetch. By hand,
from the repository root: `uv run cloud/submit.py <step>`, also status and clean. Every step
prints its gcloud commands and runs them only with --yes. Project, region and bucket come
from BLST_PROJECT, BLST_REGION and BLST_BUCKET (cloud/env.sh), the settings file from
BLST_CONFIG like for blst.
"""

import hashlib
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Annotated, NoReturn

import typer
import yaml

from blst.inputs import SOURCE
from blst.paths import STATIC_LAYERS
from blst.report import commit
from blst.settings import Settings, load

REPO = Path(__file__).resolve().parents[1]
REPOSITORY = "blst"  # Artifact Registry repository of the training image
ACTIVE = "(JOB_STATE_QUEUED JOB_STATE_PENDING JOB_STATE_RUNNING)"
GPU_MACHINE = "g2-standard-8"  # one NVIDIA L4
# A forest grows its trees on all cores, about 4 GB at peak: high-CPU N2, available for training
# in every region with a quota of its own (Number of N2 CPUs for training).
CPU_MACHINE = "n2-highcpu-32"
TIMEOUT = "43200s"  # 12 hours: ends a job that hangs; Vertex AI alone would wait 7 days

# gcloud's download of a large file in slices can hang at the end (seen on macOS): one stream.
os.environ.setdefault("CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_THRESHOLD", "0")

app = typer.Typer(no_args_is_help=True, add_completion=False)
Project = Annotated[str | None, typer.Option(envvar="BLST_PROJECT", help="Project id.")]
Region = Annotated[str | None, typer.Option(envvar="BLST_REGION", help="Region of all parts.")]
Bucket = Annotated[str | None, typer.Option(envvar="BLST_BUCKET", help="Bucket, no gs://.")]
Prefix = Annotated[str | None, typer.Option(help="Bucket folder (default: data root's name).")]
Yes = Annotated[bool, typer.Option("--yes", help="Run the commands, not only print them.")]


def stop(message: str) -> NoReturn:
    """End the step with a message, no traceback."""
    typer.echo(message, err=True)
    raise typer.Exit(2)


def required(**values: str | None) -> None:
    """Stop with one message naming every missing project, region or bucket."""
    if missing := [f"--{k} or BLST_{k.upper()}" for k, v in values.items() if not v]:
        stop(f"missing: {', '.join(missing)}")


def settings() -> tuple[Settings, str]:
    """Settings, and their file as a path inside the image (relative to the repository)."""
    file = Path(os.environ.get("BLST_CONFIG", "config/full.yaml")).resolve()
    if not file.is_relative_to(REPO / "config"):
        stop("the settings file must lie in config/, which the image holds")
    return load([file]), file.relative_to(REPO).as_posix()


def folder(cfg: Settings, bucket: str, prefix: str | None) -> tuple[str, str]:
    """Name of the bucket folder (also the jobs' label) and its gs:// address."""
    name = prefix or Path(cfg.data).name
    return name, f"gs://{bucket}/{name}"


def run(cmd: list[str], yes: bool) -> None:
    """Print a command; run it with --yes."""
    print("$", shlex.join(cmd))
    if yes:
        subprocess.run(cmd, check=True)


def query(cmd: list[str]) -> list[str]:
    """Run a read-only command and return its output words; no matching object gives none."""
    print("$", shlex.join(cmd))
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode and "matched no objects" not in done.stderr:
        stop(done.stderr.strip())
    return done.stdout.split()


def spec_file(spec: dict) -> str:
    """Write a YAML spec to a temporary file, print it and return the file's path."""
    text = yaml.safe_dump(spec, sort_keys=False)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(text)
    print(f"# {f.name}\n{text}", end="")
    return f.name


def image_uri(project: str, region: str) -> str:
    """The image of the current code and config, tagged by a hash of what the Dockerfile copies."""
    files = [REPO / f for f in ("pyproject.toml", "uv.lock", "cloud/Dockerfile", "cloud/job.sh")]
    files += sorted(
        p
        for part in ("src", "config")
        for p in (REPO / part).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(REPO).as_posix().encode() + path.read_bytes())
    return f"{region}-docker.pkg.dev/{project}/{REPOSITORY}/train:{digest.hexdigest()[:12]}"


def job_inputs(cfg: Settings) -> list[Path]:
    """Everything `blst train` and the forests read from the data tree (blst.inputs,
    blst.patches, blst.reference); no raw/."""
    p = cfg.paths
    # The per-overpass folders, as the parent of any file in them.
    folders = [p.landsat("_"), p.sentinel2("_"), p.shadows("_"), p.valid("_"), p.positions]
    static = [
        p.static(layer, vintage)
        for layer in STATIC_LAYERS  # the horizon layers serve stage 14 only
        for vintage in cfg.static.vintages[SOURCE[layer]]
    ]
    return [p.overpasses, p.weather, *(f.parent for f in folders), *static]


def forests(cfg: Settings) -> list[str]:
    """The random forests: the reference methods that run in the cloud."""
    return [name for name in cfg.reference_names if name.startswith("forest-")]


def forest_years(cfg: Settings) -> list[int]:
    """Years a forest predicts: those the Snakefile asks of every reference method."""
    return [*cfg.stages.comparison.check_years, *cfg.stages.comparison.test_years]


def commands(cfg: Settings, job: str) -> list[str]:
    """blst's arguments for each command of a job: a run's training or a forest's years."""
    if job in cfg.runs:
        return [f"stage train {job}"]
    return [f"stage reference {job} {year}" for year in forest_years(cfg)]


def targets(cfg: Settings, job: str) -> list[Path]:
    """The job's outputs that Snakemake waits for: a run's model, a forest's predictions."""
    if job in cfg.runs:
        return [cfg.paths.model(job)]
    return [cfg.paths.predictions(job, year) for year in forest_years(cfg)]


def finished(base: str) -> set[str]:
    """Jobs whose list of outputs is in the bucket (job.sh copies it last)."""
    return {
        line.split("/")[-1] for line in query(["gcloud", "storage", "ls", f"{base}/out/done/*"])
    }


def job_spec(
    image: str, base: str, job: str, commands: list[str], config: str, pool: dict, spot: bool
) -> dict:
    """CustomJobSpec of one job: one machine running cloud/job.sh on the mounted bucket."""
    args = [f"/gcs/{base.removeprefix('gs://')}", job, *commands]
    container = {"imageUri": image, "args": args}
    gpus = pool["machineSpec"].get("acceleratorCount", 0)  # job.sh stops if it sees fewer
    container["env"] = [
        {"name": "BLST_COMMIT", "value": commit()},  # no repository in the image
        {"name": "BLST_CONFIG", "value": config},
        {"name": "BLST_GPUS", "value": str(gpus)},
    ]
    return {
        "workerPoolSpecs": [pool | {"replicaCount": 1, "containerSpec": container}],
        "scheduling": {"strategy": "SPOT" if spot else "STANDARD", "timeout": TIMEOUT},
    }


@app.command()
def image(project: Project = None, region: Region = None, yes: Yes = False) -> None:
    """Build the training image with Cloud Build and push it to Artifact Registry."""
    required(project=project, region=region)
    uri = image_uri(project, region)
    describe = ["gcloud", "artifacts", "docker", "images", "describe", uri, f"--project={project}"]
    if yes and not subprocess.run(describe, capture_output=True).returncode:
        print(f"image: {uri} is built")
        return
    step = {"name": "gcr.io/cloud-builders/docker", "env": ["DOCKER_BUILDKIT=1"]}
    step["args"] = ["build", "-f", "cloud/Dockerfile", "-t", uri, "."]
    config = spec_file({"steps": [step], "images": [uri]})
    cmd = ["gcloud", "builds", "submit", str(REPO), f"--config={config}"]
    cmd += [f"--project={project}", f"--region={region}", "--machine-type=e2-highcpu-8"]
    run([*cmd, "--timeout=2h"], yes)


@app.command()
def upload(bucket: Bucket = None, prefix: Prefix = None, yes: Yes = False) -> None:
    """Mirror the jobs' inputs of the data tree into <prefix>/data/ of the bucket."""
    required(bucket=bucket)
    cfg, _ = settings()
    inputs = job_inputs(cfg)
    if missing := [str(p) for p in inputs if not p.exists()]:
        stop(f"run the stages up to patches first, missing: {missing}")
    files = [f for p in inputs for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file()]
    print(f"upload: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e9:.2f} GB")
    dest = f"{folder(cfg, bucket, prefix)[1]}/data"
    single: dict[Path, list[str]] = {}
    for path in inputs:
        rel = path.relative_to(cfg.paths.root)
        if path.is_dir():
            sync = ["gcloud", "storage", "rsync", "--recursive"]
            run([*sync, "--delete-unmatched-destination-objects", str(path), f"{dest}/{rel}"], yes)
        else:
            single.setdefault(rel.parent, []).append(str(path))
    for parent, paths in single.items():
        target = dest if parent == Path(".") else f"{dest}/{parent.as_posix()}"
        run(["gcloud", "storage", "cp", *paths, f"{target}/"], yes)


@app.command()
def submit(
    names: Annotated[list[str] | None, typer.Argument(help="Runs or forests.")] = None,
    stage: Annotated[
        list[str] | None,
        typer.Option(help="Instead of names: development, comparison, maps, reference."),
    ] = None,
    project: Project = None,
    region: Region = None,
    bucket: Bucket = None,
    prefix: Prefix = None,
    machine: Annotated[
        str | None, typer.Option(help=f"Default {GPU_MACHINE} for runs, {CPU_MACHINE} for forests.")
    ] = None,
    accelerator: Annotated[str, typer.Option(help="GPU type of a run.")] = "NVIDIA_L4",
    gpus: Annotated[int, typer.Option(help="GPUs per run; 0 for a CPU-only test.")] = 1,
    spot: Annotated[bool, typer.Option(help="Spot VMs: cheaper, may restart.")] = True,
    disk_gb: Annotated[int, typer.Option(help="Boot disk (GB), holds the copied inputs.")] = 100,
    jobs: Annotated[
        int, typer.Option(envvar="BLST_JOBS", help="Jobs at once, within the quota.")
    ] = 4,
    watch: Annotated[int, typer.Option(help="Top up every this many minutes; 0: once.")] = 0,
    yes: Yes = False,
) -> None:
    """One job per run or forest whose outputs are missing, locally and in the bucket."""
    required(project=project, region=region, bucket=bucket)
    cfg, config = settings()
    if stage:
        names = [r.name for r in cfg.runs.values() if r.stage in stage]
        names += forests(cfg) if "reference" in stage else []
    if not names or not set(names) <= {*cfg.runs, *forests(cfg)}:
        stop(f"name runs or forests, or a --stage, not {names or stage}")
    names = [n for n in names if not all(p.exists() for p in targets(cfg, n))]
    label, base = folder(cfg, bucket, prefix)
    uri = image_uri(project, region)
    disk = {"bootDiskType": "pd-ssd", "bootDiskSizeGb": disk_gb}

    def pool(job: str) -> dict:
        if job not in cfg.runs:
            return {"machineSpec": {"machineType": machine or CPU_MACHINE}, "diskSpec": disk}
        spec = {"machineType": machine or GPU_MACHINE}
        if gpus:
            spec |= {"acceleratorType": accelerator, "acceleratorCount": gpus}
        return {"machineSpec": spec, "diskSpec": disk}

    where = [f"--project={project}", f"--region={region}"]
    listing = ["gcloud", "ai", "custom-jobs", "list", *where]
    listing += [f"--filter=labels.blst_prefix={label} AND state:{ACTIVE}"]
    if yes:  # stops if the image of this code is not built: run `image` first
        query(["gcloud", "artifacts", "docker", "images", "describe", uri, f"--project={project}"])
    submitted: set[str] = set()  # a job that failed is not sent again by --watch
    while True:
        if yes:
            done = finished(base)
            active = set(query([*listing, "--format=value(labels.blst_job)"]))
        else:
            print("# without --yes, not asked: finished jobs in the bucket, active jobs")
            done, active = set(), set()
        pending = [n for n in names if n not in done | active | submitted]
        print(f"submit: {len(pending)} pending, {len(active)} active, {len(done)} finished")
        for name in pending[: max(jobs - len(active), 0) if yes else None]:
            cmd = ["gcloud", "ai", "custom-jobs", "create", *where, f"--display-name=blst-{name}"]
            cmd += [f"--labels=blst_prefix={label},blst_job={name}"]
            spec = job_spec(uri, base, name, commands(cfg, name), config, pool(name), spot)
            run([*cmd, f"--config={spec_file(spec)}"], yes)
            submitted.add(name)
        if not (yes and watch and (pending or active)):
            break
        time.sleep(watch * 60)
    if yes and watch and (left := sorted(set(names) - finished(base))):
        stop(f"not finished, see `status`: {left}; submit again sends them again")


@app.command()
def status(
    project: Project = None,
    region: Region = None,
    bucket: Bucket = None,
    prefix: Prefix = None,
    yes: Yes = False,
) -> None:
    """The jobs of this bucket folder and their states."""
    required(project=project, region=region, bucket=bucket)
    cfg, _ = settings()
    label = folder(cfg, bucket, prefix)[0]
    cmd = ["gcloud", "ai", "custom-jobs", "list", f"--project={project}", f"--region={region}"]
    fields = "table(labels.blst_job,state,createTime,endTime,name.basename():label=ID)"
    run([*cmd, f"--filter=labels.blst_prefix={label}", f"--format={fields}"], yes)


@app.command()
def fetch(bucket: Bucket = None, prefix: Prefix = None, yes: Yes = False) -> None:
    """Copy the outputs of finished jobs into the local data tree, Snakemake's targets last."""
    required(bucket=bucket)
    cfg, _ = settings()
    base = folder(cfg, bucket, prefix)[1]
    root = cfg.paths.root
    if not yes:
        print("# without --yes, not asked: finished jobs whose outputs are not local; each <job>:")
        print(f"$ gcloud storage cat {base}/out/done/<job>")
        print(f"$ gcloud storage cp {base}/out/<listed files> {root}/<their folder>/")
        return
    names = sorted(finished(base) & {*cfg.runs, *forests(cfg)})
    names = [n for n in names if not all(p.exists() for p in targets(cfg, n))]
    for name in names:
        listed = query(["gcloud", "storage", "cat", f"{base}/out/done/{name}"])
        last = {p.relative_to(root).as_posix() for p in targets(cfg, name)}
        for files in ([f for f in listed if f not in last], [f for f in listed if f in last]):
            by_folder: dict[Path, list[str]] = {}
            for file in files:
                by_folder.setdefault(root / Path(file).parent, []).append(f"{base}/out/{file}")
            for local, sources in by_folder.items():
                local.mkdir(parents=True, exist_ok=True)
                run(["gcloud", "storage", "cp", *sources, f"{local}/"], yes)
    print(f"fetch: {len(names)} jobs; the chain goes on from their outputs")


@app.command()
def clean(bucket: Bucket = None, prefix: Prefix = None, yes: Yes = False) -> None:
    """Delete the bucket folder, inputs and results; refuses while a finished job is not fetched."""
    required(bucket=bucket)
    cfg, _ = settings()
    base = folder(cfg, bucket, prefix)[1]
    if yes:
        jobs = finished(base) & {*cfg.runs, *forests(cfg)}
        if left := sorted(n for n in jobs if not all(p.exists() for p in targets(cfg, n))):
            stop(f"fetch first, not local yet: {left}")
    run(["gcloud", "storage", "rm", "--recursive", f"{base}/"], yes)


if __name__ == "__main__":
    app()
