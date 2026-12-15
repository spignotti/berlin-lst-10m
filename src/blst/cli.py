"""blst demo | maps | full | overview: the chain for a person. No command takes an option;
what is open is asked. Snakemake calls the stages one by one as `blst stage <name>`."""

import importlib
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import NoReturn
from urllib.request import Request, urlopen

import typer

from blst import narrate, report
from blst.settings import Settings, load

app = typer.Typer(no_args_is_help=True, add_completion=False)
stage = typer.Typer()
app.add_typer(stage, name="stage", hidden=True)

DEMO, FULL, USE = "config/demo.yaml", "config/full.yaml", "config/use.yaml"
# The parts of the full run: what it does, its Snakemake target, the stages whose runs
# train in the cloud, the reports that mark it finished.
PARTS = {
    "data": ("fetches the sources and cuts the training patches", "data", [], ["describe"]),
    "development": (
        "trains the development runs and compares the training settings",
        "development",
        ["development"],
        ["evaluate-development"],
    ),
    "comparison": (
        "trains one network per variant and fold and the random forests, then evaluates "
        "the check year",
        "all",
        ["comparison", "reference"],
        ["evaluate"],
    ),
    "test": ("opens the test year, once", "test", [], ["evaluate-test"]),
    "maps": (
        "trains the map models and writes the maps, their series and checks",
        "products",
        ["maps"],
        ["series", "map-checks"],
    ),
}


def stop(message: str) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(1)


def use(config: str, year: int | None = None) -> Settings:
    """Choose the settings of this command; the chain and its stages read the choice from
    the environment."""
    os.environ["BLST_CONFIG"] = config
    if year:
        os.environ["BLST_YEAR"] = str(year)
    return load()


def chain(target: str) -> None:
    """Run the chain up to a target. Snakemake's own log is muted: the stages say what they
    do. greedy: the default scheduler ships a solver binary that does not run on Apple
    silicon. The run gives way to everything else on the machine: low priority, and half the
    cores where a stage would take them all (the horizon)."""
    env = os.environ | {"NUMBA_NUM_THREADS": str(max(1, (os.cpu_count() or 2) // 2))}
    command = [
        "nice",
        "-n",
        "10",
        sys.executable,
        "-m",
        "snakemake",
        "--cores=1",
        "--scheduler=greedy",
        "--quiet=all",
    ]
    try:
        # A run that was stopped leaves its lock and half-written files behind.
        subprocess.run([*command, "--unlock"], capture_output=True)
        failed = subprocess.run([*command, "--rerun-incomplete", target], env=env).returncode
    except KeyboardInterrupt:
        stop("\n\nStopped. The same command goes on where it stopped.")
    if failed:
        stop("\nThe run stopped. The same command goes on where it stopped.")


def tidy(cfg: Settings, ask: bool = False) -> None:
    """The last stage: downloads and intermediate files go, the products stay."""
    narrate.header(cfg, "tidy")
    root = cfg.paths.root
    delete, keep = narrate.leftovers(cfg)
    files = [f for d in delete for f in ([d] if d.is_file() else d.rglob("*")) if f.is_file()]
    gb = sum(f.stat().st_size for f in files) / 1e9
    kept = ", ".join(str(p.relative_to(root)) for p in keep)
    removed = ", ".join(dict.fromkeys(p.relative_to(root).parts[0] for p in delete))
    if ask:
        narrate.block("keeps", kept)
        narrate.block("deletes", removed)
        if not typer.confirm(f"  Delete these {gb:.1f} GB? They can only be computed again"):
            return
    for path in delete:
        shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
    report.write(cfg, "tidy", {"kept": kept, "removed": removed, "removed_gb": gb})


def needs_weather_account() -> None:
    if not (Path.home() / ".cdsapirc").exists() and "CDSAPI_KEY" not in os.environ:
        stop("ERA5-Land needs the key of a free Copernicus account: ./setup.sh says where it goes")


@app.command()
def demo() -> None:
    """The whole chain on a small part of Berlin, ten to fifteen minutes on a laptop."""
    cfg = use(DEMO)
    if not cfg.paths.raw.exists():
        stop(f"{cfg.paths.raw} is missing: ./setup.sh fetches the demo data")
    if cfg.paths.report("tidy").exists():  # a finished run: this one starts from nothing
        shutil.rmtree(cfg.paths.results)
    narrate.banner(cfg)
    chain("everything")
    tidy(cfg)
    narrate.result(cfg)


@app.command()
def maps() -> None:
    """Maps of one summer from the published models, without training."""
    first, last = load([FULL]).period.years[0], date.today().year
    year = typer.prompt(f"Which summer ({first} or later, its September must be over)", type=int)
    if not first <= year <= last or date(year, 9, 30) >= date.today():
        stop(f"{year}: give a year from {first} on whose September is over")
    cfg = use(USE, year)
    if cfg.paths.report("tidy").exists():
        stop(f"the maps of {year} are in {cfg.paths.root}/maps; delete the folder to start over")
    source = str(cfg.models).rstrip("/")
    run = next(r.name for r in cfg.runs.values() if r.stage == "maps")
    try:
        urlopen(Request(f"{source}/{run}/config.yaml", method="HEAD"), timeout=30)
    except OSError:
        stop(f"the trained models are not published yet ({source}): nothing was fetched")
    needs_weather_account()
    narrate.banner(cfg)
    chain("products")
    tidy(cfg)
    narrate.result(cfg)


@app.command()
def full() -> None:
    """The run of the thesis, part by part: shows where it stands and asks before the next."""
    from blst.sources.geoportal import LOD_ARCHIVES

    cfg = use(FULL)
    if cfg.paths.report("tidy").exists():
        print("  The run is finished and tidied.")
        return narrate.result(cfg)
    # Project, region and bucket as ./setup.sh wrote them; without them training is local.
    file = Path("cloud/env.sh")
    words = file.read_text().split() if file.exists() else []
    cloud = dict(w.split("=", 1) for w in words if "=" in w)
    done = {n: all(cfg.paths.report(m).exists() for m in part[3]) for n, part in PARTS.items()}
    name = next((n for n in PARTS if not done[n]), None)
    print()
    for n, part in PARTS.items():
        narrate.block("done" if done[n] else "next" if n == name else "then", f"{n}: {part[0]}")
    if cloud:
        narrate.block("", f"training runs as jobs in the cloud project {cloud['BLST_PROJECT']}")
    else:
        narrate.block(
            "", "no cloud project is set up (./setup.sh, choice 3): training runs on this machine"
        )
    if name is None:
        tidy(cfg, ask=True)
        return narrate.result(cfg)
    _, target, trained, _ = PARTS[name]
    if name == "data":
        needs_weather_account()
        archives = [a for v, a in LOD_ARCHIVES.items() if v in cfg.static.vintages["buildings"]]
        if missing := [a for a in archives if not (cfg.paths.provided / a).exists()]:
            stop(
                f"missing in {cfg.paths.provided}: {', '.join(missing)} (README, Licence and data)"
            )
    if done["data"] and cfg.paths.raw.exists() and not cfg.offline:
        files = [f for f in cfg.paths.raw.rglob("*") if f.is_file()]
        gb = sum(f.stat().st_size for f in files) / 1e9
        narrate.block("", f"the downloads in {cfg.paths.raw} ({gb:.0f} GB) are no longer needed")
        if typer.confirm("  Delete them? A data stage that runs again fetches its part again"):
            shutil.rmtree(cfg.paths.raw)
    if name == "comparison":
        narrate.block(
            "",
            "the comparison trains with the `training` block of config/full.yaml: set it "
            f"first from {cfg.paths.results}/development_adoption.csv",
        )
    if not typer.confirm(f"\n  Start {name}?"):
        return
    if trained and cloud:
        # Image, inputs up, one job per run (waits for them), results back.
        jobs = ["submit", *(f"--stage={s}" for s in trained), "--watch=10"]
        for step in (["image"], ["upload"], jobs, ["fetch"]):
            command = [sys.executable, "cloud/submit.py", *step, "--yes"]
            if subprocess.run(command, env=os.environ | cloud).returncode:
                stop("\nThe cloud step stopped. `uv run blst full` goes on where it stopped.")
    chain(target)
    full()


@app.command()
def overview() -> None:
    """A finished run again: every stage with what it produced, and the result."""
    choices = [(DEMO, None), (FULL, None)]
    choices += [(USE, int(d.name[5:])) for d in sorted(Path().glob("data-[0-9][0-9][0-9][0-9]"))]
    runs = [c for c in choices if use(*c).paths.report("select").exists()]
    os.environ.pop("BLST_YEAR", None)
    if not runs:
        stop("no run yet: uv run blst demo")
    if len(runs) > 1:
        for n, choice in enumerate(runs, 1):
            print(f"  {n}  {use(*choice).paths.root}")
    cfg = use(*runs[typer.prompt("Which run", type=int, default=1) - 1 if len(runs) > 1 else 0])
    narrate.banner(cfg)
    narrate.replay(cfg)


def begin(name: str, item: str = "") -> Settings:
    """The settings of the run, after the stage's introduction is printed."""
    cfg = load()
    narrate.header(cfg, name, item)
    return cfg


# Stages of one job each: `run(cfg)` of their module. The modules are imported inside the
# commands so that `blst --help` does not load torch.
MODULES = {
    "select": "blst.select",
    "landsat": "blst.landsat",
    "sentinel2": "blst.sentinel2",
    "static": "blst.static",
    "weather": "blst.weather",
    "shadows": "blst.shadows",
    "urban-structure": "blst.urban_structure",
    "patches": "blst.patches",
    "describe": "blst.describe",
    "maps": "blst.maps.infer",
    "series": "blst.maps.series",
    "map-checks": "blst.maps.checks",
    "reference-check": "blst.maps.reference",
}


def simple(name: str) -> None:
    @stage.command(name)
    def command() -> None:
        importlib.import_module(MODULES[name]).run(begin(name))


for _name in MODULES:
    simple(_name)


@stage.command()
def train(run: str) -> None:
    from blst.model import train as module

    if run not in load().runs:
        raise typer.BadParameter(f"{run!r} is not in the run list")
    module.run(begin("train", run), run)


@stage.command()
def models() -> None:
    from blst import model

    model.fetch(begin("models"))


@stage.command()
def reference(name: str, year: int) -> None:
    from blst import reference as module

    if name not in load().reference_names:
        raise typer.BadParameter(f"{name!r} is not a reference method")
    module.run(begin("reference", f"{name} {year}"), name, year)


@stage.command()
def predict(run: str, year: int) -> None:
    from blst.evaluate import predict as module

    if run not in load().runs:
        raise typer.BadParameter(f"{run!r} is not in the run list")
    module.run(begin("predict", f"{run} {year}"), run, year)


@stage.command("evaluate-development")
def evaluate_development() -> None:
    from blst import evaluate as module

    module.run_development(begin("evaluate-development"))


@stage.command()
def evaluate() -> None:
    from blst import evaluate as module

    module.run(begin("evaluate"))


@stage.command("evaluate-test")
def evaluate_test() -> None:
    from blst import evaluate as module

    module.run(begin("evaluate-test"), test=True)
