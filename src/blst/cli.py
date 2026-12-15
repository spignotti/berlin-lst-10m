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

import typer

from blst import narrate, report
from blst.settings import Settings, load

app = typer.Typer(no_args_is_help=True, add_completion=False)
stage = typer.Typer()
app.add_typer(stage, name="stage", hidden=True)

DEMO, FULL = "config/demo.yaml", "config/full.yaml"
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


def chain(config: str, target: str) -> None:
    """Run the chain up to a target; the stages find their settings through BLST_CONFIG.
    Snakemake's own log is muted (the stages say what they do; its record is in
    .snakemake/log). greedy: the default scheduler ships a solver binary that does not run
    on Apple silicon."""
    command = [sys.executable, "-m", "snakemake", target]
    command += ["--cores=1", "--scheduler=greedy", "--quiet=all"]
    if subprocess.run(command, env=os.environ | {"BLST_CONFIG": config}).returncode:
        stop("\nThe run stopped. The same command goes on where it stopped.")


def tidy(cfg: Settings, ask: bool = False) -> None:
    """The last stage: downloads and intermediate files go, the products stay."""
    narrate.header(cfg, "tidy")
    root = cfg.paths.root
    delete, keep = narrate.leftovers(cfg)
    files = [f for d in delete for f in ([d] if d.is_file() else d.rglob("*")) if f.is_file()]
    gb = sum(f.stat().st_size for f in files) / 1e9
    kept, removed = (", ".join(str(p.relative_to(root)) for p in ps) for ps in (keep, delete))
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
    """The whole chain on a small part of Berlin, about ten minutes on a laptop."""
    cfg = load([DEMO])
    if not cfg.paths.raw.exists():
        stop(f"{cfg.paths.raw} is missing: ./setup.sh fetches the demo data")
    if cfg.paths.report("tidy").exists():  # a finished run: this one starts from nothing
        shutil.rmtree(cfg.paths.results)
    narrate.banner(cfg)
    chain(DEMO, "everything")
    tidy(cfg)
    narrate.result(cfg)


@app.command()
def maps() -> None:
    """Maps of one summer from the published models, without training."""
    year = typer.prompt("Which summer (its September must be over)", type=int)
    if date(year, 9, 30) >= date.today():
        stop(f"the summer of {year} is not over")
    config = f"config/year-{year}.yaml"
    Path(config).write_text(
        f"extends: use.yaml\ndata: data-{year}\nperiod:\n  years: [{year}]\n  end: {year}-09-30\n"
    )
    cfg = load([config])
    if cfg.paths.report("tidy").exists():
        stop(f"the maps of {year} are in {cfg.paths.root}/maps; delete the folder to start over")
    needs_weather_account()
    narrate.banner(cfg)
    chain(config, "products")
    tidy(cfg)
    narrate.result(cfg)


@app.command()
def full() -> None:
    """The run of the thesis, part by part: shows where it stands and asks before the next."""
    cfg = load([FULL])
    if cfg.paths.report("tidy").exists():
        print("  The run is finished and tidied.")
        return narrate.result(cfg)
    # Project, region and bucket as ./setup.sh wrote them; without them training is local.
    file = Path("cloud/env.sh")
    words = file.read_text().split() if file.exists() else []
    cloud = dict(w.split("=", 1) for w in words if "=" in w)
    for name, (does, target, trained, marks) in PARTS.items():
        if all(cfg.paths.report(m).exists() for m in marks):
            print(f"  done   {name}")
            continue
        narrate.block("next", f"{name}: {does}")
        if trained:
            where = f"in the cloud project {cloud['BLST_PROJECT']}" if cloud else "on this machine"
            narrate.block("", f"the runs train {where}")
        if name == "comparison":
            narrate.block(
                "",
                "it trains with the `training` block of config/full.yaml: set it first from "
                f"{cfg.paths.results}/development_adoption.csv",
            )
        if not typer.confirm("  Start it?"):
            return
        if name == "data":
            needs_weather_account()
        if trained and cloud:
            # Image, inputs up, one job per run (waits for them), results back.
            jobs = ["submit", *(f"--stage={s}" for s in trained), "--watch=10"]
            for step in (["image"], ["upload"], jobs, ["fetch"]):
                command = [sys.executable, "cloud/submit.py", *step, "--yes"]
                if subprocess.run(command, env=os.environ | cloud).returncode:
                    stop("\nThe cloud step stopped. `uv run blst full` goes on where it stopped.")
        chain(FULL, target)
    tidy(cfg, ask=True)
    narrate.result(cfg)


@app.command()
def overview() -> None:
    """A finished run again: every stage with what it produced, and the result."""
    runs = [load([f]) for f in sorted(Path("config").glob("*.yaml"))]
    runs = [cfg for cfg in runs if cfg.paths.report("select").exists()]
    if not runs:
        stop("no run yet: uv run blst demo")
    if len(runs) > 1:
        for n, cfg in enumerate(runs, 1):
            print(f"  {n}  {cfg.paths.root}")
    n = typer.prompt("Which run", type=int, default=1) if len(runs) > 1 else 1
    narrate.replay(runs[n - 1])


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
