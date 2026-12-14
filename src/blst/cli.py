"""blst <stage> --config FILE [--config FILE ...] [--force]: one command per stage of the chain."""

from pathlib import Path
from typing import Annotated

import typer

from blst.settings import Settings, load

app = typer.Typer(no_args_is_help=True, add_completion=False)

Configs = Annotated[
    list[Path] | None,
    typer.Option(
        "--config", "-c", help="YAML settings, merged in order (default: config/full.yaml)"
    ),
]
Force = Annotated[bool, typer.Option("--force", help="Recompute what already exists.")]


def settings(config: list[Path] | None) -> Settings:
    return load(config or [Path("config/full.yaml")])


# Stage modules are imported inside the commands so that `blst --help` does not load torch.


@app.command()
def select(config: Configs = None, force: Force = False) -> None:
    """3.1 Overpasses and their Sentinel-2 partner."""
    from blst import select as stage

    stage.run(settings(config), force=force)


@app.command()
def landsat(config: Configs = None, force: Force = False) -> None:
    """3.2 Landsat target on 100 m."""
    from blst import landsat as stage

    stage.run(settings(config), force=force)


@app.command()
def sentinel2(config: Configs = None, force: Force = False) -> None:
    """3.3 Sentinel-2 bands on 10 m."""
    from blst import sentinel2 as stage

    stage.run(settings(config), force=force)


@app.command()
def static(config: Configs = None, force: Force = False) -> None:
    """3.4 Static layers per vintage."""
    from blst import static as stage

    stage.run(settings(config), force=force)


@app.command()
def weather(config: Configs = None, force: Force = False) -> None:
    """3.5 Weather values per overpass."""
    from blst import weather as stage

    stage.run(settings(config), force=force)


@app.command()
def shadows(config: Configs = None, force: Force = False) -> None:
    """3.5 Building and vegetation shadow per overpass."""
    from blst import shadows as stage

    stage.run(settings(config), force=force)


@app.command("urban-structure")
def urban_structure(config: Configs = None, force: Force = False) -> None:
    """3.7 Urban structure groups per 100 m cell."""
    from blst import urban_structure as stage

    stage.run(settings(config), force=force)


@app.command()
def describe(config: Configs = None, force: Force = False) -> None:
    """3.7 Thermal structure of the data."""
    from blst import describe as stage

    stage.run(settings(config), force=force)


@app.command()
def patches(config: Configs = None, force: Force = False) -> None:
    """3.8 Positions, folds, valid cells, normalisation sums."""
    from blst import patches as stage

    stage.run(settings(config), force=force)


@app.command()
def train(run: str, config: Configs = None, force: Force = False) -> None:
    """3.9 Train one run of the run list."""
    from blst.model import train as stage

    cfg = settings(config)
    if run not in cfg.runs:
        raise typer.BadParameter(f"{run!r} is not in the run list")
    stage.run(cfg, run, force=force)


@app.command()
def models(config: Configs = None, force: Force = False) -> None:
    """3.9 Fetch the trained map models instead of training them (setting `models`)."""
    from blst import model

    cfg = settings(config)
    if not cfg.models:
        raise typer.BadParameter("the settings name no `models` source")
    model.fetch(cfg, force=force)


@app.command()
def reference(name: str, year: int, config: Configs = None, force: Force = False) -> None:
    """3.10 Reference method (coarse, tsharp, forest-<variant>-fold<k>) for one year."""
    from blst import reference as stage

    cfg = settings(config)
    if name not in cfg.reference_names:
        raise typer.BadParameter(f"{name!r} is not one of {cfg.reference_names}")
    stage.run(cfg, name, year, force=force)


@app.command()
def predict(run: str, year: int, config: Configs = None, force: Force = False) -> None:
    """3.11 Predictions of one run for one year."""
    from blst.evaluate import predict as stage

    cfg = settings(config)
    if run not in cfg.runs:
        raise typer.BadParameter(f"{run!r} is not in the run list")
    stage.run(cfg, run, year, force=force)


@app.command()
def evaluate(
    config: Configs = None,
    test: Annotated[bool, typer.Option("--test", help="Include the test years.")] = False,
    development: Annotated[
        bool, typer.Option("--development", help="The development stage alone.")
    ] = False,
    force: Force = False,
) -> None:
    """3.11 Evaluation tables."""
    from blst import evaluate as stage

    if development:
        stage.run_development(settings(config), force=force)
    else:
        stage.run(settings(config), test=test, force=force)


@app.command()
def maps(config: Configs = None, force: Force = False) -> None:
    """3.12 Maps per overpass from the map models."""
    from blst.maps import infer as stage

    stage.run(settings(config), force=force)


@app.command()
def series(config: Configs = None, force: Force = False) -> None:
    """3.12 Season means and persistence."""
    from blst.maps import series as stage

    stage.run(settings(config), force=force)


@app.command("map-checks")
def map_checks(config: Configs = None, force: Force = False) -> None:
    """3.12 Checks of the maps without a fine reference."""
    from blst.maps import checks as stage

    stage.run(settings(config), force=force)


@app.command("reference-check")
def reference_check(config: Configs = None, force: Force = False) -> None:
    """Stage 14: maps against a fine reference."""
    from blst.maps import reference as stage

    stage.run(settings(config), force=force)


@app.command()
def overview(config: Configs = None) -> None:
    """The chain at a glance: stages, values fixed by a check, what each stage counted."""
    from blst import overview as chain

    stages = [
        (c.name or c.callback.__name__, c.callback.__doc__.strip())
        for c in app.registered_commands
        if c.callback is not overview
    ]
    chain.show(settings(config), stages)
