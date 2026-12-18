"""What a run shows: per stage what it does, what it reads, the rules a check fixed and
what came out; at the end the errors of the methods."""

import functools
import json
import re
import shutil
import string
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import yaml

if TYPE_CHECKING:
    from blst.settings import Settings

FULL = Path(__file__).resolve().parents[2] / "config" / "full.yaml"
STAMP = ("commit", "time")


class Stage(NamedTuple):
    title: str
    does: str
    reads: str
    # Lines filled from the stage's report; a line whose value is missing is left out.
    out: tuple[str, ...]
    # Sections of config/full.yaml the stage reads, where they are not named like the stage.
    sections: tuple[str, ...] | None = None


# In the order of the chain; a report belongs to the stage whose name it starts with.
STAGES = {
    "select": Stage(
        "which satellite passes are usable",
        "pairs every Landsat overpass over the area with the nearest Sentinel-2 image and "
        "keeps the pairs that leave at least one cloud-free training patch",
        "Landsat 8/9 and Sentinel-2 catalogues with their cloud masks",
        (
            "{kept} of {overpasses_found} overpasses kept ({kept_per_year})",
            "{without_possible_patch} dropped: clouds leave no usable patch",
        ),
    ),
    "landsat": Stage(
        "the temperature to learn",
        "masks clouds in the Landsat surface temperature (30 m product) and averages it to "
        "the 100 m grid of the thermal sensor: the target of the training",
        "Landsat Collection 2 Level 2 surface temperature and QA band of the kept overpasses",
        (
            "{overpasses} temperature grids, {berlin_cells} cells of 100 m each",
            "cloud-free share of the Landsat scene per overpass: median {valid_share_median:.0%}, "
            "lowest {valid_share_min:.0%}",
        ),
    ),
    "sentinel2": Stage(
        "the fine image of the surface",
        "brings the Sentinel-2 bands of each partner image to one 10 m grid and masks clouds "
        "and cloud shadow",
        "Sentinel-2 Level 2A bands and scene classification",
        (
            "{overpasses} images on 10 m from {acquisitions} acquisitions",
            "clear share per image: median {valid_share_median:.0%}, lowest {valid_share_min:.0%}",
        ),
    ),
    "static": Stage(
        "the city's form",
        "rasterises buildings, vegetation, terrain and sealing to 10 m and derives sky view "
        "and horizon; one set per year the source was published (vintage)",
        "Berlin geoportal: 3D building models, vegetation heights, terrain, imperviousness",
        ("{files} layers on 10 m, {area_pixels} pixels each",),
    ),
    "weather": Stage(
        "the weather of each overpass",
        "reads air temperature, radiation and wind at the overpass hour and the rain of the "
        "48 h before",
        "ERA5-Land hourly reanalysis",
        (
            "{overpasses} overpasses from {months} months of hourly data",
            "air temperature {t2m[min]:.0f} to {t2m[max]:.0f} K, rain of the last 48 h up to "
            "{precip_48h[max]:.1f} mm",
        ),
    ),
    "shadows": Stage(
        "who stands in the shade",
        "casts the shadow of buildings and trees for the sun position of each overpass",
        "horizon layers of the static stage, sun position at the overpass time",
        (
            "{overpasses} shadow maps",
            "mean share of the area in building shadow {mean_share_building:.1%}, "
            "in tree shadow {mean_share_vegetation:.1%}",
        ),
    ),
    "urban-structure": Stage(
        "the kinds of neighbourhood",
        "groups the block types of Berlin's urban structure map and gives every 100 m cell "
        "its area share per group; the results are later reported per group",
        "Berlin geoportal: urban structure map per year",
        ("one table per vintage: {vintages}",),
    ),
    "patches": Stage(
        "training examples and held-out blocks",
        "cuts the area into patches, keeps those that are clear enough and assigns whole "
        "blocks of the city to folds, so a model is checked on ground it never saw",
        "the grids of all stages above",
        (
            "{patches} patches at {positions} positions ({patches_per_year})",
            "positions per fold: {positions_per_fold}",
        ),
    ),
    "describe": Stage(
        "what the data look like",
        "describes the temperature per urban structure group and its rank correlation with "
        "the surface layers; no model involved",
        "Landsat target, static layers, urban structure, folds",
        (
            "{overpasses} overpasses described, {groups_reported} groups",
            "rank correlation with temperature over all cells: {spearman_median}",
            "share of each layer already explained by Sentinel-2: {overlap_100m}",
        ),
    ),
    "train": Stage(
        "the downscaling network",
        "trains a residual U-Net on pairs the data provide themselves: the Landsat scene "
        "coarsened by a factor of ten is the input, the original scene the target; the "
        "network adds the detail it reads from the 10 m layers (variant l1: Sentinel-2 alone, "
        "l4: all layers). Development runs test "
        "training settings, comparison runs train one model per fold, map runs train on "
        "every block, with no fold held out",
        "patches, Sentinel-2, static layers, shadows, weather",
        (
            "{training_patches} patches, {epochs} epochs, {seconds_per_epoch} s each on {device}",
            "error on check patches: blocks seen in training {check_mae_known:.2f} K, "
            "unseen blocks {check_mae_unseen:.2f} K",
        ),
        ("model", "training"),
    ),
    "models": Stage(
        "the published networks",
        "fetches the trained map models instead of training them",
        "the address in the setting `models`",
        ("{runs} models fetched",),
        (),
    ),
    "reference": Stage(
        "the methods to beat",
        "computes the same prediction with established methods: the 1 km input not sharpened, "
        "TsHARP (a regression on vegetation) and a random forest on the same layers",
        "the same patches and layers as the network",
        ("error against Landsat {mae_pred:.2f} K on {cells} cells of {overpasses} overpasses",),
    ),
    "predict": Stage(
        "the network on a year it did not train on",
        "applies a trained run to the overpasses of a check or test year and corrects the "
        "result to the 1 km input",
        "runs/<run>/model.ckpt and the patches of the year",
        ("error against Landsat {mae_pred:.2f} K on {cells} cells of {overpasses} overpasses",),
        (),
    ),
    "evaluate-development": Stage(
        "which training settings to keep",
        "compares the development runs on their check year; a candidate setting, and last the "
        "correction to the 1 km input, is adopted only if it passes its rule for both variants",
        "predictions of the development runs",
        ("{runs} runs compared; candidate settings adopted: {adopted}",),
        (),
    ),
    "evaluate": Stage(
        "how good each method is",
        "measures every method against Landsat on the check year, separately for blocks "
        "seen in training and unseen blocks, with intervals from resampling days",
        "predictions of the comparison runs and the reference methods",
        (
            "years {years}, {methods} methods; {n_days[all]} overpass days count, "
            "{days_dropped[all]} dropped for too few valid cells",
            "{comparisons}",
        ),
    ),
    "evaluate-test": Stage(
        "the test year, opened once",
        "repeats the evaluation with the test year added",
        "predictions for the check and test years",
        (
            "years {years}, {methods} methods; {n_days[all]} overpass days count, "
            "{days_dropped[all]} dropped for too few valid cells",
            "{comparisons}",
        ),
        (),
    ),
    "maps": Stage(
        "temperature at 10 m for every overpass",
        "applies the map models to the whole area and averages their seeds",
        "the map models and all layers",
        ("{overpasses} overpasses mapped per model",),
        (),
    ),
    "series": Stage(
        "the time series",
        "turns the maps into a season mean per pixel and year, as the deviation from the "
        "city's level of each day, and counts how persistently a place is hot or cool",
        "the maps and the urban structure groups",
        ("season means per model with the maps, tables per model in results/series",),
        ("maps",),
    ),
    "map-checks": Stage(
        "can the maps be trusted",
        "checks the maps without a fine reference: averaged back to 100 m against Landsat, "
        "agreement between seeds, steps at tile and cell borders, expected signs, detail below "
        "100 m",
        "the maps",
        (
            "variation between seeds relative to the pattern: l1 {l1 stability ratio}, "
            "l4 {l4 stability ratio}",
            "share of pixels with the expected sign, l4: {l4 expected sign share}",
            "share of an even slope within a 100 m cell, map / NDVI, l4: "
            "{l4 share of an even slope within a cell, map / ndvi}",
        ),
        (),
    ),
    "reference-check": Stage(
        "against a finer measurement",
        "compares maps and reference methods with thermal scenes finer than Landsat",
        "delivered fine scenes (in the demo a synthetic one the stage writes itself)",
        ("scenes: {partners}",),
        ("reference_check",),
    ),
    "tidy": Stage(
        "what stays",
        "deletes what the finished run no longer needs: downloads and intermediate files. "
        "The products stay",
        "the data folder of the run",
        ("kept: {kept}", "removed: {removed_gb:.1f} GB the run no longer needs"),
        (),
    ),
}
ORDER = list(STAGES)


def width() -> int:
    return min(shutil.get_terminal_size((100, 24)).columns, 104)


def key_of(report: str) -> str:
    """The stage a report name (`train-<run>`, `evaluate-test`) belongs to."""
    return max((k for k in STAGES if report == k or report.startswith(k + "-")), key=len)


def decided(cfg: "Settings", sections: tuple[str, ...]) -> list[str]:
    """The lines of these sections of config/full.yaml that name a check in decisions/, with
    the value this run uses where its settings differ (the demo)."""
    lines, section = [], ""
    for line in FULL.read_text().splitlines():
        if top := re.match(r"(\w+):", line):
            section = top[1]
        if section not in sections or "decisions/" not in line:
            continue
        text = re.sub(r"\s+", " ", line.strip().lstrip("# "))
        if (pair := re.match(r"(\w+): (.+?) # ", text)) and line.startswith("  " + pair[1]):
            used = getattr(getattr(cfg, section), pair[1])
            full = yaml.safe_load(pair[2])
            if used != full and json.dumps(used, default=str) != json.dumps(full, default=str):
                text = text.replace(f": {pair[2]} #", f": {used} (full run: {pair[2]}) #", 1)
        lines.append(re.sub(r":? # ", " · ", text).rstrip(";"))
    return lines


def block(label: str, text: str) -> None:
    wrap = textwrap.TextWrapper(
        width=width(), initial_indent=f"  {label:<7}", subsequent_indent=" " * 9
    )
    print(wrap.fill(text))


def note(text: str) -> None:
    print("\n" + textwrap.fill(text, width(), initial_indent="  ", subsequent_indent="  "))


def clear() -> None:
    if sys.stdout.isatty():
        print("\r\033[K", end="")


def step(text: str) -> None:
    """One line of progress: in a terminal it replaces the line before, in a log it is kept."""
    if sys.stdout.isatty():
        print(f"\r\033[K  ...    {text.strip()}"[: width() + 4], end="", flush=True)
    else:
        print(f"  ...    {text.strip()}", flush=True)


def banner(cfg: "Settings") -> None:
    """The first lines of a run; flushed, so they come before the first stage's."""
    say = functools.partial(print, flush=True)
    years = cfg.period.years
    say("\nberlin-lst-10m · Landsat surface temperature of Berlin from 100 m to 10 m")
    say(f"years {years[0]}-{years[-1]}, {len(cfg.runs)} training runs, data in {cfg.paths.root}")
    say(
        "each stage: what it does, what it reads, rules fixed by a check in decisions/, the outcome"
    )


def header(cfg: "Settings", stage: str, item: str = "") -> None:
    """Introduce a stage. A stage of many jobs (one per run) explains itself before its
    first report exists and names only the job after that."""
    s = STAGES[stage]
    reports = cfg.paths.report(stage).parent
    if item and any(key_of(p.stem) == stage for p in reports.glob(f"{stage}-*.json")):
        print(f"\n  {stage} · {item}")
        return
    order = [o for o in ORDER if o != "models" or cfg.models]  # fetched only in `blst maps`
    head = f"-- {order.index(stage) + 1}/{len(order)}  {stage} · {s.title} "
    print("\n" + head + "-" * max(0, width() - len(head)))
    block("does", s.does)
    block("reads", s.reads)
    sections = (stage.replace("-", "_"),) if s.sections is None else s.sections
    for line in decided(cfg, sections):
        block("rule", line)
    if item:
        print(f"\n  {stage} · {item}")


class Plain(string.Formatter):
    """Numbers short, a table of values as `name value` pairs."""

    def format_field(self, value: Any, spec: str) -> str:
        if value != value or value in ([], {}, None):
            raise ValueError("nothing to say")
        if spec:
            return super().format_field(value, spec)
        if isinstance(value, dict):
            return ", ".join(f"{k}: {self.format_field(v, '')}" for k, v in value.items())
        if isinstance(value, list):
            return ", ".join(self.format_field(v, "") for v in value)
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            return f"{value:.3g}"
        return str(value)


def out(report: str, counts: dict[str, Any]) -> None:
    """What the stage produced, from the counts of its report."""
    clear()
    stage = key_of(report)
    counts = counts | {"vintages": ", ".join(k for k in counts if k.isdigit())}
    label = "out"
    for line in STAGES[stage].out:
        try:
            text = Plain().vformat(line, (), counts)
        except (KeyError, TypeError, ValueError):
            continue
        block(label, text.replace("(known)", "(seen blocks)"))
        label = ""


def replay(cfg: "Settings") -> None:
    """The chain as a finished run left it: every stage with what its report holds."""
    reports = cfg.paths.report("x").parent
    for stage in ORDER:
        found = sorted(p for p in reports.glob(f"{stage}*.json") if key_of(p.stem) == stage)
        if not found:
            continue
        header(cfg, stage)
        for path in found:
            if path.stem != stage:
                print(f"\n  {stage} · {path.stem.removeprefix(stage + '-')}")
            out(path.stem, json.loads(path.read_text()))
    result(cfg)


def result(cfg: "Settings") -> None:
    """The errors of the methods from the evaluation, and where the tables are."""
    reports = [cfg.paths.report(s) for s in ("evaluate-test", "evaluate")]
    print("\n" + "== result " + "=" * (width() - 10))
    if found := next((p for p in reports if p.exists()), None):
        counts = json.loads(found.read_text())
        mae = counts["mae_k"]
        years = ", ".join(map(str, counts["years"]))
        print(f"  mean absolute error against Landsat at 100 m, years {years}\n")
        print(f"  {'method':<14}{'unseen blocks':>15}{'seen blocks':>14}")
        for method in dict.fromkeys(k.rsplit(" ", 1)[0] for k in mae):
            print(
                f"  {method:<14}{mae[f'{method} unseen']:>13.2f} K{mae[f'{method} known']:>12.2f} K"
            )
        note(
            "l1: the network with the Sentinel-2 bands alone; l4: with buildings, vegetation, "
            "sealing, shadow and weather as well; forest-l1, forest-l4: a random forest on the "
            "same layers; tsharp: regression on vegetation; coarse: the 1 km input, not sharpened. "
            "The networks and the methods all start from the scene coarsened to 1 km"
        )
        for name, text in counts["comparisons"].items():
            print(f"  {name.replace('(known)', '(seen blocks)')}: {text}")
    elif not cfg.models:
        print("  no evaluation yet")
    if cfg.reference_check.synthetic:
        note(
            "demo: two epochs on a small excerpt. The numbers show that the chain runs, "
            "not how good the method is."
        )
    print(f"\n  tables, and what every stage counted: {cfg.paths.results}")
    if (maps := cfg.paths.root / "maps").exists():
        only = " (season means; in the demo they show the format only)"
        print(f"  maps at 10 m, GeoTIFF: {maps}{only if cfg.reference_check.synthetic else ''}")
    print("  the run again from its records: uv run blst overview")


def leftovers(cfg: "Settings") -> tuple[list[Path], list[Path]]:
    """What a finished run deletes and what it keeps. Kept: the tables, sources placed by
    hand and, where the downloads cannot be fetched again (offline), the downloads. Of the
    maps the demo keeps the season means alone; a real run keeps all maps and, where it
    trained them, the map models."""
    p = cfg.paths
    models = [r for r in cfg.runs.values() if r.stage == "maps"]
    keep = [p.results, p.provided] + ([p.raw] if cfg.offline else [])
    if cfg.reference_check.synthetic:
        keep += [p.series(variant) for variant in dict.fromkeys(r.variant for r in models)]
    else:
        keep += [p.root / "maps"] + ([] if cfg.models else [p.run(r.name) for r in models])

    def beside(path: Path) -> list[Path]:
        if path in keep:
            return []
        if any(path in k.parents for k in keep):
            return [x for child in sorted(path.iterdir()) for x in beside(child)]
        return [path]

    return beside(p.root), [k for k in keep if k.exists()]
