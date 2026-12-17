"""Reference check, what a reference scene needs before it is compared.

Its raster and grid; the measurement on the 100 m cells (valid only where fully covered, inside
Berlin, as the Landsat target), whose 1 km block means are the coarse input of comparison B;
the pseudo-overpass YYYYMMDD_<sensor> with its Sentinel-2 partner and image and its weather
under reference/derived/ (inputs.compose takes the shadow from the time itself); and the 10 m
fields of every method on the scene's window of the area.
"""

import dataclasses
import math
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.transform import array_bounds
from rasterio.warp import transform, transform_bounds
from rasterio.windows import Window as RasterWindow

from blst import consistency, grid, inputs, landsat, select, sentinel2, weather
from blst.channels import channels
from blst.maps import checks, infer
from blst.maps.reference.compare import area_mean, window_pixels
from blst.narrate import step
from blst.paths import REFERENCE_OVERPASS_COLUMNS, REFERENCE_SCENE_COLUMNS, WEATHER_COLUMNS
from blst.reference import forest, tsharp
from blst.sources import stac

if TYPE_CHECKING:
    from blst.settings import Settings

FOREST_FOLD = 0  # the forests of fold 0 stand for the forest method


@dataclasses.dataclass(frozen=True)
class Scene:
    overpass: str  # pseudo-overpass YYYYMMDD_<sensor>
    file: str  # relative to reference/
    sensor: str
    when: datetime  # UTC
    values: np.ndarray  # K on the scene's grid, NaN invalid, trimmed to whole windows
    transform: Affine
    crs: str
    cells: tuple[np.ndarray, np.ndarray]  # global 100 m (row, col) of each pixel's centre


@dataclasses.dataclass(frozen=True)
class Case:
    """One comparison of a scene: A on the Landsat overpass, B on the scene itself."""

    name: str
    overpass: str  # Landsat overpass (A) or pseudo-overpass (B)
    acquired: datetime | None = None  # B, as inputs.compose takes them
    coarse: np.ndarray | None = None  # B: the measurement on the area's 100 m cells


def read_scenes(cfg: "Settings", table: Path) -> list[Scene]:
    """The scenes of a table of REFERENCE_SCENE_COLUMNS with their rasters."""
    if not table.exists():
        raise FileNotFoundError(f"missing {table}")
    rows = pd.read_csv(table)
    if missing := set(REFERENCE_SCENE_COLUMNS) - set(rows.columns):
        raise ValueError(f"{table} lacks columns {sorted(missing)}")
    if rows.empty:
        raise ValueError(f"{table} lists no scene")
    scenes = []
    for r in rows.itertuples():
        when = pd.Timestamp(r.datetime_utc)
        when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
        values, affine, crs = read_raster(cfg, cfg.paths.reference / r.file)
        cells = pixel_cells(cfg, values.shape, affine, crs)
        name = f"{when:%Y%m%d}_{r.sensor}"
        scenes.append(
            Scene(name, r.file, r.sensor, when.to_pydatetime(), values, affine, crs, cells)
        )
    if len({s.overpass for s in scenes}) < len(scenes):
        raise ValueError(f"{table}: two scenes of one sensor on one day")
    return scenes


def read_raster(cfg: "Settings", path: Path) -> tuple[np.ndarray, Affine, str]:
    """Band 1 in K (NaN where nodata), trimmed to whole windows; UTM 33N counts as the grid's
    CRS, as for the satellite images (blst.sources.stac)."""
    with rasterio.open(path) as src:
        values = src.read(1, masked=True).astype(np.float64).filled(np.nan)
        affine, code = src.transform, src.crs.to_string()
    size = cfg.reference_check.grid_m
    if affine.b or affine.d or not np.isclose([affine.a, -affine.e], size).all():
        raise ValueError(f"{path}: pixels of {affine.a} x {-affine.e}, not north-up {size} m")
    values[~np.isfinite(values)] = np.nan
    if not np.isfinite(values).any():
        raise ValueError(f"{path} has no valid pixel")
    median = np.nanmedian(values)
    if not cfg.landsat.valid_min_k <= median <= cfg.landsat.valid_max_k:
        raise ValueError(f"{path}: median {median:.1f}, not a temperature in K")
    k = window_pixels(cfg)
    h, w = values.shape
    crs = cfg.grid.crs if code == stac.SAME_AS_GRID else code
    return values[: h // k * k, : w // k * k], affine, crs


def pixel_cells(cfg: "Settings", shape: tuple[int, int], affine: Affine, crs: str):
    """Global 100 m (row, col) of the cell holding each pixel centre of a grid."""
    r, c = np.mgrid[: shape[0], : shape[1]]
    x, y = affine * (c + 0.5, r + 0.5)
    if crs != cfg.grid.crs:
        x, y = (np.reshape(v, shape) for v in transform(crs, cfg.grid.crs, x.ravel(), y.ravel()))
    (ox, oy), cell = cfg.grid.origin, cfg.grid.cell_m
    return np.floor((oy - y) / cell).astype(int), np.floor((x - ox) / cell).astype(int)


def footprint(cfg: "Settings", scene: Scene) -> tuple[int, int, int, int]:
    """(row, col, rows, cols) of global 100 m cells: the scene snapped out to 1 km blocks, in
    the area."""
    bounds = array_bounds(*scene.values.shape, scene.transform)
    if scene.crs != cfg.grid.crs:
        bounds = transform_bounds(scene.crs, cfg.grid.crs, *bounds, densify_pts=21)
    (ox, oy), b, c = cfg.grid.origin, cfg.grid.block_m, cfg.grid.cell_m
    aw, as_, ae, an = cfg.area.bounds
    west = max(ox + math.floor((bounds[0] - ox) / b) * b, aw)
    east = min(ox + math.ceil((bounds[2] - ox) / b) * b, ae)
    north = min(oy - math.floor((oy - bounds[3]) / b) * b, an)
    south = max(oy - math.ceil((oy - bounds[1]) / b) * b, as_)
    if west >= east or south >= north:
        raise ValueError(f"{scene.file} does not overlap the area")
    corner = (round((oy - north) / c), round((west - ox) / c))
    return *corner, round((north - south) / c), round((east - west) / c)


def measurement(cfg: "Settings", scene: Scene, berlin: np.ndarray) -> np.ndarray:
    """The scene on the area's 100 m cells: valid where fully covered and inside Berlin."""
    box = grid.geobox(cfg, cfg.grid.cell_m)
    args = (scene.transform, scene.crs, box.transform, tuple(box.shape), cfg.grid.crs)
    return np.where(berlin, area_mean(scene.values, *args), np.nan).astype(np.float32)


def partner(cfg: "Settings", scene: Scene, cells: np.ndarray, inside: np.ndarray) -> dict:
    """The scene's Sentinel-2 partner by the rule of blst.select, with the measurement's valid
    cells in place of the Landsat target, and the sun at the acquisition time."""
    images = select.acquisitions(sentinel2.search(cfg, scene.when.year))
    times = {a: select.mean_time(items) for a, items in images.items()}
    gap = cfg.select.max_gap_days
    near = [a for a, t in times.items() if abs((t - scene.when).total_seconds()) <= gap * 86400]
    if not near:
        raise ValueError(f"{scene.overpass}: no Sentinel-2 acquisition within {gap} days")
    stac.read_many(cfg, [(it, "SCL", 0.0) for a in near for it in images[a]])
    options = {
        a: (times[a], sentinel2.clear(cfg, sentinel2.donors(cfg, images[a])[2])) for a in near
    }
    best, share, gap_days = select.partner(cfg, np.isfinite(cells), scene.when, options, inside)
    azimuth, elevation = select.sun_position(scene.when, *select.area_centre(cfg))
    step(f"{scene.overpass}: partner {best} ({gap_days:.1f} d), joint clear {share:.1%}")
    row = {"overpass": scene.overpass, "sensor": scene.sensor, "file": scene.file}
    row |= {
        "datetime_utc": pd.Timestamp(scene.when),
        "year": scene.when.year,
        "s2_acquisition": best,
    }
    row |= {"s2_items": sorted(it["id"] for it in images[best]), "gap_days": gap_days}
    return row | {"joint_clear_share": share, "sun_azimuth": azimuth, "sun_elevation": elevation}


def prepare(cfg: "Settings", scenes: list[Scene], cells: dict, force: bool) -> pd.DataFrame:
    """Partner, Sentinel-2 image and weather of each pseudo-overpass, under reference/derived/.

    The image is written as blst.sentinel2 writes the year's images; the partner day joins the
    year's per-pixel B08 median of the cloud-shadow rule if it is not a partner already.
    """
    p = cfg.paths
    old = _table(p.reference_overpasses, REFERENCE_OVERPASS_COLUMNS)
    have = set(old.overpass)
    todo = [
        s
        for s in scenes
        if force or s.overpass not in have or not p.reference_sentinel2(s.overpass).exists()
    ]
    if todo:
        inside = landsat.berlin_mask(cfg, cfg.grid.fine_m)
        new = pd.DataFrame([partner(cfg, s, cells[s.overpass], inside) for s in todo])
        overpasses = pd.read_parquet(p.overpasses)
        extra = pd.read_parquet(p.sentinel2_reference)
        for year, rows in new.groupby("year"):
            both = pd.concat([overpasses[overpasses.year == year], rows])
            extra_year = extra[extra.year == year]
            sentinel2.write_year(cfg, both, rows, extra_year, inside, p.reference_sentinel2)
        months: dict = {}
        values = [{"overpass": s.overpass} | weather.at(cfg, s.when, months) for s in todo]
        _replace(p.reference_overpasses, old, new)
        _replace(
            p.reference_weather, _table(p.reference_weather, WEATHER_COLUMNS), pd.DataFrame(values)
        )
    table = _table(p.reference_overpasses, REFERENCE_OVERPASS_COLUMNS).set_index("overpass")
    return table.loc[[s.overpass for s in scenes]]


def _table(path: Path, columns) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=list(columns))


def _replace(path: Path, old: pd.DataFrame, new: pd.DataFrame) -> None:
    """Write old with the rows of new's pseudo-overpasses replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = old[~old.overpass.isin(new.overpass)]
    table = pd.concat([df for df in (keep, new) if len(df)], ignore_index=True)
    table.to_parquet(path, index=False)


# --- the 10 m fields of the methods ---------------------------------------------------------


def channel(w: inputs.Window, name: str) -> np.ndarray:
    return w.channels[inputs.ALL.index(name)]


def area_slices(cfg: "Settings", window: tuple[int, int, int, int]) -> tuple[slice, slice]:
    """The window's 10 m pixels in the area's arrays."""
    r0, c0 = grid.offset(cfg, 100)
    top, left = 10 * (window[0] - r0), 10 * (window[1] - c0)
    return slice(top, top + 10 * window[2]), slice(left, left + 10 * window[3])


def reference_methods(
    cfg: "Settings", case: Case, window: tuple[int, int, int, int]
) -> tuple[dict[str, np.ndarray], inputs.Window]:
    """10 m fields of the coarse value, TsHARP and the fold-0 forests on the window (NaN outside
    valid cells), and the window of all channels with 1 km tiles."""
    composed: dict[bool, inputs.Window] = {}

    def at(smooth: bool) -> inputs.Window:
        if smooth not in composed:
            row, col, rows, cols = window
            at_case = (case.acquired, case.coarse, smooth)
            composed[smooth] = inputs.compose(
                cfg, case.overpass, row, col, (rows, cols), inputs.ALL, *at_case
            )
        return composed[smooth]

    base = at(False)
    fields = {"coarse": at(cfg.training.smooth_coarse).coarse}
    fit = tsharp_fit(cfg, case, base, window)
    fields["tsharp"] = tsharp.apply(cfg, fit, window[0], window[1], channel(base, "ndvi"))
    # The window covers whole 1 km blocks (footprint).
    blocks, passes = grid.block_mean(at(False).coarse, 100), cfg.correction.passes
    for variant in cfg.reference.forest.variants:
        name = f"forest-{variant}-fold{FOREST_FOLD}"
        w = at(forest.network_run(cfg, name).training.smooth_coarse)
        own = [inputs.ALL.index(c) for c in channels(variant)]
        w = dataclasses.replace(w, channels=w.channels[own])
        field = forest.fields(cfg, name, [w])[0]
        fields[f"forest-{variant}"] = consistency.match(field, w.valid, blocks, passes)
    pixels = checks.expand(base.valid)
    return {k: np.where(pixels, v, np.nan) for k, v in fields.items()}, base


def tsharp_fit(
    cfg: "Settings", case: Case, base: inputs.Window, window: tuple[int, int, int, int]
) -> tuple[float, float, np.ndarray]:
    """A: TsHARP's fit of the overpass; B: the same fit on the measurement's 1 km blocks."""
    if case.coarse is None:
        return tsharp.fit(cfg, case.overpass)
    shape = grid.shape(cfg, cfg.grid.fine_m)
    valid, ndvi = np.zeros(shape, bool), np.full(shape, np.nan, np.float32)
    ys, xs = area_slices(cfg, window)
    valid[ys, xs], ndvi[ys, xs] = checks.expand(base.valid), channel(base, "ndvi")
    blocks = grid.block_mean(case.coarse, 10, skipna=True)
    return tsharp.regress(valid, ndvi, blocks, case.overpass)


def map_fields(
    cfg: "Settings", case: Case, window: tuple[int, int, int, int], valid: np.ndarray, models: dict
) -> dict[str, np.ndarray]:
    """Mean and seed spread (2, h, w) of each map model on the window: A the stored map of the
    overpass; B predicted at the case's inputs as blst maps predicts a day (valid: the window's
    valid 100 m cells)."""
    ys, xs = area_slices(cfg, window)
    if case.coarse is None:
        out = {}
        for v in models:
            with rasterio.open(cfg.paths.map(v, case.overpass)) as src:
                out[v] = src.read(window=RasterWindow.from_slices(ys, xs))
        return out
    r0, c0 = grid.offset(cfg, 100)
    cells = np.zeros(grid.shape(cfg, 100), bool)
    row, col, rows, cols = window
    cells[row - r0 : row - r0 + rows, col - c0 : col - c0 + cols] = valid
    out = {}
    for variant, (runs, predictors) in models.items():
        model_inputs = (predictors, channels(variant), infer.training(runs), cells)
        at = (case.acquired, case.coarse)
        seeds = infer.predict_overpass(cfg, case.overpass, *model_inputs, *at)[:, ys, xs]
        spread = seeds.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(seeds[0])
        out[variant] = np.stack([seeds.mean(axis=0), spread])
    return out
