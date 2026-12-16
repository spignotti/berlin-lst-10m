"""Shared helpers of the decision checks that read the data tree of the pipeline.

Every check is run from the repository root as `uv run python decisions/<name>/check.py`,
with `--config` (repeatable, default config/full.yaml, merged like the stages do) and
`--out` (folder for result.json, default the check's own folder).
"""

import argparse
import calendar
import json
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from blst import grid, landsat, settings, weather
from blst.patches import folds
from blst.settings import Settings
from blst.sources import era5
from blst.sources.cache import fetch

REPO = Path(__file__).resolve().parents[1]
YEARS = range(2017, 2024)  # every check reads only these training years (decisions/README.md)


def setup(check_file: str, doc: str | None) -> tuple[Settings, Path]:
    """Settings and output folder from the command line."""
    parser = argparse.ArgumentParser(description=(doc or "").splitlines()[0])
    parser.add_argument("--config", action="append", type=Path, help="YAML, repeatable")
    parser.add_argument("--out", type=Path, default=Path(check_file).resolve().parent)
    args = parser.parse_args()
    cfg = settings.load(args.config or [REPO / "config" / "full.yaml"])
    args.out.mkdir(parents=True, exist_ok=True)
    return cfg, args.out


def write_result(out: Path, result: dict) -> None:
    """result.json in the output folder; numpy scalars become plain numbers."""
    text = json.dumps(
        result, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)
    )
    (out / "result.json").write_text(text + "\n")
    print(f"written {out / 'result.json'}")


def overpasses(cfg: Settings, years=None) -> pd.DataFrame:
    """Rows of overpasses.parquet in the given years (default YEARS), in time order."""
    years = list(years or YEARS)
    table = pd.read_parquet(cfg.paths.overpasses)
    table = table[table.year.isin(years)].sort_values("datetime_utc", ignore_index=True)
    if table.empty:
        raise ValueError(f"{cfg.paths.overpasses} has no overpass in {list(years)}")
    return table


def scene_targets(cfg: Settings, table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Every Landsat scene (frame) of the overpasses with its 100 m LST inside Berlin.

    The pipeline's own scene target (blst.landsat.scene_target: mask, buffer, area mean),
    before the frames of an overpass are merged; read from raw/, which the landsat stage fills.
    """
    items = landsat.items_by_id(cfg, sorted(table.year.unique()))
    inside = landsat.berlin_mask(cfg, cfg.grid.cell_m)
    rows, images = [], []
    for op in table.itertuples():
        for item_id in op.landsat_items:
            item = items[item_id]
            when = pd.Timestamp(item["properties"]["datetime"])
            rows.append({"scene": item_id, "overpass": op.overpass, "year": op.year, "when": when})
            images.append(np.where(inside, landsat.scene_target(cfg, item), np.nan))
    return pd.DataFrame(rows), np.stack(images).astype(np.float32)


def block_residual(cfg: Settings, lst: np.ndarray, min_cells: int) -> np.ndarray:
    """Each valid cell minus the mean of the valid cells of its 1 km block (last two axes);
    NaN where the block has fewer than min_cells valid cells."""
    f = cfg.grid.block_m // cfg.grid.cell_m
    valid = np.isfinite(lst)

    def spread(a: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(a, f, axis=-2), f, axis=-1)

    mean, count = spread(grid.block_mean(lst, f, skipna=True)), spread(grid.block_count(valid, f))
    return np.where(valid & (count >= min_cells), lst - mean, np.nan).astype(np.float32)


def sample_tiles(cfg: Settings, n: int, margin_px: int) -> list[tuple[int, int]]:
    """Patch positions (row, col of the global 100 m grid) whose 1.6 km tile lies wholly inside
    Berlin and whose margin lies inside the area; n drawn with default_rng(0), row-major pool."""
    inside = landsat.berlin_mask(cfg, cfg.grid.fine_m)
    r0, c0 = grid.offset(cfg, cfg.grid.cell_m)
    size, f = cfg.patches.cells * 10, cfg.grid.cell_m // cfg.grid.fine_m
    h, w = inside.shape
    pool = []
    for row, col in folds.positions(cfg)[["row", "col"]].itertuples(index=False):
        y, x = (row - r0) * f, (col - c0) * f
        margin_ok = y >= margin_px and x >= margin_px
        margin_ok &= y + size + margin_px <= h and x + size + margin_px <= w
        if margin_ok and inside[y : y + size, x : x + size].all():
            pool.append((int(row), int(col)))
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} tiles lie inside Berlin, {n} are needed")
    picks = np.random.default_rng(0).choice(len(pool), n, replace=False)
    return [pool[k] for k in picks]


def tile_geobox(cfg: Settings, row: int, col: int, margin_m: float = 0) -> GeoBox:
    """10 m GeoBox of the patch tile at (row, col) of the global 100 m grid, widened by margin_m."""
    res, size = cfg.grid.fine_m, cfg.patches.cells * cfg.grid.cell_m
    ox, oy = cfg.grid.origin
    x0 = ox + col * cfg.grid.cell_m - margin_m
    y0 = oy - row * cfg.grid.cell_m + margin_m
    n = round((size + 2 * margin_m) / res)
    return GeoBox((n, n), Affine(res, 0, x0, 0, -res, y0), cfg.grid.crs)


def static_tile(cfg: Settings, layer: str, vintage: int, row: int, col: int) -> np.ndarray:
    """A stored static layer (static/<layer>_<vintage>.tif) on the patch tile at (row, col)."""
    r0, c0 = grid.offset(cfg, cfg.grid.cell_m)
    f, size = cfg.grid.cell_m // cfg.grid.fine_m, cfg.patches.cells * 10
    with rasterio.open(cfg.paths.static(layer, vintage)) as src:
        return src.read(1, window=Window((col - c0) * f, (row - r0) * f, size, size))


def weather_at(cfg: Settings, when: datetime, months: dict, precip_hours: int) -> dict:
    """The pipeline's four weather values (blst.weather.at), precipitation summed over
    precip_hours instead of the configured window."""
    w = cfg.weather.model_copy(update={"precip_hours": precip_hours})
    return weather.at(cfg.model_copy(update={"weather": w}), when, months)


def radiation_mean(cfg: Settings, when: datetime, months: dict, hours: int) -> float:
    """Mean radiation (W m-2) of the hours up to the overpass hour, Berlin mean."""
    hour = weather.overpass_hour(when)
    window = weather.before(weather.load(cfg, hour, hours, months), hour, hours)
    mean = (weather.hourly(window["ssrd"]) / 3600.0).mean(weather.TIME)
    return weather.area_mean(cfg, mean)


def vapour_pressure_deficit(cfg: Settings, when: datetime) -> float:
    """VPD (kPa) at the overpass hour: es(t2m) - es(d2m), Tetens, on the native ERA5-Land
    grid, then the pipeline's Berlin mean (blst.weather.area_mean)."""
    hour = weather.overpass_hour(when)
    t = pd.Timestamp(hour)

    def celsius(path: Path, name: str) -> xr.DataArray:
        ds = xr.open_dataset(path)
        ds = ds.rename({"time": weather.TIME}) if "time" in ds.dims else ds
        return ds[name].sel({weather.TIME: hour}) - 273.15

    def es(c: xr.DataArray) -> xr.DataArray:
        return 0.6108 * np.exp(17.27 * c / (c + 237.3))

    t2m = celsius(era5.month(cfg, t.year, t.month), "t2m")
    d2m = celsius(dewpoint_month(cfg, t.year, t.month), "d2m")
    return weather.area_mean(cfg, (es(t2m) - es(d2m)).clip(min=0))


def dewpoint_month(cfg: Settings, year: int, month: int) -> Path:
    """ERA5-Land 2 m dew point of one month over the weather area (the pipeline does not use
    it, so the checks fetch it themselves), cached as raw/era5/d2m_<year>-<month>.nc."""

    def download(target: Path) -> None:
        import cdsapi

        west, south, east, north = transform_bounds(
            cfg.grid.crs, "EPSG:4326", *cfg.weather.bounds, densify_pts=21
        )
        h = era5.HALO_DEG
        request = {
            "variable": ["2m_dewpoint_temperature"],
            "year": f"{year}",
            "month": f"{month:02d}",
            "day": [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)],
            "time": [f"{x:02d}:00" for x in range(24)],
            "area": [north + h, west - h, south - h, east + h],
            "data_format": "netcdf",
            "download_format": "zip",
        }
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            archive = Path(tmp) / "d2m.zip"
            cdsapi.Client().retrieve("reanalysis-era5-land", request, str(archive))
            with zipfile.ZipFile(archive) as z:
                (name,) = [n for n in z.namelist() if n.endswith(".nc")]
                Path(z.extract(name, tmp)).replace(target)

    return fetch(cfg, f"era5/d2m_{year}-{month:02d}.nc", download)
