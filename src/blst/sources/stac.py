"""Landsat and Sentinel-2 from the Planetary Computer STAC API, cut to the area.

Search results are cached as JSON, single assets as GeoTIFF windows on the asset's own grid:
raw/stac/<collection>_<start>_<end>.json and raw/<collection>/<item id>/<asset>.tif.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

from blst.channels import BANDS
from blst.sources.cache import cached_json, fetch, patient

if TYPE_CHECKING:
    from blst.settings import Settings

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
LANDSAT_ASSETS = ("lwir11", "qa_pixel")
SENTINEL2_ASSETS = (*BANDS, "SCL")
# Most scenes come in WGS 84 / UTM 33N; as in the earlier pipeline they are read as
# EPSG:25833 without a datum shift (the two differ by under a metre).
SAME_AS_GRID = "EPSG:32633"
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
}


def _area_lonlat(cfg: "Settings") -> list[float]:
    return list(transform_bounds(cfg.grid.crs, "EPSG:4326", *cfg.area.bounds, densify_pts=21))


def _search(cfg: "Settings", collection: str, start: date, end: date, query: dict) -> list[dict]:
    """Items of a collection over the area between two dates, trimmed to what the stages use."""
    from pystac_client import Client

    keep = LANDSAT_ASSETS if collection == cfg.select.landsat_collection else SENTINEL2_ASSETS
    search = Client.open(STAC_URL).search(
        collections=[collection],
        bbox=_area_lonlat(cfg),
        datetime=f"{start}T00:00:00Z/{end}T23:59:59Z",
        query=query or None,
    )
    items = [
        {
            "id": it["id"],
            "collection": collection,
            "properties": it["properties"],
            "assets": {k: it["assets"][k] for k in keep},
        }
        for it in search.items_as_dicts()
    ]
    return sorted(items, key=lambda it: it["id"])


def search_landsat(cfg: "Settings", year: int) -> list[dict]:
    """Landsat 8/9 Collection 2 Level-2 Tier 1 items over the area in the months of a year."""
    months = cfg.period.months
    start = date(year, min(months), 1)
    last = date(year + max(months) // 12, max(months) % 12 + 1, 1) - timedelta(days=1)
    end = min(last, cfg.period.end)
    if end < start:
        return []
    query = {
        "platform": {"in": cfg.select.platforms},
        "landsat:collection_category": {"eq": cfg.select.tier},
    }
    name = f"stac/{cfg.select.landsat_collection}_{start}_{end}.json"
    items = cached_json(
        cfg, name, lambda: _search(cfg, cfg.select.landsat_collection, start, end, query)
    )
    # The API filter is checked again: a wrong tier or platform must never slip in.
    for it in items:
        p = it["properties"]
        if (
            p["landsat:collection_category"] != cfg.select.tier
            or p["platform"] not in cfg.select.platforms
        ):
            raise ValueError(f"{it['id']}: not {cfg.select.tier} of {cfg.select.platforms}")
    return [
        it
        for it in items
        if int(it["properties"]["datetime"][5:7]) in months
        and date.fromisoformat(it["properties"]["datetime"][:10]) <= cfg.period.end
    ]


def search_sentinel2(cfg: "Settings", start: date, end: date) -> list[dict]:
    """Sentinel-2 L2A items over the area between two dates (inclusive).

    The archive holds some tiles twice, processed with two baselines; the later one is kept.
    """
    collection = cfg.select.sentinel2_collection
    name = f"stac/{collection}_{start}_{end}.json"
    items = cached_json(cfg, name, lambda: _search(cfg, collection, start, end, {}))
    latest: dict[tuple[str, str], dict] = {}
    for it in items:
        p = it["properties"]
        key = (p["s2:mgrs_tile"], p["datetime"])
        if key not in latest or _baseline(it) > _baseline(latest[key]):
            latest[key] = it
    return sorted(latest.values(), key=lambda it: it["id"])


def crs(item: dict) -> str:
    """CRS of an item's assets, e.g. EPSG:32633."""
    p = item["properties"]
    return p.get("proj:code") or f"EPSG:{p['proj:epsg']}"


def _baseline(item: dict) -> float:
    return float(item["properties"]["s2:processing_baseline"])


def read_asset(cfg: "Settings", item: dict, asset: str, margin_m: float = 0.0) -> Path:
    """One asset of one item, windowed to the area (plus a margin) on the asset's own grid.

    Outside the scene the window holds the fill value: 1 (fill bit) for Landsat QA_PIXEL,
    0 (nodata) for every other asset.
    """
    name = f"{item['collection']}/{item['id']}/{asset}.tif"
    return fetch(
        cfg,
        name,
        lambda target: patient(lambda: _download_window(cfg, item, asset, margin_m, target)),
    )


def read_many(cfg: "Settings", jobs: list[tuple[dict, str, float]], workers: int = 8) -> list[Path]:
    """read_asset for many (item, asset, margin_m), in parallel."""
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda job: read_asset(cfg, *job), jobs))


def open_window(cfg: "Settings", path: Path) -> tuple[np.ndarray, Affine, str]:
    """Array, transform and CRS of a raw window; UTM 33N counts as the grid's CRS."""
    with rasterio.open(path) as src:
        code = src.crs.to_string()
        return src.read(1), src.transform, cfg.grid.crs if code == SAME_AS_GRID else code


def _download_window(
    cfg: "Settings", item: dict, asset: str, margin_m: float, target: Path
) -> None:
    import planetary_computer

    west, south, east, north = cfg.area.bounds
    bounds = (west - margin_m, south - margin_m, east + margin_m, north + margin_m)
    fill = 1 if asset == "qa_pixel" else 0
    href = planetary_computer.sign(item["assets"][asset]["href"])
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        src_crs = src.crs.to_string()
        if src_crs != SAME_AS_GRID:
            bounds = transform_bounds(cfg.grid.crs, src.crs, *bounds, densify_pts=21)
        inv = ~src.transform
        c0, r0 = (math.floor(v) for v in inv * (bounds[0], bounds[3]))
        c1, r1 = (math.ceil(v) for v in inv * (bounds[2], bounds[1]))
        data = np.full((r1 - r0, c1 - c0), fill, dtype=src.dtypes[0])
        # Clip the window to the scene and paste what lies inside.
        ca, ra, cb, rb = max(c0, 0), max(r0, 0), min(c1, src.width), min(r1, src.height)
        if cb > ca and rb > ra:
            data[ra - r0 : rb - r0, ca - c0 : cb - c0] = src.read(
                1, window=Window(ca, ra, cb - ca, rb - ra)
            )
        profile = {
            "driver": "GTiff",
            "height": data.shape[0],
            "width": data.shape[1],
            "count": 1,
            "dtype": data.dtype,
            "crs": src.crs,
            "transform": window_transform(Window(c0, r0, c1 - c0, r1 - r0), src.transform),
            "nodata": fill,
            "compress": "deflate",
            "predictor": 2,
        }
    with rasterio.open(target, "w", **profile) as dst:
        dst.write(data, 1)
