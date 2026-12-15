"""3.3 Reflectance, clouds, cloud shadow, mosaic: raw/ -> sentinel2/<overpass>.tif.

The tiles of one acquisition are mosaicked on the 10 m grid: tiles on the grid's own
projection first, then by item id, the first tile with scene classification (SCL) at a
pixel gives all of its values. Masked are the SCL mask classes, without buffer, and cloud
shadow by rule (d) of decisions/s2_cloud_mask: a clear pixel inside the cloud mask shifted
away from the sun (the possible shadow zone) whose near-infrared anomaly against the year's
per-pixel median lies at least nir_drop below the median anomaly of the clear pixels outside
the zone. The year's median needs all its images first, so the stage runs in two passes.
"""

import math
import tempfile
import warnings
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window

from blst import grid, landsat, report
from blst.channels import BANDS
from blst.narrate import step
from blst.sources import stac

if TYPE_CHECKING:
    from blst.settings import Settings

NODATA = 65535
B08 = BANDS.index("B08")
BASELINE_WITH_OFFSET = 4.0  # ESA processing baseline 04.00 introduced the offset


def search(cfg: "Settings", year: int) -> list[dict]:
    """Sentinel-2 items that can pair with the year's Landsat overpasses."""
    months, gap = cfg.period.months, math.ceil(cfg.select.max_gap_days)
    start = date(year, min(months), 1) - timedelta(days=gap)
    last = date(year + max(months) // 12, max(months) % 12 + 1, 1) - timedelta(days=1)
    return stac.search_sentinel2(cfg, start, min(last + timedelta(days=gap), cfg.period.end))


def items_by_id(cfg: "Settings", years: list[int]) -> dict[str, dict]:
    """The cached Sentinel-2 search results of some years, by item id."""
    return {it["id"]: it for y in years for it in search(cfg, y)}


def to_grid(
    cfg: "Settings", data: np.ndarray, transform: Affine, crs: str, resampling: Resampling
) -> np.ndarray:
    """A raw window on the area's 10 m grid (exact copy for tiles on the grid's projection)."""
    box = grid.geobox(cfg, cfg.grid.fine_m)
    nodata = np.nan if data.dtype.kind == "f" else 0
    dst = np.full(tuple(box.shape), nodata, dtype=data.dtype)
    reproject(
        data,
        dst,
        src_transform=transform,
        src_crs=crs,
        src_nodata=nodata,
        dst_transform=box.transform,
        dst_crs=cfg.grid.crs,
        dst_nodata=nodata,
        resampling=resampling,
    )
    return dst


def scl(cfg: "Settings", item: dict) -> np.ndarray:
    """Scene classification of one tile on the 10 m grid, nearest; 0 = no data."""
    data, transform, crs = stac.open_window(cfg, stac.read_asset(cfg, item, "SCL"))
    return to_grid(cfg, data, transform, crs, Resampling.nearest)


def donors(cfg: "Settings", items: list[dict]) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Tiles in donor order, per pixel the index of its donor (-1: none) and the mosaic SCL."""
    order = sorted(items, key=lambda it: (stac.crs(it) != stac.SAME_AS_GRID, it["id"]))
    shape = tuple(grid.geobox(cfg, cfg.grid.fine_m).shape)
    donor, mosaic = np.full(shape, -1, np.int16), np.zeros(shape, np.uint8)
    for k, item in enumerate(order):
        classes = scl(cfg, item)
        take = (donor < 0) & (classes != 0)
        donor[take], mosaic[take] = k, classes[take]
    return order, donor, mosaic


def clear(cfg: "Settings", classes: np.ndarray) -> np.ndarray:
    """Pixels whose scene class is not one of the mask classes (no data is masked)."""
    return ~np.isin(classes, cfg.sentinel2.mask_classes)


def reflectance(cfg: "Settings", item: dict, band: str) -> np.ndarray:
    """Bottom-of-atmosphere reflectance of one band of one tile on the 10 m grid, NaN = none.

    20 m bands are masked with the tile's SCL at 20 m before the bilinear step to 10 m, so a
    masked sample never enters a clear pixel (as in the earlier pipeline).
    """
    data, transform, crs = stac.open_window(cfg, stac.read_asset(cfg, item, band))
    offset = baseline_offset(cfg, item)
    values = np.clip((data.astype(np.float32) - offset) * cfg.sentinel2.reflectance_scale, 0, 1)
    if abs(transform.a) == cfg.grid.fine_m:
        return to_grid(cfg, values, transform, crs, Resampling.nearest)
    classes, scl_transform, _ = stac.open_window(cfg, stac.read_asset(cfg, item, "SCL"))
    if classes.shape != values.shape or scl_transform != transform:
        raise ValueError(f"{item['id']}: {band} and SCL windows differ")
    values[~clear(cfg, classes)] = np.nan
    return to_grid(cfg, values, transform, crs, Resampling.bilinear)


def baseline_offset(cfg: "Settings", item: dict) -> int:
    """Digital numbers to subtract: the offset from processing baseline 04.00 on, else 0."""
    baseline = float(item["properties"]["s2:processing_baseline"])
    return cfg.sentinel2.baseline_offset if baseline >= BASELINE_WITH_OFFSET else 0


def mosaic(cfg: "Settings", items: list[dict]) -> dict:
    """Six bands (reflectance, NaN where masked), cloud mask and mean sun angles."""
    order, donor, classes = donors(cfg, items)
    # Bands only of the tiles that give pixels.
    used = [it for k, it in enumerate(order) if (donor == k).any()]
    stac.read_many(cfg, [(it, band, 0.0) for it in used for band in BANDS])
    bands = np.full((len(BANDS), *donor.shape), np.nan, np.float32)
    azimuth = zenith = 0.0
    for k, item in enumerate(order):
        take = donor == k
        if not take.any():
            continue
        for i, band in enumerate(BANDS):
            bands[i][take] = reflectance(cfg, item, band)[take]
        weight = take.sum() / (donor >= 0).sum()
        azimuth += weight * item["properties"]["s2:mean_solar_azimuth"]
        zenith += weight * item["properties"]["s2:mean_solar_zenith"]
    if (donor < 0).all():
        raise ValueError(f"no tile of {[it['id'] for it in items]} covers the area")
    bands[:, ~clear(cfg, classes) | ~np.isfinite(bands).all(0)] = np.nan
    cloud = np.isin(classes, cfg.sentinel2.shadow.cloud_classes)
    return {"bands": bands, "cloud": cloud, "azimuth": azimuth, "zenith": zenith}


def shift(mask: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """The mask moved by whole pixels (rows down, cols right), empty where it moved in."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    if abs(rows) >= h or abs(cols) >= w:
        return out
    out[max(rows, 0) : h + min(rows, 0), max(cols, 0) : w + min(cols, 0)] = mask[
        max(-rows, 0) : h - max(rows, 0), max(-cols, 0) : w - max(cols, 0)
    ]
    return out


def shadow_zone(cfg: "Settings", cloud: np.ndarray, azimuth: float, zenith: float) -> np.ndarray:
    """Union of the cloud mask shifted away from the sun for every cloud height of the range."""
    s = cfg.sentinel2.shadow
    zone = np.zeros_like(cloud)
    lo, hi = s.cloud_heights_m
    for height in np.arange(lo, hi + s.height_step_m / 2, s.height_step_m):
        reach = height * math.tan(math.radians(zenith)) / cfg.grid.fine_m
        # Away from the sun: east by -sin(azimuth), rows grow southwards by +cos(azimuth).
        rows = round(reach * math.cos(math.radians(azimuth)))
        cols = round(-reach * math.sin(math.radians(azimuth)))
        zone |= shift(cloud, rows, cols)
    return zone


def shadow(
    cfg: "Settings", nir: np.ndarray, zone: np.ndarray, median: np.ndarray, inside: np.ndarray
) -> np.ndarray:
    """Clear pixels of the zone at least nir_drop darker than the clear pixels outside it.

    Only tested pixels are masked: those with a year median, in an image with at least one
    tested pixel of Berlin outside the zone as reference.
    """
    anomaly = nir - median
    tested = np.isfinite(anomaly)
    outside = tested & ~zone & inside
    if not outside.any():
        return np.zeros_like(zone)
    reference = np.median(anomaly[outside])
    return zone & tested & (anomaly - reference <= -cfg.sentinel2.shadow.nir_drop)


def yearly_median(
    cfg: "Settings", sources: list[tuple[Path, int]], rows_per_block: int = 512
) -> np.ndarray:
    """Per-pixel median of B08 over the clear images of a year (NaN below min_clear).

    sources: (file, 1-based band of B08), one per acquisition.
    """
    with rasterio.open(sources[0][0]) as src:
        height, width = src.height, src.width
    out = np.full((height, width), np.nan, np.float32)
    for top in range(0, height, rows_per_block):
        window = Window(0, top, width, min(rows_per_block, height - top))
        stack = np.stack([read_band(cfg, path, band, window) for path, band in sources])
        enough = np.isfinite(stack).sum(0) >= cfg.sentinel2.shadow.min_clear
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels stay NaN
            block = np.nanmedian(np.where(enough, stack, np.nan), axis=0)
        out[top : top + window.height] = block
    return out


def reference_share(cfg: "Settings", sources: list[tuple[Path, int]], inside: np.ndarray) -> float:
    """Share of Berlin's pixels with at least min_clear clear B08 values among the sources."""
    count = sum(np.isfinite(read_band(cfg, path, band)).astype(np.int16) for path, band in sources)
    return float((count >= cfg.sentinel2.shadow.min_clear)[inside].mean())


def read_band(cfg: "Settings", path: Path, band: int, window: Window | None = None) -> np.ndarray:
    """Reflectance of one band (1-based) of a stored image, NaN where masked."""
    with rasterio.open(path) as src:
        data = src.read(band, window=window)
    return np.where(data == NODATA, np.nan, data * np.float32(cfg.sentinel2.reflectance_scale))


def encode(cfg: "Settings", bands: np.ndarray) -> np.ndarray:
    """Reflectance (NaN masked) to the stored uint16, reflectance / scale, NODATA masked."""
    scaled = np.round(np.nan_to_num(bands, nan=0) / cfg.sentinel2.reflectance_scale)
    return np.where(np.isfinite(bands).all(0), scaled, NODATA).astype(np.uint16)


def first_pass(cfg: "Settings", items: list[dict], path: Path) -> None:
    """SCL-masked mosaic of one acquisition, its possible shadow zone as a seventh band."""
    day = mosaic(cfg, items)
    zone = shadow_zone(cfg, day["cloud"], day["azimuth"], day["zenith"])
    stack = np.concatenate([encode(cfg, day["bands"]), zone[None]])
    landsat.write(cfg, path, stack, cfg.grid.fine_m, NODATA)


def nir_pass(cfg: "Settings", items: list[dict], path: Path) -> None:
    """B08 of a reference-only image (partner of a dropped overpass), SCL-masked, one band."""
    order, donor, classes = donors(cfg, items)
    nir = np.full(donor.shape, np.nan, np.float32)
    used = [(k, it) for k, it in enumerate(order) if (donor == k).any()]
    stac.read_many(cfg, [(it, "B08", 0.0) for _, it in used])
    for k, item in used:
        nir[donor == k] = reflectance(cfg, item, "B08")[donor == k]
    nir[~clear(cfg, classes)] = np.nan
    landsat.write(cfg, path, encode(cfg, nir[None]), cfg.grid.fine_m, NODATA)


def write_year(
    cfg: "Settings",
    rows: pd.DataFrame,
    todo: pd.DataFrame,
    extra: pd.DataFrame,
    inside: np.ndarray,
    target: Callable[[str], Path] | None = None,
) -> tuple[list[float], dict]:
    """Both passes over one year's acquisitions.

    The yearly B08 reference takes every partner once: those of the kept overpasses
    (rows) and the reference-only images of dropped ones (extra). The images of todo are written
    to target(overpass), by default sentinel2/<overpass>.tif. Returns the share of clear
    pixels the shadow rule removes per written image (NaN: no reference pixel, nothing
    masked) and the share of pixels with a reference, with and without the extra images.
    """
    items = items_by_id(cfg, [int(rows.year.iloc[0])])
    days = rows.drop_duplicates("s2_acquisition").set_index("s2_acquisition").s2_items
    extra = extra[~extra.s2_acquisition.isin(days.index)].set_index("s2_acquisition").s2_items
    stac.read_many(cfg, [(items[i], "SCL", 0.0) for ids in [*days, *extra] for i in ids])
    removed = []
    cfg.paths.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cfg.paths.root) as tmp:
        first = {d: Path(tmp) / f"{d}.tif" for d in [*days.index, *extra.index]}
        for d, ids in days.items():
            first_pass(cfg, [items[i] for i in ids], first[d])
        for d, ids in extra.items():
            nir_pass(cfg, [items[i] for i in ids], first[d])
        kept = [(first[d], B08 + 1) for d in days.index]
        sources = kept + [(first[d], 1) for d in extra.index]
        median = yearly_median(cfg, sources)
        shares = {
            "kept_only": reference_share(cfg, kept, inside),
            "with_dropped": float(np.isfinite(median)[inside].mean()),
        }
        step(
            f"{len(days)} + {len(extra)} reference-only acquisitions, year median defined "
            f"on {shares['with_dropped']:.1%} (kept ones alone {shares['kept_only']:.1%})"
        )
        for r in todo.itertuples():
            with rasterio.open(first[r.s2_acquisition]) as src:
                stored, zone = src.read()[:-1], src.read(len(BANDS) + 1).astype(bool)
            nir = read_band(cfg, first[r.s2_acquisition], B08 + 1)
            masked = shadow(cfg, nir, zone, median, inside)
            stored[:, masked] = NODATA
            path = (target or cfg.paths.sentinel2)(r.overpass)
            landsat.write(cfg, path, stored, cfg.grid.fine_m, NODATA)
            has_reference = (np.isfinite(nir - median) & ~zone & inside).any()
            share = masked[inside].sum() / max(np.isfinite(nir)[inside].sum(), 1)
            removed.append(share if has_reference else np.nan)
            step(
                f"{r.overpass}: S2 {r.s2_acquisition}, shadow rule removed {share:.1%} of the "
                "clear pixels"
            )
    return removed, {k: round(v, 4) for k, v in shares.items()}


def run(cfg: "Settings", force: bool = False) -> None:
    """One 10 m six-band image per overpass of overpasses.parquet, year by year."""
    if report.done(cfg, "sentinel2", force):
        return
    force = report.fresh(cfg, "sentinel2", force)
    if cfg.sentinel2.reflectance_scale != 1e-4:
        raise ValueError("sentinel2/<overpass>.tif stores reflectance x 10 000")
    overpasses = pd.read_parquet(cfg.paths.overpasses)
    if overpasses.empty:
        raise ValueError(f"{cfg.paths.overpasses} has no overpass")
    extra = pd.read_parquet(cfg.paths.sentinel2_reference)
    inside = landsat.berlin_mask(cfg, cfg.grid.fine_m)
    removed, reference = [], {}
    for year, rows in overpasses.groupby("year"):
        todo = rows[[force or not cfg.paths.sentinel2(o).exists() for o in rows.overpass]]
        step(f"{year}: {len(todo)} of {len(rows)} images to write")
        if not todo.empty:
            year_removed, reference[int(year)] = write_year(
                cfg, rows, todo, extra[extra.year == year], inside
            )
            removed += year_removed
    shares = []
    for o in overpasses.overpass:
        with rasterio.open(cfg.paths.sentinel2(o)) as src:
            shares.append(float((src.read(1)[inside] != NODATA).mean()))
    shares, removed = np.array(shares), np.array(removed)
    counts = {
        "overpasses": len(overpasses),
        "written": len(removed),
        "acquisitions": int(overpasses.s2_acquisition.nunique()),
        "berlin_pixels": int(inside.sum()),
        "valid_share_min": round(float(shares.min()), 4),
        "valid_share_median": round(float(np.median(shares)), 4),
        "valid_share_max": round(float(shares.max()), 4),
    }
    counts["reference_share_per_year"] = reference
    tested = removed[np.isfinite(removed)]
    counts["written_without_shadow_reference"] = int(len(removed) - len(tested))
    if len(tested):
        counts["shadow_removed_share_median"] = round(float(np.median(tested)), 4)
        counts["shadow_removed_share_max"] = round(float(tested.max()), 4)
    report.write(cfg, "sentinel2", counts)
