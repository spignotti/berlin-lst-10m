"""3.2 Mask, area mean, one image per overpass: raw/ Landsat -> landsat/<overpass>.tif.

A scene is read on the USGS 30 m lattice (pixel centres on multiples of 30 m). A 100 m cell is
invalid if any 30 m pixel overlapping it carries a mask bit or lies outside the value range,
or if the 30 m pixel containing its centre lies closer than the buffer to a pixel with a buffer
bit (decisions/landsat_cloud_mask). The target is the exact area mean of the 30 m pixels
(decisions/landsat_area_mean). The scenes of an overpass are merged (target_repeatability).
"""

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from odc.geo.geobox import GeoBox
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import distance_transform_edt

from blst import grid, report
from blst.narrate import step
from blst.sources import stac

if TYPE_CHECKING:
    from blst.settings import Settings

RES_M = 30  # Landsat Collection 2 pixel size
CORNER_PHASE_M = 15  # pixel corners sit 15 m off the multiples of 30 m


def margin_m(cfg: "Settings") -> float:
    """Margin read around the area, so the buffer sees clouds just outside it."""
    return cfg.landsat.buffer_m + RES_M


def grid30(cfg: "Settings") -> tuple[Affine, tuple[int, int]]:
    """Transform and shape of the 30 m lattice covering the area plus the margin."""
    west, south, east, north = cfg.area.bounds
    m = margin_m(cfg)
    x0 = math.floor((west - m - CORNER_PHASE_M) / RES_M) * RES_M + CORNER_PHASE_M
    y0 = math.ceil((north + m - CORNER_PHASE_M) / RES_M) * RES_M + CORNER_PHASE_M
    shape = (math.ceil((y0 - south + m) / RES_M), math.ceil((east + m - x0) / RES_M))
    return Affine(RES_M, 0, x0, 0, -RES_M, y0), shape


def read_scene(cfg: "Settings", item: dict) -> tuple[np.ndarray, np.ndarray]:
    """Surface temperature (K) and QA_PIXEL of one scene on the 30 m lattice."""
    transform, shape = grid30(cfg)
    out = []
    for asset, fill in (("lwir11", 0), ("qa_pixel", 1)):
        data, src_transform, src_crs = stac.open_window(
            cfg, stac.read_asset(cfg, item, asset, margin_m(cfg))
        )
        dst = np.full(shape, fill, dtype=data.dtype)
        # Scenes in UTM 33N lie on the lattice (an exact copy); others are warped, nearest.
        reproject(
            data,
            dst,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=fill,
            dst_transform=transform,
            dst_crs=cfg.grid.crs,
            dst_nodata=fill,
            resampling=Resampling.nearest,
        )
        out.append(dst)
    st, qa = out
    return st * cfg.landsat.st_scale + cfg.landsat.st_offset, qa


def has_bits(qa: np.ndarray, bits: list[int]) -> np.ndarray:
    """True where any of the QA_PIXEL bits is set."""
    return (qa & sum(1 << b for b in bits)) != 0


def pixel_mask(cfg: "Settings", kelvin: np.ndarray, qa: np.ndarray) -> np.ndarray:
    """30 m pixels that invalidate every cell they overlap: mask bits or out of range."""
    lo, hi = cfg.landsat.valid_min_k, cfg.landsat.valid_max_k
    return has_bits(qa, cfg.landsat.mask_bits) | (kelvin < lo) | (kelvin > hi)


def area_mean_on_grid(
    values: np.ndarray,
    src_transform: Affine,
    dst_transform: Affine,
    dst_shape: tuple[int, int],
    crs: str,
    dst_crs: str | None = None,
) -> np.ndarray:
    """Area-weighted mean of the finite source pixels under each destination cell (NaN if none).

    GDAL's average resampling weights each source pixel by its overlap with the cell
    (agrees with an exact overlap computation to 1e-5 K, decisions/landsat_area_mean).
    dst_crs: the destination's CRS if it differs from the source's (crs).
    """
    dst = np.full(dst_shape, np.nan, dtype=np.float64)
    reproject(
        values.astype(np.float64),
        dst,
        src_transform=src_transform,
        src_crs=crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs or crs,
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    return dst


def cell_centre_distance(
    source: np.ndarray, src_transform: Affine, dst_transform: Affine, dst_shape: tuple[int, int]
) -> np.ndarray:
    """Per cell: metres from the source pixel containing the cell centre to the nearest True pixel.

    Distances between pixel centres, Euclidean, as decisions/landsat_cloud_mask measured them.
    """
    if not source.any():
        return np.full(dst_shape, np.inf)
    dist = distance_transform_edt(~source, sampling=abs(src_transform.a))
    rows, cols = np.mgrid[0 : dst_shape[0], 0 : dst_shape[1]]
    x, y = dst_transform * (cols + 0.5, rows + 0.5)
    c, r = ~src_transform * (x, y)
    return dist[np.floor(r).astype(int), np.floor(c).astype(int)]


def scene_target(cfg: "Settings", item: dict) -> np.ndarray:
    """100 m LST (K) of one scene, NaN where invalid."""
    kelvin, qa = read_scene(cfg, item)
    src_transform, _ = grid30(cfg)
    cells = grid.geobox(cfg, cfg.grid.cell_m)
    dst_transform, dst_shape = cells.transform, tuple(cells.shape)
    masked = area_mean_on_grid(
        pixel_mask(cfg, kelvin, qa), src_transform, dst_transform, dst_shape, cfg.grid.crs
    )
    buffer_source = has_bits(qa, cfg.landsat.buffer_bits)
    near = cell_centre_distance(buffer_source, src_transform, dst_transform, dst_shape)
    target = area_mean_on_grid(kelvin, src_transform, dst_transform, dst_shape, cfg.grid.crs)
    invalid = (masked > 0) | (near < cfg.landsat.buffer_m) | ~np.isfinite(target)
    return np.where(invalid, np.nan, target).astype(np.float32)


def merge(scenes: list[np.ndarray]) -> np.ndarray:
    """Mean of the scenes where several are valid, else the valid one."""
    stack = np.stack(scenes)
    count = np.isfinite(stack).sum(0)
    total = np.where(np.isfinite(stack), stack, 0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan).astype(np.float32)


def inside_boundary(boundary: Path, box: GeoBox) -> np.ndarray:
    """Pixels of a GeoBox whose centre lies inside the boundary."""
    import geopandas as gpd
    from rasterio.features import rasterize

    shapes = gpd.read_file(boundary).to_crs(str(box.crs)).geometry
    inside = rasterize(shapes, out_shape=tuple(box.shape), transform=box.transform, fill=0)
    if not inside.any():
        raise ValueError("the area does not overlap the Berlin boundary")
    return inside.astype(bool)


def berlin_mask(cfg: "Settings", res_m: int) -> np.ndarray:
    """Pixels of the area at a grid resolution whose centre lies inside Berlin: sources are
    read for the whole box, every statistic counts these pixels only."""
    from blst.sources import geoportal

    return inside_boundary(geoportal.boundary(cfg), grid.geobox(cfg, res_m))


def overpass_target(cfg: "Settings", items: list[dict], inside: np.ndarray) -> np.ndarray:
    """100 m LST of an overpass: its scenes merged, NaN where invalid or outside Berlin."""
    target = merge([scene_target(cfg, it) for it in items])
    return np.where(inside, target, np.nan).astype(np.float32)


def write(cfg: "Settings", path: Path, data: np.ndarray, res_m: int, nodata: float) -> None:
    """A (bands, rows, cols) or (rows, cols) array on the area's grid as a tiled GeoTIFF."""
    data = data[None] if data.ndim == 2 else data
    box = grid.geobox(cfg, res_m)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": data.shape[1],
        "width": data.shape[2],
        "count": data.shape[0],
        "dtype": data.dtype,
        "crs": cfg.grid.crs,
        "transform": box.transform,
        "nodata": nodata,
        "compress": "deflate",
        "tiled": True,
    }
    partial = path.with_name(path.name + ".partial")
    with rasterio.open(partial, "w", **profile) as dst:
        dst.write(data)
    partial.replace(path)


def items_by_id(cfg: "Settings", years: list[int]) -> dict[str, dict]:
    """The cached Landsat search results of some years, by item id."""
    return {it["id"]: it for y in years for it in stac.search_landsat(cfg, y)}


def run(cfg: "Settings", force: bool = False) -> None:
    """One 100 m LST image per overpass of overpasses.parquet."""
    if report.done(cfg, "landsat", force):
        return
    force = report.fresh(cfg, "landsat", force)
    overpasses = pd.read_parquet(cfg.paths.overpasses)
    if overpasses.empty:
        raise ValueError(f"{cfg.paths.overpasses} has no overpass")
    inside = berlin_mask(cfg, cfg.grid.cell_m)
    items = items_by_id(cfg, sorted(overpasses.year.unique()))
    todo = {o for o in overpasses.overpass if force or not cfg.paths.landsat(o).exists()}
    jobs = [
        (items[i], asset, margin_m(cfg))
        for r in overpasses[overpasses.overpass.isin(todo)].itertuples()
        for i in r.landsat_items
        for asset in stac.LANDSAT_ASSETS
    ]
    stac.read_many(cfg, jobs)
    valid = []
    for r in overpasses.itertuples():
        path = cfg.paths.landsat(r.overpass)
        if r.overpass in todo:
            target = overpass_target(cfg, [items[i] for i in r.landsat_items], inside)
            write(cfg, path, target, cfg.grid.cell_m, np.nan)
        with rasterio.open(path) as src:
            valid.append(int(np.isfinite(src.read(1)).sum()))
        share = valid[-1] / inside.sum()
        note = "" if r.overpass in todo else " (exists)"
        step(f"{r.overpass}: {len(r.landsat_items)} scenes, valid {share:.1%}{note}")
    shares = np.array(valid) / inside.sum()
    scenes = overpasses.landsat_items.map(len)
    report.write(
        cfg,
        "landsat",
        {
            "overpasses": len(overpasses),
            "written": len(todo),
            "scenes": int(scenes.sum()),
            "overpasses_with_one_scene": int((scenes == 1).sum()),
            "berlin_cells": int(inside.sum()),
            "valid_cells": int(sum(valid)),
            "valid_share_min": round(float(shares.min()), 4),
            "valid_share_median": round(float(np.median(shares)), 4),
            "valid_share_max": round(float(shares.max()), 4),
            "overpasses_without_valid_cell": int((shares == 0).sum()),
        },
    )
