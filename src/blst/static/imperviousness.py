"""Imperviousness share at 10 m from the Umweltatlas class raster.

The class raster gives a sealing percent for most codes. Code 103 (street land and other
unclassified land) and 101 (shadow) carry none and are filled as the earlier pipeline did
(imperviousness_assign): 103 is 0 on water, the segment's `vg` on street land, else the mean
of the block's own pixels with a percent; 101 takes that block mean too. A block without such
pixels takes the mean of the ring around it, and a 101 pixel outside every block that of the
nearest block, both within static.imperviousness_fill_m. Code 110 counts as 100.
"""

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import rasterio
from odc.geo.geobox import GeoBox
from rasterio.enums import MergeAlg
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from scipy.ndimage import distance_transform_edt

from blst.sources import geoportal
from blst.static.raster import from_fine

if TYPE_CHECKING:
    from blst.settings import Settings

WATER = 100  # urban structure type of water
PERCENT = {0: 0.0, 100: 100.0, 102: 100.0, 110: 100.0} | {c: float(c) for c in range(5, 100, 10)}
KNOWN = set(PERCENT) | {101, 103, 255}


def layer(cfg: "Settings", vintage: int, gbox: GeoBox) -> tuple[np.ndarray, dict]:
    """Sealed share (0..1) per cell: the mean of the cell's pixels with a percent."""
    with rasterio.open(geoportal.imperviousness(cfg, vintage)) as src:
        codes, transform, crs = src.read(1), src.transform, src.crs
    streets = gpd.read_file(geoportal.streets(cfg)).to_crs(cfg.grid.crs)
    # The latest block map serves every vintage (earlier pipeline: the 2024 map).
    latest = max(cfg.static.vintages["urban_structure"])
    blocks = gpd.read_file(geoportal.urban_structure(cfg, latest)).to_crs(cfg.grid.crs)
    fill_m = cfg.static.imperviousness_fill_m
    percent, counts = to_percent(codes, transform, streets, blocks, fill_m)
    with MemoryFile() as mem:
        profile = {"driver": "GTiff", "count": 1, "dtype": "float32", "nodata": np.nan}
        profile |= {
            "height": codes.shape[0],
            "width": codes.shape[1],
            "transform": transform,
            "crs": crs,
        }
        with mem.open(**profile) as dst:
            dst.write(percent, 1)
        with mem.open() as src:
            (share,) = from_fine(src, gbox, round(gbox.resolution.x / transform.a), _mean)
    return share / 100, counts


def _mean(blocks: np.ndarray) -> tuple[np.ndarray]:
    valid = np.isfinite(blocks)
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, blocks, 0).sum(axis=(1, 3))
    return (np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0),)


def to_percent(codes, transform, streets, blocks, fill_m: float) -> tuple[np.ndarray, dict]:
    """Sealing percent per class-raster pixel, NaN where no rule applies."""
    shape = codes.shape
    unknown = ~np.isin(codes, list(KNOWN))
    percent = np.full(shape, np.nan, "float32")
    for code, value in PERCENT.items():
        percent[codes == code] = value
    donor = np.isfinite(percent)

    def burn(shapes, dtype="uint32", merge=MergeAlg.replace) -> np.ndarray:
        out = np.zeros(shape, dtype)
        shapes = list(shapes)
        if shapes:
            rasterize(shapes, out=out, transform=transform, merge_alg=merge)
        return out

    if streets["vg"].isna().any():
        raise ValueError("street layer has segments without vg")
    blocks["typ"] = blocks["typ"].astype(int)
    water = burn((g, 1) for g in blocks.geometry[blocks["typ"] == WATER]) > 0
    built = blocks[blocks["typ"] != WATER].reset_index(drop=True)
    block = burn(zip(built.geometry, np.arange(1, len(built) + 1), strict=True))
    vg = burn(
        zip(streets.geometry, streets["vg"].astype("float32"), strict=True), "float32", MergeAlg.add
    )
    n_street = burn(((g, 1) for g in streets.geometry), "uint16", MergeAlg.add)

    is103, is101 = codes == 103, codes == 101
    percent[is103 & water] = 0
    on_street = is103 & ~water & (n_street > 0)
    percent[on_street] = vg[on_street] / n_street[on_street]

    n = len(built) + 1
    count = np.bincount(block[donor], minlength=n)
    mean = np.bincount(block[donor], weights=percent[donor], minlength=n) / np.maximum(count, 1)
    mean[count == 0] = np.nan
    mean[0] = np.nan
    need = (is101 | is103) & np.isnan(percent)
    empty = np.flatnonzero(np.isnan(mean) & (np.bincount(block[need], minlength=n) > 0))
    empty = empty[empty > 0]
    if empty.size:  # mean of the donor pixels in a ring around each empty block
        slot = np.arange(1, empty.size + 1)
        zone = burn(zip(built.geometry[empty - 1].buffer(fill_m), slot, strict=True))
        own = burn(zip(built.geometry[empty - 1], slot, strict=True))
        ring = (zone > 0) & (own == 0) & donor
        ring_n = np.bincount(zone[ring], minlength=slot.size + 1)
        ring_sum = np.bincount(zone[ring], weights=percent[ring], minlength=slot.size + 1)
        mean[empty] = np.where(ring_n[1:] > 0, ring_sum[1:] / np.maximum(ring_n[1:], 1), np.nan)
    in_block = need & (block > 0)
    percent[in_block] = mean[block[in_block]]
    outside = is101 & (block == 0) & np.isnan(percent)
    percent[outside] = _nearest(
        np.where(np.isfinite(mean[block]), block, 0), mean, outside, fill_m / transform.a
    )[outside]
    counts = {
        "unknown_code_pixels": int(unknown.sum()),
        "filled_street": int(on_street.sum()),
        "filled_block": int(in_block.sum()),
        "ring_blocks": int(empty.size),
        "filled_nearest": int(np.isfinite(percent[outside]).sum()),
        "unfilled_101_103": int(((is101 | is103) & np.isnan(percent)).sum()),
    }
    return percent, counts


def _nearest(block: np.ndarray, mean: np.ndarray, pending: np.ndarray, radius: float) -> np.ndarray:
    """Block mean of the nearest block pixel within radius (pixels), tile by tile."""
    pad = int(radius)
    out = np.full(block.shape, np.nan, "float32")
    tile = 2048
    for r0 in range(0, block.shape[0], tile):
        for c0 in range(0, block.shape[1], tile):
            if not pending[r0 : r0 + tile, c0 : c0 + tile].any():
                continue
            rs = slice(max(0, r0 - pad), r0 + tile + pad)
            cs = slice(max(0, c0 - pad), c0 + tile + pad)
            if not block[rs, cs].any():
                continue
            dist, (ir, ic) = distance_transform_edt(block[rs, cs] == 0, return_indices=True)
            value = np.where(dist <= radius, mean[block[rs, cs][ir, ic]], np.nan)
            core = (
                slice(r0 - rs.start, r0 - rs.start + tile),
                slice(c0 - cs.start, c0 - cs.start + tile),
            )
            out[r0 : r0 + tile, c0 : c0 + tile] = value[core]
    return out
