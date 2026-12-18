"""The nested grid: 10 m pixels, 100 m cells and 1 km blocks on one origin in EPSG:25833.

The origin is the upper-left corner of the canonical Berlin grid, so every raster of
every stage lines up pixel for pixel. The configured area is a window of whole 1 km blocks
on this grid; the demo area is a smaller window on the same grid.
"""

from typing import TYPE_CHECKING

import numpy as np
from affine import Affine
from odc.geo.geobox import GeoBox

if TYPE_CHECKING:
    from blst.settings import Settings


def shape(cfg: "Settings", res_m: int) -> tuple[int, int]:
    """(rows, cols) of the area at a resolution of the grid."""
    west, south, east, north = cfg.area.bounds
    return round((north - south) / res_m), round((east - west) / res_m)


def offset(cfg: "Settings", res_m: int) -> tuple[int, int]:
    """(row, col) of the area's upper-left pixel in the global grid at that resolution."""
    west, _, _, north = cfg.area.bounds
    ox, oy = cfg.grid.origin
    return round((oy - north) / res_m), round((west - ox) / res_m)


def geobox(cfg: "Settings", res_m: int) -> GeoBox:
    """GeoBox of the area at 10, 100 or 1000 m."""
    west, _, _, north = cfg.area.bounds
    return GeoBox(shape(cfg, res_m), Affine(res_m, 0, west, 0, -res_m, north), cfg.grid.crs)


def block_mean(a: np.ndarray, factor: int, skipna: bool = False) -> np.ndarray:
    """Exact mean over factor x factor blocks of the last two axes.

    skipna=False: a block with any NaN is NaN (10 m to 100 m, every pixel must be valid).
    skipna=True: mean of the valid values, NaN if none (100 m cells to the 1 km coarse input).
    """
    *lead, h, w = a.shape
    if h % factor or w % factor:
        raise ValueError(f"shape {a.shape} is not a multiple of {factor}")
    blocks = a.reshape(*lead, h // factor, factor, w // factor, factor)
    if not skipna:
        return blocks.mean(axis=(-3, -1))
    valid = ~np.isnan(blocks)
    total = np.where(valid, blocks, 0).sum(axis=(-3, -1))
    count = valid.sum(axis=(-3, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def even_slope(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per block (n, s, s) of deviations from the block mean: the squared deviation that a
    plane fitted in the block explains, and the whole of it."""
    side = blocks.shape[-1]
    x = np.arange(side) - (side - 1) / 2
    along = (blocks.sum(2) @ x) ** 2 + (blocks.sum(1) @ x) ** 2
    return along / (side * (x @ x)), (blocks**2).sum((1, 2))


def block_count(valid: np.ndarray, factor: int) -> np.ndarray:
    """Number of valid entries per factor x factor block of the last two axes."""
    *lead, h, w = valid.shape
    return valid.reshape(*lead, h // factor, factor, w // factor, factor).sum(axis=(-3, -1))
