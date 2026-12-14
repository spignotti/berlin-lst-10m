"""Building height and cover at 10 m from LoD2, area-exact."""

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import shapely
from odc.geo.geobox import GeoBox

from blst.sources import geoportal

if TYPE_CHECKING:
    from blst.settings import Settings


def cells(geoms: np.ndarray, gbox: GeoBox) -> tuple[np.ndarray, ...]:
    """(unit, row, col, area) of every overlap between a footprint and a cell of gbox."""
    t, (h, w), res = gbox.transform, gbox.shape, gbox.resolution.x
    bounds = shapely.bounds(geoms)
    c0 = np.clip(np.floor((bounds[:, 0] - t.c) / res), 0, w).astype(int)
    c1 = np.clip(np.ceil((bounds[:, 2] - t.c) / res), 0, w).astype(int)
    r0 = np.clip(np.floor((t.f - bounds[:, 3]) / res), 0, h).astype(int)
    r1 = np.clip(np.ceil((t.f - bounds[:, 1]) / res), 0, h).astype(int)
    ncols, nrows = c1 - c0, r1 - r0
    unit = np.repeat(np.arange(len(geoms)), ncols * nrows)
    k = np.arange(unit.size) - np.repeat(np.cumsum(ncols * nrows) - ncols * nrows, ncols * nrows)
    row, col = r0[unit] + k // ncols[unit], c0[unit] + k % ncols[unit]
    x, y = t.c + col * res, t.f - row * res
    area = shapely.area(shapely.intersection(shapely.box(x, y - res, x + res, y), geoms[unit]))
    keep = area > 1e-6
    return unit[keep], row[keep], col[keep], area[keep]


def layers(cfg: "Settings", vintage: int, gbox: GeoBox) -> tuple:
    """Mean height (m, weighted by building area in the cell, 0 without buildings), cover
    (0..1), highest building (m, for the surface model) and the number of units."""
    units = gpd.read_parquet(geoportal.buildings(cfg, vintage))
    geoms, heights = units.geometry.values, units["height"].to_numpy("float64")
    area, weighted = np.zeros(gbox.shape), np.zeros(gbox.shape)
    top = np.zeros(gbox.shape, "float32")
    for start in range(0, len(units), 20_000):
        unit, row, col, part = cells(geoms[start : start + 20_000], gbox)
        h = heights[start + unit]
        np.add.at(area, (row, col), part)
        np.add.at(weighted, (row, col), part * h)
        np.maximum.at(top, (row, col), h)
    height = np.divide(weighted, area, out=np.zeros_like(area), where=area > 0)
    cover = np.clip(area / gbox.resolution.x**2, 0, 1)
    return height.astype("float32"), cover.astype("float32"), top, len(units)
