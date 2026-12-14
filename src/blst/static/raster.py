"""Raster helpers of the static layers: the widened grid, reading by pixel centres, writing."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import rasterio
from affine import Affine
from odc.geo.geobox import GeoBox

from blst.sources import geoportal

if TYPE_CHECKING:
    from blst.settings import Settings


def surface_geobox(cfg: "Settings") -> GeoBox:
    """10 m GeoBox of the area widened by the horizon radius."""
    west, south, east, north = geoportal.surface_bounds(cfg)
    res = cfg.grid.fine_m
    shape = (round((north - south) / res), round((east - west) / res))
    return GeoBox(shape, Affine(res, 0, west, 0, -res, north), cfg.grid.crs)


def crop(cfg: "Settings", a: np.ndarray) -> np.ndarray:
    """Cut an array on the surface GeoBox (last two axes) back to the area."""
    pad = round((cfg.area.bounds[0] - geoportal.surface_bounds(cfg)[0]) / cfg.grid.fine_m)
    return a[..., pad:-pad, pad:-pad] if pad else a


def from_fine(src: rasterio.DatasetReader, gbox: GeoBox, factor: int, reduce, rows: int = 100):
    """reduce() over the source pixels whose centres lie in each cell of gbox, strip by strip.

    The source has factor x factor pixels per cell but need not share the grid's corners
    (vegetation height is offset by 0.25 m, imperviousness by 0.8 pixels). reduce gets blocks
    of shape (rows, factor, cols, factor), nodata outside the source, and returns a tuple of
    (rows, cols) arrays; cells entirely outside the source become NaN.
    """
    t = src.transform
    if not np.isclose(t.a * factor, gbox.resolution.x):
        raise ValueError(f"{src.name}: {t.a} m pixels do not make {gbox.resolution.x} m cells")
    col0 = int(np.ceil((gbox.transform.c - t.c) / t.a - 0.5))
    row0 = int(np.ceil((t.f - gbox.transform.f) / -t.e - 0.5))
    h, w = gbox.shape
    first_col, first_row = col0 + np.arange(w) * factor, row0 + np.arange(h) * factor
    inside_col = (first_col + factor > 0) & (first_col < src.width)
    inside_row = (first_row + factor > 0) & (first_row < src.height)
    parts = []
    for r in range(0, h, rows):
        n = min(rows, h - r)
        window = rasterio.windows.Window(col0, row0 + r * factor, w * factor, n * factor)
        data = src.read(1, window=window, boundless=True, fill_value=src.nodata)
        parts.append(reduce(data.reshape(n, factor, w, factor)))
    out = [np.concatenate(p).astype("float32") for p in zip(*parts, strict=True)]
    for a in out:
        a[~(inside_row[:, None] & inside_col[None, :])] = np.nan
    return out


def write(path: Path, data: np.ndarray, gbox: GeoBox, nodata: float = np.nan) -> None:
    """One GeoTIFF (deflate, tiled) of a 2-D or band-first 3-D array on gbox."""
    bands = data[None] if data.ndim == 2 else data
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.tif")  # an interrupted stage must leave no half file
    with rasterio.open(part, "w", **profile(gbox, bands.shape[0], bands.dtype, nodata)) as dst:
        dst.write(bands)
    part.replace(path)


def profile(gbox: GeoBox, count: int, dtype, nodata: float) -> dict:
    return {
        "driver": "GTiff",
        "height": gbox.shape[0],
        "width": gbox.shape[1],
        "count": count,
        "dtype": np.dtype(dtype).name,
        "nodata": nodata,
        "crs": str(gbox.crs),
        "transform": gbox.transform,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "BIGTIFF": "IF_SAFER",
    }
