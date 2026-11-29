"""Canonical raster grid — shared origin across all satellite sources.

All three sources (Landsat 100m, Sentinel-2 10m, ECOSTRESS 70m) write COGs
on the same canonical grid to ensure pixel-level alignment for downstream
stacking.  The 10m grid is the base; 20m (S2 SWIR/SCL native), 70m and
100m are derived by ``zoom_out``, which guarantees all origins match
exactly.

Grid origin (EPSG:25833, Berlin bbox):
    (369190, 5838410)

Example
-------
>>> from blst.grid import canon_grid_for_resolution
>>> from odc.stac import load as odc_load
>>> ds = odc_load(items=items, bands=bands, geobox=canon_grid_for_resolution(10))
"""

from __future__ import annotations

from functools import lru_cache

from odc.geo.geobox import GeoBox
from rasterio.warp import transform_bounds

from blst.constants import BERLIN_BBOX, TARGET_CRS, TARGET_RESOLUTION


@lru_cache(maxsize=1)
def canon_grid_10m() -> GeoBox:
    """Return the canonical 10m EPSG:25833 GeoBox for Berlin bbox."""
    bbox_25833 = transform_bounds("EPSG:4326", TARGET_CRS, *BERLIN_BBOX)
    return GeoBox.from_bbox(bbox_25833, crs=TARGET_CRS, resolution=10)


@lru_cache(maxsize=1)
def canon_grid_20m() -> GeoBox:
    """Return the canonical 20m EPSG:25833 GeoBox (2× nested from 10m).

    Native grid of Sentinel-2 SWIR (B11/B12) and SCL. Shares the 10m
    grid's origin (all origins match exactly). Note: the 10m grid has
    an odd pixel width (4699), so the 20m grid overshoots the 10m
    extent by one half-pixel on the east edge — benign, since the 20m
    source fully covers the 10m target and the extra column is
    discarded during reprojection.
    """
    return canon_grid_10m().zoom_out(2)


@lru_cache(maxsize=1)
def canon_grid_70m() -> GeoBox:
    """Return the canonical 70m EPSG:25833 GeoBox (7× nested from 10m)."""
    return canon_grid_10m().zoom_out(7)


@lru_cache(maxsize=1)
def canon_grid_100m() -> GeoBox:
    """Return the canonical 100m EPSG:25833 GeoBox (10× nested from 10m)."""
    return canon_grid_10m().zoom_out(10)


def canon_grid_for_resolution(res: int) -> GeoBox:
    """Return the canonical GeoBox for a given resolution.

    Parameters
    ----------
    res : int
        Target resolution in metres.  One of ``10``, ``20``, ``70``, ``100``.

    Returns
    -------
    GeoBox
        The canonical grid at *res*, guaranteed to share the same origin
        as all other resolutions.
    """
    return {10: canon_grid_10m, 20: canon_grid_20m, 70: canon_grid_70m, 100: canon_grid_100m}[res]()


def smoke_grid(bbox_wgs84: tuple[float, float, float, float]) -> GeoBox:
    """Return a 10 m canonical-aligned subset grid for a WGS84 bbox.

    The result is the largest 10 m grid aligned to the canonical origin
    that fits inside *bbox_wgs84*.  Used for local real-data smoke tests
    where the full Berlin grid is too large for a single DGM/LoD2 tile.

    Parameters
    ----------
    bbox_wgs84 :
        (west, south, east, north) in WGS84.
    """
    bbox_native = transform_bounds("EPSG:4326", TARGET_CRS, *bbox_wgs84)
    return GeoBox.from_bbox(bbox_native, crs=TARGET_CRS, resolution=TARGET_RESOLUTION)


def grid_from_cog(uri: str) -> GeoBox:
    """Infer the GeoBox from a rasterio-readable COG.

    Parameters
    ----------
    uri :
        Local path or ``gs://…`` URI of the COG.
    """
    import rasterio

    with rasterio.open(uri) as src:
        from odc.geo.geobox import GeoBox as _GB

        return _GB.from_rio(src)


__all__ = [
    "canon_grid_10m",
    "canon_grid_20m",
    "canon_grid_70m",
    "canon_grid_100m",
    "canon_grid_for_resolution",
    "smoke_grid",
    "grid_from_cog",
]


# ── analysis grid and tile windows (feature and training steps) ─────────────

_TILE = 2560  # 10 m tile size (512 x 5, 10 x 256)
_GRID_CRS = "EPSG:25833"


def analysis_grid_10m(bbox_wgs84: tuple[float, float, float, float] | None) -> GeoBox:
    """Return the 10 m analysis grid, optionally a canonical-aligned subset.

    ``None`` returns the full canonical Berlin grid. A bbox is snapped to
    the canonical **100 m lattice** (a multiple of both 10 m and 100 m) so
    that ``zoom_out(10)`` yields a 100 m analysis grid whose origin maps
    pixel-exactly onto the published 100 m Landsat COGs as well as the
    10 m layers.
    """
    import math

    if bbox_wgs84 is None:
        return canon_grid_10m()
    origin = canon_grid_10m().transform
    ox, oy = origin.xoff, origin.yoff
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", _GRID_CRS, *bbox_wgs84)
    step = 100.0
    # Snap outward on every edge so the subset fully contains the bbox
    # and stays on the canonical 100 m lattice (x grows east, y grows
    # south, so top/north uses floor, bottom/south uses ceil).
    x0 = ox + step * math.floor((minx - ox) / step)
    x1 = ox + step * math.ceil((maxx - ox) / step)
    y1 = oy - step * math.floor((oy - maxy) / step)
    y0 = oy - step * math.ceil((oy - miny) / step)
    return GeoBox.from_bbox((x0, y0, x1, y1), crs=_GRID_CRS, resolution=10)


def window_offset(src, analysis: GeoBox, res: float) -> tuple[int, int]:
    """Return (col_off, row_off) mapping analysis-grid indices onto *src* pixels."""
    col_off = round((analysis.transform.xoff - src.transform.xoff) / res)
    row_off = round((src.transform.yoff - analysis.transform.yoff) / res)
    return col_off, row_off


def tile_windows(analysis: GeoBox, tile: int = _TILE):
    """Yield ((r0, c0, r1, c1), Window) over the analysis grid, in tile steps."""
    from rasterio.windows import Window

    h, w = analysis.shape.y, analysis.shape.x
    for r0 in range(0, h, tile):
        r1 = min(r0 + tile, h)
        for c0 in range(0, w, tile):
            c1 = min(c0 + tile, w)
            yield (r0, c0, r1, c1), Window(c0, r0, c1 - c0, r1 - r0)  # type: ignore[call-arg]
