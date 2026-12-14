"""Vegetation height and canopy cover at 10 m from the 1 m raster."""

from typing import TYPE_CHECKING

import numpy as np
import rasterio
from odc.geo.geobox import GeoBox

from blst.sources import geoportal
from blst.static.raster import from_fine

if TYPE_CHECKING:
    from blst.settings import Settings

DECIMETRE = 0.1  # the Umweltatlas raster stores decimetres


def layers(cfg: "Settings", vintage: int, gbox: GeoBox) -> tuple[np.ndarray, ...]:
    """Mean height (m) over the vegetated 1 m pixels (0 without), highest pixel (m) and canopy
    cover (share of all pixels strictly above the canopy threshold) per cell of gbox."""
    threshold = cfg.static.canopy_threshold_m

    def reduce(blocks: np.ndarray) -> tuple[np.ndarray, ...]:
        vegetated = blocks != nodata
        height = np.where(vegetated, blocks.astype("float32") * DECIMETRE, 0)
        count = vegetated.sum(axis=(1, 3))
        total = height.sum(axis=(1, 3))
        mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        return mean, height.max(axis=(1, 3)), (height > threshold).mean(axis=(1, 3))

    with rasterio.open(geoportal.vegetation_height(cfg, vintage)) as src:
        nodata = src.nodata
        if nodata is None:
            raise ValueError(f"{src.name}: no nodata value; non-vegetated pixels are unknown")
        return tuple(from_fine(src, gbox, round(gbox.resolution.x / src.res[0]), reduce))
