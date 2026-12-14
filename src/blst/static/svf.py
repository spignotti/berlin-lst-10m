"""Sky view factor at 10 m."""

from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from xrspatial import sky_view_factor

if TYPE_CHECKING:
    from blst.settings import Settings


def svf(cfg: "Settings", dsm: np.ndarray) -> np.ndarray:
    """Sky view factor (0..1) of a surface model (Zakek 2011, xarray-spatial), NaN where it is."""
    res = float(cfg.grid.fine_m)
    out = sky_view_factor(
        xr.DataArray(dsm.astype("float64"), dims=("y", "x")),
        max_radius=round(cfg.static.svf_radius_m / res),
        n_directions=cfg.static.svf_directions,
        cellsize_x=res,
        cellsize_y=res,
    )
    return out.values.astype("float32")
