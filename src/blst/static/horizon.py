"""Horizon angles per direction, separately for buildings and vegetation."""

import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _band(dsm: np.ndarray, dy: np.ndarray, dx: np.ndarray, cell_m: float) -> np.ndarray:
    h, w = dsm.shape
    out = np.full((h, w), np.nan, dtype=np.float32)
    for y in prange(h):
        for x in range(w):
            z0 = dsm[y, x]
            if np.isnan(z0):
                continue
            highest = 0.0
            for r in range(dy.size):
                ty, tx = y + dy[r], x + dx[r]
                if ty < 0 or ty >= h or tx < 0 or tx >= w or np.isnan(dsm[ty, tx]):
                    continue
                angle = math.degrees(math.atan2(dsm[ty, tx] - z0, (r + 1) * cell_m))
                highest = max(highest, angle)
            out[y, x] = highest
    return out


def band(dsm: np.ndarray, azimuth_deg: float, radius: int, cell_m: float) -> np.ndarray:
    """Horizon elevation angle (deg, at least 0) of each pixel towards one azimuth.

    The azimuth counts clockwise from north, as the sun's does. The ray steps one cell at a
    time up to radius cells; each step looks at the nearest pixel, at the step's distance.
    """
    steps = np.arange(1, radius + 1)
    az = math.radians(azimuth_deg)
    dy = np.round(-np.cos(az) * steps).astype(np.int64)  # rows count southwards
    dx = np.round(np.sin(az) * steps).astype(np.int64)
    return _band(np.ascontiguousarray(dsm, dtype=np.float32), dy, dx, float(cell_m))
