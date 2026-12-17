"""3.10 TsHARP per overpass on the 1 km blocks, with the simplified fractional cover.

Agam et al. 2007, p. 548, eq. 9: f(NDVI) = a0 - a1 (1 - NDVI)^0.625, fitted by least squares
between the coarse LST and f at the coarse scale (eq. 1), applied to the fine NDVI, the
coarse residual added back over its block (eqs. 2, 3). The basis is averaged over the block
rather than taken of the block's mean NDVI, so the block mean is recovered exactly.
"""

from typing import TYPE_CHECKING

import numpy as np
import rasterio

from blst import grid, inputs
from blst.channels import BANDS
from blst.narrate import step
from blst.reference import Method, per_window

if TYPE_CHECKING:
    from blst.settings import Settings

EXPONENT = 0.625  # of the published basis function (eq. 9), not a choice of this work


def basis(ndvi: np.ndarray) -> np.ndarray:
    """Simplified fractional vegetation cover term (1 - NDVI)^0.625 (eq. 9)."""
    return (1 - ndvi) ** EXPONENT


def method(cfg: "Settings", name: str, force: bool = False) -> Method:
    """TsHARP fitted once per overpass over the whole area, applied window by window."""
    fits: dict[str, tuple[float, float, np.ndarray]] = {}

    def predict(overpass: str, row: int, col: int, w: inputs.Window) -> np.ndarray:
        if overpass not in fits:
            fits[overpass] = fit(cfg, overpass)
        return apply(cfg, fits[overpass], row, col, w.channels[0])

    def summary() -> dict:
        slopes = [a1 for _, a1, _ in fits.values()]
        return {"overpasses_fitted": len(fits), "a1_median_k": round(float(np.median(slopes)), 3)}

    return Method(["ndvi"], False, per_window(predict), summary)


def apply(
    cfg: "Settings", fitted: tuple[float, float, np.ndarray], row: int, col: int, ndvi: np.ndarray
) -> np.ndarray:
    """10 m LST of a window at cell (row, col): a0 - a1 f(NDVI) plus the residual of its block."""
    a0, a1, residual = fitted
    r0, c0 = grid.offset(cfg, 100)
    h, w = ndvi.shape
    # 1 km block of each 10 m pixel; beyond the area, where NDVI is NaN, the nearest one.
    ry = np.clip(((row - r0) * 10 + np.arange(h)) // 100, 0, residual.shape[0] - 1)
    rx = np.clip(((col - c0) * 10 + np.arange(w)) // 100, 0, residual.shape[1] - 1)
    return a0 - a1 * basis(ndvi) + residual[np.ix_(ry, rx)]


def fit(cfg: "Settings", overpass: str) -> tuple[float, float, np.ndarray]:
    """a0, a1 of eq. 9 over the blocks with a valid cell, and the residual of every block (K).

    Coarse LST is the coarse input (mean of the block's valid Landsat cells); the basis is
    the mean over the 10 m pixels of the block's valid cells (valid/<overpass>.tif).
    """
    with rasterio.open(cfg.paths.valid(overpass)) as src:
        valid = np.kron(src.read(1).astype(bool), np.ones((10, 10), bool))
    t, _ = inputs.coarse_blocks(cfg, overpass)
    return regress(valid, _ndvi(cfg, overpass), t, overpass)


def regress(
    valid: np.ndarray, ndvi: np.ndarray, coarse: np.ndarray, label: str
) -> tuple[float, float, np.ndarray]:
    """The fit of `fit` from the area's valid 10 m pixels, NDVI and 1 km coarse LST (K)."""
    x = grid.block_mean(np.where(valid, basis(ndvi), np.nan), 100, skipna=True)
    ok = np.isfinite(x) & np.isfinite(coarse)
    if ok.sum() < 3:
        raise ValueError(f"{label}: {ok.sum()} blocks with valid cells, too few to fit")
    slope, a0 = np.polyfit(x[ok], coarse[ok], 1)
    residual = coarse - (a0 + slope * x)  # NaN for a block without a valid cell
    step(f"tsharp: {label} a0 {a0:.2f} K, a1 {-slope:.2f} K on {ok.sum()} blocks")
    return float(a0), float(-slope), residual


def _ndvi(cfg: "Settings", overpass: str) -> np.ndarray:
    """NDVI of the whole area at 10 m, NaN where Sentinel-2 is invalid (as blst.channels)."""
    with rasterio.open(cfg.paths.sentinel2(overpass)) as src:
        red, nir = src.read([BANDS.index("B04") + 1, BANDS.index("B08") + 1]).astype(np.float32)
    bad = (red == inputs.S2_NODATA) | (nir == inputs.S2_NODATA)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(bad | (nir + red == 0), np.nan, (nir - red) / (nir + red))
