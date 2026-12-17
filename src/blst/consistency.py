"""Correction of a prediction to the 1 km values it refines.

The residual of each 1 km block (coarse LST minus the mean of the predicted cells) is added
back, as classical sharpening does, but interpolated between the block centres like the smooth
coarse input: a constant per block would leave steps at the 1 km lines. Interpolation spreads
part of a residual into the neighbouring blocks, so the correction is repeated.
"""

import numpy as np

from blst import grid, inputs


def match(values: np.ndarray, valid: np.ndarray, blocks: np.ndarray, passes: int) -> np.ndarray:
    """values (K, at 10 m or 100 m) with their 1 km means drawn to `blocks`.

    valid: the predicted 100 m cells; blocks: coarse LST per 1 km block. All three cover the
    same whole blocks.
    """
    factor = values.shape[0] // valid.shape[0]
    cells = grid.block_mean(values, factor) if factor > 1 else values
    cells = np.where(valid, cells, np.nan).astype(np.float64)
    weight = np.where(np.isfinite(blocks), grid.block_count(valid, 10), 0)
    total = np.zeros((10 * valid.shape[0], 10 * valid.shape[1]))
    for _ in range(passes):
        rest = np.where(weight > 0, blocks - grid.block_mean(cells, 10, skipna=True), 0.0)
        field = np.nan_to_num(inputs.smooth_field(rest, weight, 0, 0, *total.shape))
        total += field
        cells += grid.block_mean(field, 10)
    return (values + (total if factor > 1 else grid.block_mean(total, 10))).astype(np.float32)
