"""Normalisation of a run from the sums over its training years and positions."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from blst.channels import BY_NAME, transform
from blst.narrate import step
from blst.patches import folds
from blst.patches.index import min_cells

if TYPE_CHECKING:
    from blst.settings import Run, Settings

Scaler = dict[str, tuple[float, float]]  # channel -> (mean, std) after its transform


def fit(cfg: "Settings", run: "Run") -> Scaler:
    """Mean and standard deviation per channel over the run's training patches.

    Training patches: training years of the run's stage, positions outside the blocks the run
    holds out, at least patches.min_valid_share valid cells. Shadows stay untransformed; a
    channel constant over the training patches (e.g. no rain in a short demo) is only centred.
    """
    index = pd.read_parquet(cfg.paths.patch_index)
    positions = pd.read_parquet(cfg.paths.positions)
    held = folds.held_out(positions, run.fold)
    keep = positions[
        [(r, c) not in held for r, c in zip(positions.block_row, positions.block_col, strict=True)]
    ]
    years = getattr(cfg.stages, run.stage).train_years
    rows = index[index.year.isin(years) & (index.valid_cells >= min_cells(cfg))]
    rows = rows.merge(keep[["row", "col"]], on=["row", "col"])
    if rows.empty:
        raise ValueError(f"{run.name}: no training patch for the scaler")
    n = rows.pixels.sum()
    scaler: Scaler = {}
    for name, channel in BY_NAME.items():
        if channel.scaling == "identity":
            scaler[name] = (0.0, 1.0)
            continue
        mean = rows[f"sum_{name}"].sum() / n
        std = float(np.sqrt(max(rows[f"sumsq_{name}"].sum() / n - mean**2, 0.0)))
        if std <= 1e-6 * max(1.0, abs(mean)):  # constant in training (rounding aside)
            step(f"scaler: {name} is constant over the training patches, only centred")
            std = 1.0
        scaler[name] = (float(mean), std)
    return scaler


def apply(scaler: Scaler, names: list[str], channels: np.ndarray) -> np.ndarray:
    """Transform and z-score each channel; non-finite values become 0 after scaling."""
    out = np.empty_like(channels, dtype=np.float32)
    for i, name in enumerate(names):
        mean, std = scaler[name]
        out[i] = (transform(name, channels[i]) - mean) / std
    out[~np.isfinite(out)] = 0.0
    return out
