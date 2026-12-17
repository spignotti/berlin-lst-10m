"""3.7 What the structure and shadow channels add to Sentinel-2: patches/ and inputs -> results/.

On a sample of the comparison training patches, always predicting folds held out of the fit with
gradient boosted trees:
overlap_channels.csv     share of each channel's variance that the spectral channels explain, per
                         10 m pixel, per pixel with its surroundings, and per 100 m cell
overlap_deviation.csv    share of the variance of the LST deviation from the coarse input that
                         each set of channels explains, per 100 m cell
overlap_spearman.csv     rank correlation of all channels with each other, per 100 m cell
Weather is one value per overpass, the same in every cell, and has no share in this.
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

from blst import grid, inputs
from blst.channels import channels
from blst.narrate import step
from blst.patches import dataset, folds

if TYPE_CHECKING:
    from blst.settings import Settings

SURROUNDINGS_PX = (5, 11, 31)  # side of the windows whose mean and spread describe them
PIXELS = 150  # per patch


def sample(cfg: "Settings") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pixels, cells): the channels of sampled 10 m pixels with the surroundings of the spectral
    ones, and of every valid 100 m cell with the coarse input and the LST deviation from it."""
    names, spectral = channels("l3"), channels("l1")
    table = dataset.patches(cfg, cfg.stages.comparison.train_years)
    by_fold = table[table.fold != folds.NO_FOLD].groupby("fold")
    size = min(cfg.describe.overlap_patches, int(by_fold.size().min()))
    rng, n = np.random.default_rng(0), cfg.patches.cells
    pixels, cells = [], []
    for p in by_fold.sample(size, random_state=0).itertuples():
        w = inputs.compose(cfg, p.overpass, p.row, p.col, n, names, smooth=True)
        r, c = np.nonzero(w.valid)
        means, coarse = (
            grid.block_mean(w.channels, 10)[:, r, c],
            grid.block_mean(w.coarse, 10)[r, c],
        )
        cell = dict(zip(names, means, strict=True)) | {"coarse": coarse}
        cells.append(pd.DataFrame(cell | {"deviation": w.target[r, c] - coarse, "fold": p.fold}))
        r, c = np.nonzero(np.kron(w.valid, np.ones((10, 10), bool)))
        pick = rng.choice(len(r), min(PIXELS, len(r)), replace=False)
        r, c = r[pick], c[pick]
        pixel = dict(zip(names, w.channels[:, r, c], strict=True)) | {"fold": p.fold}
        bands = np.nan_to_num(w.channels[: len(spectral)]).astype(np.float64)
        for px in SURROUNDINGS_PX:
            mean, square = (uniform_filter(v, (0, px, px)) for v in (bands, bands**2))
            spread = np.sqrt(np.clip(square - mean**2, 0, None))
            for i, name in enumerate(spectral):
                pixel |= {f"{name}_mean{px}": mean[i, r, c], f"{name}_std{px}": spread[i, r, c]}
        pixels.append(pd.DataFrame(pixel))
    return pd.concat(pixels, ignore_index=True), pd.concat(cells, ignore_index=True)


def explained(table: pd.DataFrame, features: list[str], target: str) -> float:
    """R2 of `target` from `features`, every fold predicted by a fit on the others."""
    x, y, fold = table[features].to_numpy(), table[target].to_numpy(), table.fold.to_numpy()
    pred = np.empty(len(y))
    for k in np.unique(fold):
        trees = HistGradientBoostingRegressor(max_iter=250, random_state=0)
        pred[fold == k] = trees.fit(x[fold != k], y[fold != k]).predict(x[fold == k])
    return r2_score(y, pred)


def run(cfg: "Settings") -> dict:
    """Write the three tables; returns the shares per 100 m cell for the report."""
    pixels, cells = sample(cfg)
    spectral, names = channels("l1"), channels("l3")
    around = [c for c in pixels if c not in names and c != "fold"]
    rows = []
    for name in names[len(spectral) :]:
        row = {"channel": name, "pixel_10m": explained(pixels, spectral, name)}
        row["pixel_10m_surroundings"] = explained(pixels, spectral + around, name)
        rows.append(row | {"cell_100m": explained(cells, spectral, name)})
        step(f"overlap: {name} {rows[-1]['cell_100m']:.0%} explained by Sentinel-2 at 100 m")
    shares = pd.DataFrame(rows)
    sets = {"spectral": spectral, "structure + shadow": names[len(spectral) :]}
    sets |= {"spectral + structure": channels("l2"), "spectral + structure + shadow": names}
    deviation = pd.DataFrame(
        {"channels": k, "r2": explained(cells, [*v, "coarse"], "deviation")}
        for k, v in sets.items()
    )
    out = cfg.paths.results
    shares.to_csv(out / "overlap_channels.csv", index=False, float_format="%.4g")
    deviation.to_csv(out / "overlap_deviation.csv", index=False, float_format="%.4g")
    rho = cells.drop(columns="fold").corr("spearman").rename_axis("channel")
    rho.to_csv(out / "overlap_spearman.csv", float_format="%.4g")
    return {
        "overlap_cells": len(cells),
        "overlap_100m": dict(zip(shares.channel, shares.cell_100m.round(2), strict=True)),
        "overlap_deviation": dict(zip(deviation.channels, deviation.r2.round(2), strict=True)),
    }
