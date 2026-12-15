"""The two 10 m tests of the development: one run, its check year -> fine.csv.

Jump test (candidate 1, smooth coarse input): mean absolute step between neighbouring 10 m
pixels of the prediction across the 1 km lines (block edges and lines through block centres)
against the step across the other 100 m cell borders, inside the fixed patches. The excess
km / other - 1 is zero for a field without jumps at the 1 km lines.

Shifted-window test (candidate 2): MAE at 100 m of windows shifted by half a patch in both
directions against the fixed windows, on the cells the fixed windows cover, per overpass
day; the days that count (evaluate.min_cells) are averaged.
"""

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from blst import grid, inputs, model
from blst.channels import channels
from blst.maps.checks import Lines, border_steps
from blst.maps.infer import lattice
from blst.narrate import step
from blst.patches import dataset, folds

if TYPE_CHECKING:
    from blst.settings import Settings


def excess(sums: dict[str, list]) -> float:
    """Mean step at the 1 km lines over the mean step at the other cell borders, minus one."""
    (km, n_km), (cell, n_cell) = sums["km"], sums["cell"]
    if not n_km or not n_cell:
        raise ValueError("no pixel pair across a 1 km line or another cell border")
    return (km / n_km) / (cell / n_cell) - 1


def km_lines(cfg: "Settings") -> Lines:
    """Block edges and the lines through the block centres, in 10 m pixels."""
    block = cfg.grid.block_m // cfg.grid.fine_m
    return [("km", block, 0), ("km", block, block // 2)]


def run(cfg: "Settings", run_name: str, year: int, force: bool = False) -> None:
    """Both tests on the patches that blst predict uses; one row per year in fine.csv."""
    path = cfg.paths.fine(run_name)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["year"])
    if (old["year"] == year).any() and not force:
        step(f"fine: {run_name} {year} exists, skipped")
        return
    spec = cfg.runs[run_name]
    table = dataset.patches(cfg, [year])
    table = table[table.fold != folds.NO_FOLD]
    predict = model.load(cfg, run_name)
    names, n, smooth = channels(spec.variant), cfg.patches.cells, spec.training.smooth_coarse
    r0, c0 = grid.offset(cfg, 100)
    shape = grid.shape(cfg, 100)
    steps = {"km": [0.0, 0], "cell": [0.0, 0]}
    days = []
    for op, part in table.groupby("overpass", observed=True):
        errors = partial(_errors, cfg, op, names, smooth, predict)
        fixed = np.full(shape, np.nan)
        for row, col in part[["row", "col"]].itertuples(index=False):
            fine, err = errors(row, col)
            fixed[row - r0 : row - r0 + n, col - c0 : col - c0 + n] = err
            cells = np.repeat(np.repeat(np.isfinite(err), 10, 0), 10, 1)
            add = border_steps(np.where(cells, fine, np.nan), 10 * row, 10 * col, km_lines(cfg))
            for kind, (s, k) in add.items():
                steps[kind][0] += s
                steps[kind][1] += k
        shifted = _shifted(cfg, np.isfinite(fixed), errors)
        both = np.isfinite(fixed)
        if not np.isfinite(shifted[both]).all():
            raise ValueError(f"{run_name} {op}: a covered cell has no shifted prediction")
        days.append(
            {"overpass": op, "cells": int(both.sum())}
            | {"mae_fixed": np.abs(fixed[both]).mean(), "mae_shifted": np.abs(shifted[both]).mean()}
        )
    days = pd.DataFrame(days)
    counted = days[days.cells >= cfg.evaluate.min_cells]
    if counted.empty:
        raise ValueError(f"{run_name} {year}: no overpass day with {cfg.evaluate.min_cells} cells")
    row = {"run": run_name, "year": year, "n_days": len(counted), "cells": counted.cells.sum()}
    row |= {"step_km_k": steps["km"][0] / steps["km"][1]}
    row |= {"step_cell_k": steps["cell"][0] / steps["cell"][1], "jump_excess": excess(steps)}
    row |= {"mae_fixed_k": counted.mae_fixed.mean(), "mae_shifted_k": counted.mae_shifted.mean()}
    row["shift_diff_k"] = row["mae_shifted_k"] - row["mae_fixed_k"]
    out = pd.concat([old[old["year"] != year], pd.DataFrame([row])], ignore_index=True)[list(row)]
    out.to_csv(path, index=False, float_format="%.6g")
    step(
        f"{run_name} {year}: steps at the 1 km lines {row['jump_excess']:+.0%} above other cell "
        f"borders, error on shifted windows {row['shift_diff_k']:+.4f} K above fixed ones"
    )


def _errors(cfg, overpass, names, smooth, predict, row, col) -> tuple[np.ndarray, np.ndarray]:
    """Prediction at 10 m of the window at (row, col) and its error at 100 m on valid cells."""
    w = inputs.compose(cfg, overpass, row, col, cfg.patches.cells, names, smooth=smooth)
    fine = predict(w)
    return fine, np.where(w.valid, grid.block_mean(fine, 10) - w.target, np.nan)


def _shifted(cfg: "Settings", covered: np.ndarray, errors) -> np.ndarray:
    """Errors at 100 m of the windows shifted by half a patch, on the covered cells only."""
    n = cfg.patches.cells
    r0, c0 = grid.offset(cfg, 100)
    padded = np.pad(covered, n)
    out = np.full(covered.shape, np.nan)
    for row, col in lattice(cfg, n // 2):
        r, c = row - r0, col - c0
        cover = padded[r + n : r + 2 * n, c + n : c + 2 * n]
        if not cover.any():
            continue
        _, err = errors(row, col)
        top, left = max(r, 0), max(c, 0)
        bottom, right = min(r + n, covered.shape[0]), min(c + n, covered.shape[1])
        inner = err[top - r : bottom - r, left - c : right - c]
        here = covered[top:bottom, left:right]
        out[top:bottom, left:right][here] = inner[here]
    return out
