"""Merge folds: unseen area from the fold holding a cell out, known as mean of the rest.

Known area is the mean of the absolute errors of the other runs (chapter 3.7), not the error
of their mean prediction: an ensemble of four would lower the known error by itself.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from blst.paths import PREDICTION_COLUMNS

KEYS = ["overpass", "row", "col"]


def read_predictions(path: Path) -> pd.DataFrame:
    """One prediction table, overpass as category; fails if missing, empty or incomplete."""
    if not path.exists():
        raise FileNotFoundError(f"missing prediction table {path}")
    table = pd.read_parquet(path)
    if missing := set(PREDICTION_COLUMNS) - set(table.columns):
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    if table.empty:
        raise ValueError(f"{path} has no rows")
    table["overpass"] = table["overpass"].astype("category")
    return table.sort_values(KEYS, ignore_index=True)


def fold_of_cells(rows: np.ndarray, cols: np.ndarray, positions: pd.DataFrame, cells: int):
    """Fold of the patch position that contains each 100 m cell."""
    if (positions["row"] % cells).any() or (positions["col"] % cells).any():
        raise ValueError("patch positions are not on multiples of patches.cells")
    pr, pc = positions["row"].to_numpy() // cells, positions["col"].to_numpy() // cells
    grid = np.full((pr.max() + 2, pc.max() + 2), -1, dtype=np.int16)
    grid[pr, pc] = positions["fold"].to_numpy()
    r = np.minimum(rows // cells, grid.shape[0] - 1)
    c = np.minimum(cols // cells, grid.shape[1] - 1)
    fold = grid[r, c]
    if (fold < 0).any():
        raise ValueError(f"{int((fold < 0).sum())} predicted cells lie outside every position")
    return fold


def merge(paths: list[Path], positions: pd.DataFrame, cells: int) -> pd.DataFrame:
    """Cells of one method and year: overpass, row, col, lst, fold, err_<k> per run (pred - lst).

    `paths` are the fold runs in fold order, or one table for a method without folds.
    Every run must predict the same cells with the same measurement.
    """
    base = read_predictions(paths[0])
    out = base[[*KEYS, "lst"]].copy()
    out["fold"] = fold_of_cells(base["row"].to_numpy(), base["col"].to_numpy(), positions, cells)
    for k, path in enumerate(paths):
        table = base if k == 0 else read_predictions(path)
        same = len(table) == len(base) and all(
            np.array_equal(table[c].to_numpy(), base[c].to_numpy()) for c in ["row", "col", "lst"]
        )
        if not same or not table["overpass"].equals(base["overpass"]):
            raise ValueError(f"{path} does not predict the cells of {paths[0]}")
        out[f"err_{k}"] = (table["pred"] - table["lst"]).astype(np.float32)
    return out


def errors(cells: pd.DataFrame) -> np.ndarray:
    """Signed errors, one column per run."""
    return cells.filter(like="err_").to_numpy(dtype=np.float64)


def area_errors(cells: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Signed and absolute error per cell on the unseen and the known area."""
    e = errors(cells)
    if e.shape[1] == 1:  # no folds (coarse, tsharp): one prediction for both areas
        return {"unseen": (e[:, 0], np.abs(e[:, 0])), "known": (e[:, 0], np.abs(e[:, 0]))}
    unseen = e[np.arange(len(e)), cells["fold"].to_numpy()]
    others = e.shape[1] - 1
    known = (e.sum(axis=1) - unseen) / others
    known_abs = (np.abs(e).sum(axis=1) - np.abs(unseen)) / others
    return {"unseen": (unseen, np.abs(unseen)), "known": (known, known_abs)}


def per_day(code: np.ndarray, days: int, err: np.ndarray, ae: np.ndarray, mask: np.ndarray):
    """Cells, MAE and bias per day code over the masked cells."""
    n = np.bincount(code[mask], minlength=days)
    with np.errstate(invalid="ignore", divide="ignore"):
        mae = np.bincount(code[mask], weights=ae[mask], minlength=days) / n
        bias = np.bincount(code[mask], weights=err[mask], minlength=days) / n
    return n, mae, bias


def day_errors(cells: pd.DataFrame, folds: int, min_cells: int) -> pd.DataFrame:
    """MAE and bias per overpass day and area, merged ("all") and for each fold run alone.

    A fold's own number uses the cells it adds to the area: its held-out cells for the
    unseen area, all others for the known area. A day counts with at least min_cells cells
    entering the number.
    """
    code, overpasses = pd.factorize(cells["overpass"], sort=True)
    year = np.zeros(len(overpasses), dtype=int)
    year[code] = cells["year"].to_numpy()
    e, fold = errors(cells), cells["fold"].to_numpy()
    frames = []

    def add(area: str, part: str, mask: np.ndarray, err: np.ndarray, ae: np.ndarray) -> None:
        n, mae, bias = per_day(code, len(overpasses), err, ae, mask)
        keep = n > 0
        frames.append(
            pd.DataFrame(
                {"area": area, "part": part, "overpass": np.asarray(overpasses)[keep]}
                | {"year": year[keep], "cells": n[keep], "mae": mae[keep], "bias": bias[keep]}
            )
        )

    everything = np.ones(len(cells), dtype=bool)
    for area, (err, ae) in area_errors(cells).items():
        add(area, "all", everything, err, ae)
    for k in range(folds):
        err = e[:, k] if e.shape[1] > 1 else e[:, 0]
        add("unseen", f"fold{k}", fold == k, err, np.abs(err))
        add("known", f"fold{k}", fold != k, err, np.abs(err))
    out = pd.concat(frames, ignore_index=True)
    out["counts"] = out["cells"] >= min_cells
    return out
