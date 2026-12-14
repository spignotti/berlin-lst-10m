"""Error by distance to trained area and Moran's I of the residuals."""

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from blst.evaluate.merge import errors
from blst.patches.folds import NO_FOLD


def distance_to_trained(positions: pd.DataFrame, cells: int, cell_m: float) -> np.ndarray:
    """Grid over global cell indices: distance (m) from each cell, in the fold that holds it
    out, to the nearest cell of a position the fold's run trained on (decisions/fold_geometry).

    positions: row, col, fold, train (number of training patches at the position). A position
    without a training patch is trained area for no run; cells without a fold stay NaN.
    """
    shape = (positions["row"].max() + cells, positions["col"].max() + cells)
    out = np.full(shape, np.nan)
    for k in sorted(set(positions["fold"]) - {NO_FOLD}):
        trained, held = np.zeros(shape, bool), np.zeros(shape, bool)
        for r, c, f, n in positions[["row", "col", "fold", "train"]].itertuples(index=False):
            if f == k:
                held[r : r + cells, c : c + cells] = True
            elif n > 0:
                trained[r : r + cells, c : c + cells] = True
        out[held] = distance_transform_edt(~trained)[held] * cell_m  # cell centre to centre
    return out


def distance_class(dist: np.ndarray, edges: list[float]) -> np.ndarray:
    """Class index: up to the first edge, between edges, from the last edge on (fold_geometry)."""
    cls = np.searchsorted(edges, dist, side="left")
    return np.where(dist >= edges[-1], len(edges), cls)


def class_labels(edges: list[float]) -> list[str]:
    """Readable names of the distance classes."""
    lower = [0, *edges[:-1]]
    return [f"{a:g}-{b:g} m" for a, b in zip(lower, edges, strict=True)] + [f">={edges[-1]:g} m"]


def by_distance(cells, ae, dist_grid, edges, counted: set[str]) -> pd.DataFrame:
    """Unseen MAE per distance class: per counting day, then the mean over days."""
    dist = dist_grid[cells["row"].to_numpy(), cells["col"].to_numpy()]
    frame = pd.DataFrame(
        {"overpass": cells["overpass"].astype(str), "cls": distance_class(dist, edges), "ae": ae}
    )
    frame = frame[frame["overpass"].isin(counted)]
    day = frame.groupby(["cls", "overpass"])["ae"].agg(["size", "mean"]).reset_index()
    out = day.groupby("cls").agg(
        n_days=("mean", "size"), cells=("size", "sum"), mae=("mean", "mean")
    )
    out.index = [class_labels(edges)[i] for i in out.index]
    return out.rename_axis("distance").reset_index()


def morans_i(rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> float:
    """Global Moran's I on grid cells, queen neighbours, row-standardised weights.

    Ported from the earlier evaluation: cells without a present neighbour stay in mean and
    variance with zero weight.
    """
    r, c = rows - rows.min() + 1, cols - cols.min() + 1
    shape = (r.max() + 2, c.max() + 2)  # a free border, so np.roll never wraps a value in
    present = np.zeros(shape, bool)
    present[r, c] = True
    z = np.zeros(shape)
    z[r, c] = values - values.mean()
    lag, degree = np.zeros(shape), np.zeros(shape, int)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
        lag += np.roll(z, (dr, dc), axis=(0, 1))
        degree += np.roll(present, (dr, dc), axis=(0, 1))
    deg, zc = degree[r, c], z[r, c]
    linked = deg > 0
    if len(values) < 2 or not linked.any() or (zc**2).sum() == 0:
        return np.nan
    numerator = (zc[linked] * lag[r, c][linked] / deg[linked]).sum()
    return len(values) / linked.sum() * numerator / (zc**2).sum()


def moran_table(cells: pd.DataFrame, counted: dict[int, set[str]]) -> pd.DataFrame:
    """Moran's I of the residuals of each fold run on its held-out cells, per counting day."""
    e, rows = errors(cells), []
    for k, days in counted.items():
        held = cells[cells["fold"] == k]
        err = e[(cells["fold"] == k).to_numpy(), k if e.shape[1] > 1 else 0]
        for overpass, idx in held.groupby("overpass", observed=True).indices.items():
            if overpass not in days:
                continue
            sub = held.iloc[idx]
            i = morans_i(sub["row"].to_numpy(), sub["col"].to_numpy(), err[idx])
            rows.append({"fold": k, "overpass": overpass, "cells": len(idx), "morans_i": i})
    return pd.DataFrame(rows)
