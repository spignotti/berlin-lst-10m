"""3.10 Random forest per variant and fold, fitted in chunks of trees and never stored.

Inputs are the variant's channels and the coarse input, target is the deviation of the
measured LST from the coarse input (as the network). Fitted on 100 m cell means, applied to
each 10 m pixel and averaged back to 100 m (thesis chapter 3, reference methods), then
corrected to the 1 km values by the caller (blst.consistency). A forest of
reference.forest.trees is too large to hold (about 46 MB per fully grown tree at 500 000
cells), so it is grown CHUNK trees at a time, each chunk with a fixed seed: every call grows
the same trees, uses each chunk and drops it. Only runs/<name>/config.yaml is written.
"""

import time
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor

from blst import grid, inputs
from blst.channels import channels
from blst.narrate import step
from blst.patches import dataset
from blst.reference import Method, Source

if TYPE_CHECKING:
    from blst.settings import Run, Settings

CHUNK = 50  # trees held in memory at once; does not change the forest


def method(cfg: "Settings", name: str, force: bool = False) -> Method:
    """forest-<variant>-fold<k>: inputs per split chosen once (or forced), then applied."""
    run = network_run(cfg, name)
    choice = chosen(cfg, name, force)

    def predict(source: Source) -> list[np.ndarray]:
        return [grid.block_mean(f, 10) for f in _fields(cfg, run, choice, source)]

    summary = {k: choice[k] for k in ("max_features", "oob_mae_k")}
    smooth = run.training.smooth_coarse
    return Method(channels(run.variant), smooth, predict, lambda: summary, corrected=True)


def fields(cfg: "Settings", name: str, windows: list[inputs.Window]) -> list[np.ndarray]:
    """The forest's 10 m LST (K) for composed windows (the variant's channels, its coarse form);
    NaN outside valid cells. Grows the forest anew with the stored choice."""
    run, choice = network_run(cfg, name), chosen(cfg, name)
    return _fields(cfg, run, choice, lambda: (("", 0, 0, w) for w in windows))


def network_run(cfg: "Settings", name: str) -> "Run":
    """The comparison run whose split the forest shares: same variant, same held-out fold."""
    _, variant, fold = name.split("-")
    return cfg.runs[f"comparison-{variant}-{fold}"]


def chosen(cfg: "Settings", name: str, force: bool = False) -> dict:
    """runs/<name>/config.yaml: the share of inputs per split and its out-of-bag MAE (K)."""
    path = cfg.paths.run(name) / "config.yaml"
    if force or not path.exists():
        choose(cfg, name, network_run(cfg, name))
    return yaml.safe_load(path.read_text())


def choose(cfg: "Settings", name: str, run: "Run") -> None:
    """Out-of-bag MAE of the whole forest for each share of max_features_grid; keep the least.

    Per cell, the predictions of the trees for which it is out of bag are summed over the
    chunks and divided by their number: the same estimate as scikit-learn's oob_prediction_.
    """
    spec, start = cfg.reference.forest, time.perf_counter()
    x, y = _xy(cfg, run)
    oob = {}
    for share in spec.max_features_grid:
        total, count = np.zeros(len(y)), np.zeros(len(y))
        for chunk in _chunks(cfg, run, x, y, share):
            for tree, drawn in zip(chunk.estimators_, chunk.estimators_samples_, strict=True):
                out = np.ones(len(y), bool)
                out[drawn] = False
                total[out] += tree.predict(x[out])
                count[out] += 1
            del chunk  # before the next chunk is grown
        if not count.all():
            raise ValueError(f"{name}: a cell is in the bag of every tree")
        oob[share] = round(float(np.abs(total / count - y).mean()), 4)
        step(f"forest: {name} max_features {share}: out-of-bag MAE {oob[share]} K")
    best = min(oob, key=oob.get)
    config = {
        "variant": run.variant,
        "fold": run.fold,
        "seed": run.fold,
        "cells": len(y),
        "trees": spec.trees,
        "chunk": CHUNK,
        "max_features": best,
        "oob_mae_k": oob[best],
        "oob_mae_k_per_share": oob,
        "choice_seconds": round(time.perf_counter() - start, 1),
    }
    path = cfg.paths.run(name) / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))


def _fields(cfg: "Settings", run: "Run", choice: dict, source: Source) -> list[np.ndarray]:
    """10 m LST per window: coarse plus the mean deviation over all trees, chunk by chunk.

    The windows are composed anew for every chunk (source), so memory holds one chunk.
    """
    x, y = _xy(cfg, run)
    sums = None
    for chunk in _chunks(cfg, run, x, y, choice["max_features"]):
        k = chunk.n_estimators
        part = [k * (w.coarse + _deviation(chunk, w)) for *_, w in source()]
        sums = part if sums is None else [s + p for s, p in zip(sums, part, strict=True)]
        del chunk  # before the next chunk is grown
    return [s / cfg.reference.forest.trees for s in sums]


def _deviation(chunk: RandomForestRegressor, w: inputs.Window) -> np.ndarray:
    """A chunk's mean deviation from the coarse input at each 10 m pixel of the valid cells."""
    pixels = np.kron(w.valid, np.ones((10, 10), bool))
    out = np.full(w.coarse.shape, np.nan, np.float32)
    out[pixels] = chunk.predict(np.column_stack([w.channels[:, pixels].T, w.coarse[pixels]]))
    return out


def _chunks(
    cfg: "Settings", run: "Run", x: np.ndarray, y: np.ndarray, share: float
) -> Iterator[RandomForestRegressor]:
    """The forest as fitted chunks of CHUNK fully grown trees, seeded by fold and chunk."""
    trees = cfg.reference.forest.trees
    for i, first in enumerate(range(0, trees, CHUNK)):
        seed = int(np.random.SeedSequence([run.fold, i]).generate_state(1)[0])
        yield RandomForestRegressor(
            n_estimators=min(CHUNK, trees - first),
            max_depth=None,  # fully grown
            min_samples_leaf=1,
            max_features=share,
            n_jobs=-1,
            random_state=seed,
        ).fit(x, y)


def _xy(cfg: "Settings", run: "Run") -> tuple[np.ndarray, np.ndarray]:
    """Inputs (channels, coarse) and target (deviation) of the training sample."""
    cells = sample(cfg, run)
    x = cells[[*channels(run.variant), "coarse"]].to_numpy(np.float32)
    return x, cells.deviation.to_numpy()


def sample(cfg: "Settings", run: "Run") -> pd.DataFrame:
    """A uniform random sample of reference.forest.cells valid 100 m cells of the run's training
    patches (training years, positions outside its held-out fold), seed = fold.

    Columns: overpass, row, col, the variant's channels and `coarse` as 100 m means, and the
    deviation of the measured LST from the coarse input (K).
    """
    table = dataset.training(cfg, run)
    total = int(table.valid_cells.sum())
    if not total:
        raise ValueError(f"{run.name}: no training cell")
    size = min(cfg.reference.forest.cells, total)
    if size < cfg.reference.forest.cells:
        step(f"forest: only {total} training cells, all of them used")
    take = np.sort(np.random.default_rng(run.fold).choice(total, size, replace=False))
    names, n = channels(run.variant), cfg.patches.cells
    ends = np.cumsum(table.valid_cells.to_numpy())
    parts = []
    for i, (op, row, col) in enumerate(table[["overpass", "row", "col"]].itertuples(index=False)):
        lo, hi = np.searchsorted(take, [ends[i] - table.valid_cells.iat[i], ends[i]])
        if lo == hi:
            continue
        w = inputs.compose(cfg, op, row, col, n, names, smooth=run.training.smooth_coarse)
        r, c = np.nonzero(w.valid)
        if len(r) != table.valid_cells.iat[i]:
            raise ValueError(f"{op} ({row}, {col}): valid cells differ from the patch index")
        pick = take[lo:hi] - (ends[i] - len(r))
        r, c = r[pick], c[pick]
        means = grid.block_mean(w.channels, 10)[:, r, c]
        coarse = grid.block_mean(w.coarse, 10)[r, c]
        part = {"overpass": op, "row": r + row, "col": c + col}
        part |= dict(zip(names, means, strict=True)) | {"coarse": coarse}
        parts.append(pd.DataFrame(part | {"deviation": w.target[r, c] - coarse}))
    return pd.concat(parts, ignore_index=True)
