"""3.11 One run, one year: runs/<run>/ and inputs -> predictions/<run>/<year>.parquet.

A development run predicts its fixed windows, the state its training is judged on. A comparison
run predicts whole overpasses as the maps do (blst.maps.infer), corrected to the 1 km values.
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from blst import grid, inputs, model, report
from blst.channels import channels
from blst.evaluate import fine
from blst.maps import infer
from blst.narrate import step
from blst.patches import dataset, folds

if TYPE_CHECKING:
    from blst.settings import Run, Settings


def run(cfg: "Settings", run_name: str, year: int, force: bool = False) -> None:
    """One row per valid 100 m cell of every patch of the year, at all positions with a fold."""
    spec = cfg.runs[run_name]
    path = cfg.paths.predictions(run_name, year)
    if path.exists() and not force:
        step(f"predict: {path} exists, skipped")
        return
    table = dataset.patches(cfg, [year])
    # Positions in a block without any training patch belong to no fold: neither known nor
    # held out by one run, so they are not predicted (counted below).
    no_fold = int((table.fold == folds.NO_FOLD).sum())
    table = table[table.fold != folds.NO_FOLD]
    if table.empty:
        raise ValueError(f"no patch in {year}")
    predict = _windows if spec.stage == "development" else _overpasses
    out = predict(cfg, spec, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    counts = {"patches": len(table), "patches_without_fold": no_fold}
    counts |= {"overpasses": int(table.overpass.nunique()), "cells": len(out)}
    for key in out.columns[out.columns.str.startswith("pred")]:  # cell-weighted
        counts[f"mae_{key}"] = round(float((out[key] - out.lst).abs().mean()), 4)
    report.write(cfg, f"predict-{run_name}-{year}", counts)
    if spec.stage == "development":  # the 10 m tests of candidates 1 and 2
        fine.run(cfg, run_name, year, force=True)  # new predictions, so new tests


def _windows(cfg: "Settings", spec: "Run", table: pd.DataFrame) -> pd.DataFrame:
    """Each patch predicted on its own, with the averaged weights beside the final state."""
    predictors = {"pred": model.load(cfg, spec.name)}
    if spec.training.ema:
        predictors["pred_ema"] = model.load(cfg, spec.name, ema=True)
    names, n = channels(spec.variant), cfg.patches.cells
    parts = []
    for op, row, col in table[["overpass", "row", "col"]].itertuples(index=False):
        w = inputs.compose(cfg, op, row, col, n, names, smooth=spec.training.smooth_coarse)
        r, c = np.nonzero(w.valid)
        part = {"overpass": op, "row": r + row, "col": c + col, "lst": w.target[r, c]}
        for key, predict in predictors.items():
            part[key] = grid.block_mean(predict(w), 10)[r, c]
        parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def _overpasses(cfg: "Settings", spec: "Run", table: pd.DataFrame) -> pd.DataFrame:
    """Each overpass predicted as a map; the cells of its patches are kept."""
    net, names = model.load(cfg, spec.name), channels(spec.variant)
    parts = []
    for op, patches in table.groupby("overpass", observed=True):
        valid = infer.read_valid(cfg, op)
        fine_lst = infer.predict_overpass(cfg, op, [net], names, spec.training, valid)[0]
        parts.append(dataset.patch_cells(cfg, op, patches, valid, grid.block_mean(fine_lst, 10)))
    return pd.concat(parts, ignore_index=True)
