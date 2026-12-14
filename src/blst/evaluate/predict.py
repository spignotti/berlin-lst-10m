"""3.11 One run, one year: runs/<run>/ and inputs -> predictions/<run>/<year>.parquet."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from blst import grid, inputs, model, report
from blst.channels import channels
from blst.evaluate import fine
from blst.narrate import step
from blst.patches import dataset, folds
from blst.paths import PREDICTION_COLUMNS

if TYPE_CHECKING:
    from blst.settings import Settings


def run(cfg: "Settings", run_name: str, year: int, force: bool = False) -> None:
    """One row per valid 100 m cell of every patch of the year, at all positions."""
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
    predictors = {"pred": model.load(cfg, run_name)}
    if spec.training.ema:
        predictors["pred_ema"] = model.load(cfg, run_name, ema=True)
    names, n = channels(spec.variant), cfg.patches.cells
    parts = []
    for op, row, col in table[["overpass", "row", "col"]].itertuples(index=False):
        w = inputs.compose(cfg, op, row, col, n, names, smooth=spec.training.smooth_coarse)
        r, c = np.nonzero(w.valid)
        part = {"overpass": op, "row": r + row, "col": c + col, "lst": w.target[r, c]}
        for key, predict in predictors.items():
            part[key] = grid.block_mean(predict(w), 10)[r, c]
        part["coarse"] = grid.block_mean(w.coarse, 10)[r, c]  # for the report only
        parts.append(pd.DataFrame(part))
    out = pd.concat(parts, ignore_index=True)
    columns = out[[*PREDICTION_COLUMNS, *(["pred_ema"] if "pred_ema" in predictors else [])]]
    path.parent.mkdir(parents=True, exist_ok=True)
    columns.to_parquet(path, index=False)
    counts = {"patches": len(table), "patches_without_fold": no_fold}
    counts |= {"overpasses": int(table.overpass.nunique()), "cells": len(out)}
    for key in [*predictors, "coarse"]:  # cell-weighted, for a first look only
        counts[f"mae_{key}"] = round(float((out[key] - out.lst).abs().mean()), 4)
    report.write(cfg, f"predict-{run_name}-{year}", counts)
    if spec.stage == "development":  # the 10 m tests of candidates 1 and 2
        fine.run(cfg, run_name, year, force=True)  # new predictions, so new tests
