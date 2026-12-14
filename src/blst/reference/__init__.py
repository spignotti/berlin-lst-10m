"""3.10 Reference methods: the coarse input, TsHARP and a random forest, scored like a run.

Each writes predictions/<name>/<year>.parquet in the form of blst.evaluate.predict: the
year's patches at every position with a fold, one row per valid 100 m cell, prediction =
the method's 10 m result averaged exactly to 100 m.
"""

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from blst import grid, inputs, report
from blst.narrate import step
from blst.patches import dataset, folds
from blst.paths import PREDICTION_COLUMNS

if TYPE_CHECKING:
    from blst.settings import Settings

# Each call composes the year's patches anew: (overpass, row, col, window), in table order.
Source = Callable[[], Iterator[tuple[str, int, int, inputs.Window]]]
# (overpass, row, col, window) -> LST (K) at 10 m; only pixels of valid cells are read.
Field = Callable[[str, int, int, inputs.Window], np.ndarray]


@dataclass
class Method:
    channels: list[str]  # channels composed per window
    smooth: bool  # coarse input as the smooth field (training.smooth_coarse)
    predict: Callable[[Source], list[np.ndarray]]  # 100 m LST (K) per patch, in source order
    summary: Callable[[], dict] = field(default=dict)  # extra counts for the report


def per_window(field_of: Field) -> Callable[[Source], list[np.ndarray]]:
    """A method that maps each window on its own, averaged exactly to 100 m."""
    return lambda source: [grid.block_mean(field_of(*item), 10) for item in source()]


def run(cfg: "Settings", name: str, year: int, force: bool = False) -> None:
    """One reference method for one year: `blst reference <name> <year>`."""
    from blst.reference import coarse, forest, tsharp

    if name not in cfg.reference_names:
        raise ValueError(f"{name!r} is not one of {cfg.reference_names}")
    path = cfg.paths.predictions(name, year)
    if path.exists() and not force:
        step(f"reference: {path} exists, skipped")
        return
    start = time.perf_counter()
    method = {"coarse": coarse, "tsharp": tsharp}.get(name, forest).method(cfg, name, force)
    table = dataset.patches(cfg, [year])
    no_fold = int((table.fold == folds.NO_FOLD).sum())
    table = table[table.fold != folds.NO_FOLD]  # as blst.evaluate.predict
    if table.empty:
        raise ValueError(f"no patch in {year}")
    patches = list(table[["overpass", "row", "col"]].itertuples(index=False))
    kept: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # target, valid of each patch (first pass)

    def source() -> Iterator[tuple[str, int, int, inputs.Window]]:
        for i, (op, row, col) in enumerate(patches):
            n = cfg.patches.cells
            w = inputs.compose(cfg, op, row, col, n, method.channels, smooth=method.smooth)
            kept.setdefault(i, (w.target, w.valid))
            yield op, row, col, w

    parts = []
    for i, ((op, row, col), pred) in enumerate(zip(patches, method.predict(source), strict=True)):
        target, valid = kept[i]
        r, c = np.nonzero(valid)
        part = {"overpass": op, "row": r + row, "col": c + col, "lst": target[r, c]}
        parts.append(pd.DataFrame(part | {"pred": pred[r, c]}))
    out = pd.concat(parts, ignore_index=True)[list(PREDICTION_COLUMNS)]
    if not np.isfinite(out.pred).all():
        raise ValueError(f"{name} {year}: prediction missing in a valid cell")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    counts = {"patches": len(table), "patches_without_fold": no_fold}
    counts |= {"overpasses": int(table.overpass.nunique()), "cells": len(out)}
    counts["mae_pred"] = round(float((out.pred - out.lst).abs().mean()), 4)  # cell-weighted
    counts |= method.summary()
    counts["seconds"] = round(time.perf_counter() - start, 1)
    report.write(cfg, f"reference-{name}-{year}", counts)
