"""eval_min_cells: from how many valid cells on does an overpass day count in the evaluation?

Question
    The evaluation averages the error per overpass day with equal weight, and the verdicts
    rest on the paired difference d = MAE(L4) - MAE(L1) per day. Does a day of few patches add
    more noise to d than the days differ among themselves?

Data
    The cell tables of the comparison runs (predictions/comparison-<variant>-fold<k>/<year>.parquet,
    one row per valid 100 m cell: overpass, row, col, measurement, prediction) of the check
    years only (stages.comparison.check_years): the 2026 tables arise only once the evaluation
    at 2025 is fixed. Each fold run is one model (as a seed was); L1 and L4 of the same fold
    are paired, with the same cells (blst.evaluate.merge). A patch is the 16 x 16 cells of a
    patch position (patches/positions.parquet). Unit: the overpass day.

Method
    Per day and variant MAE = sum of absolute errors / valid cells. Large day: at least
    10 000 valid cells. From every large day 2 000 draws of k patches (k = 1, 2, 4, 8, 16,
    32), at random without replacement and contiguous (a random patch plus its k - 1 nearest
    patches by position, ties broken at random). Noise(k) = sqrt(mean over large days of the
    variance over draws of (subsample d - full-day d)); spread = SD of the full-day d over the
    large days.

Criterion (fixed before the run, decisions/README.md)
    Per model, on the contiguous draw with the check years together: the smallest k with
    Noise(k) below the spread, as k x 256 cells rounded up to the next 500. The minimum is the
    largest of the models' values. k = 1: no minimum beyond one patch; no k up to 32: reported.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402

from blst.evaluate import merge  # noqa: E402

KS = (1, 2, 4, 8, 16, 32)
LARGE_DAY, DRAWS, ROUND_TO = 10_000, 2_000, 500
VARIANTS = ("l1", "l4")


def day_patches(cfg, year: int, fold: int, positions: pd.DataFrame) -> pd.DataFrame:
    """One row per (day, patch position): valid cells and absolute error sum of both variants."""
    paths = [cfg.paths.predictions(f"comparison-{v}-fold{fold}", year) for v in VARIANTS]
    cells = merge.merge(paths, positions, cfg.patches.cells)  # fails unless both share the cells
    n = cfg.patches.cells
    t = pd.DataFrame(
        {
            "date": cells.overpass.astype(str),
            "row": cells.row.to_numpy() // n * n,
            "col": cells.col.to_numpy() // n * n,
            **{
                f"abs_{v}": np.abs(cells[f"err_{k}"].to_numpy(np.float64))
                for k, v in enumerate(VARIANTS)
            },
        }
    )
    g = t.groupby(["date", "row", "col"], sort=True)
    return g.agg(
        cells=("abs_l1", "size"),
        abs_error_sum_l1=("abs_l1", "sum"),
        abs_error_sum_l4=("abs_l4", "sum"),
    ).reset_index()


def diff(t: pd.DataFrame) -> float:
    return (t.abs_error_sum_l4.sum() - t.abs_error_sum_l1.sum()) / t.cells.sum()


def draws(day: pd.DataFrame, k: int, contiguous: bool, rng) -> np.ndarray:
    """Subsample d - full-day d for DRAWS draws of k patches of one day."""
    n = len(day)
    if contiguous:
        xy = day[["row", "col"]].to_numpy(float)
        dist = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        key = dist[rng.integers(0, n, DRAWS)] + rng.random((DRAWS, n)) * 1e-3
    else:
        key = rng.random((DRAWS, n))
    idx = np.argsort(key, axis=1)[:, :k]
    e = (day.abs_error_sum_l4 - day.abs_error_sum_l1).to_numpy()[idx].sum(1)
    return e / day.cells.to_numpy()[idx].sum(1) - diff(day)


def curve(large: list, contiguous: bool, rng) -> dict:
    """Noise(k) (pooled SD) and the pooled RMS of subsample minus full-day d."""
    out = {}
    for k in KS:
        dev = [draws(day, k, contiguous, rng) for day in large]
        out[k] = {
            "noise_K": float(np.sqrt(np.mean([v.var() for v in dev]))),
            "rms_K": float(np.sqrt(np.mean([np.mean(v**2) for v in dev]))),
        }
    return out


def minimum_k(cv: dict, spread: float, patch_cells: int) -> tuple:
    k = next((k for k in KS if cv[k]["noise_K"] < spread), None)
    return k, None if k is None else math.ceil(k * patch_cells / ROUND_TO) * ROUND_TO


def one_model(cfg, fold: int, years: list[int], positions: pd.DataFrame) -> dict:
    tables = {y: day_patches(cfg, y, fold, positions) for y in years}
    patch_cells = cfg.patches.cells**2
    res = {
        "days": {
            y: {d: int(g.cells.sum()) for d, g in t.groupby("date")} for y, t in tables.items()
        }
    }
    res["groups"] = {}
    for name, group in [*((str(y), [y]) for y in years), ("all", years)]:
        days = [g for y in group for _, g in tables[y].groupby("date")]
        large = [g for g in days if g.cells.sum() >= LARGE_DAY]
        spread = float(np.std([diff(g) for g in large], ddof=1))
        rng = np.random.default_rng(fold)
        cvs = {draw: curve(large, draw == "contiguous", rng) for draw in ("contiguous", "random")}
        k, cells = minimum_k(cvs["contiguous"], spread, patch_cells)
        res["groups"][name] = {
            "n_days": len(days),
            "n_large_days": len(large),
            "patches_per_large_day": sorted(len(g) for g in large),
            "spread_K": spread,
            "mean_full_day_d_K": float(np.mean([diff(g) for g in large])),
            "curve": cvs,
            "min_k_contiguous": k,
            "min_cells_contiguous": cells,
            "min_k_random": minimum_k(cvs["random"], spread, patch_cells)[0],
        }
    return res


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    years = list(cfg.stages.comparison.check_years)
    positions = pd.read_parquet(cfg.paths.positions)
    models = range(cfg.patches.folds)
    per = {f: one_model(cfg, f, years, positions) for f in models}
    ks = [per[f]["groups"]["all"]["min_k_contiguous"] for f in models]
    if None in ks:
        minimum, rule = None, "no k up to 32 meets the criterion for at least one model"
    else:
        minimum = max(per[f]["groups"]["all"]["min_cells_contiguous"] for f in models)
        rule = "one patch is enough" if max(ks) == 1 else "largest of the models"
    days = per[0]["days"]
    assert all(per[f]["days"] == days for f in models)
    out = {
        "unit": "overpass day; noise and spread in K of d = MAE(L4) - MAE(L1)",
        "years": years,
        "models": [f"comparison-l1/l4-fold{f}" for f in models],
        "min_k_per_model": ks,
        "minimum_cells": minimum,
        "rule": rule,
        "days_below_minimum": minimum
        and {y: sum(c < minimum for c in v.values()) for y, v in days.items()},
        "valid_cells_per_day": days,
        "per_model": {f: per[f]["groups"] for f in models},
    }
    _tree.write_result(out_dir, out)


if __name__ == "__main__":
    main()
