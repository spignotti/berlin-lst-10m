"""precipitation_window: over how many hours before the overpass should rain be summed?

Question
    12, 24, 48 or 72 h. Which window explains most of how strongly the usual thermal pattern
    of Berlin shows on a given Landsat scene?

Data
    The Landsat scenes (frames) of the overpasses 2017 to 2023 in overpasses.parquet, each as
    the pipeline's 100 m scene target (blst.landsat.scene_target, before the frames of an
    overpass are merged), cells inside Berlin; scenes with at least 5 000 valid cells.
    Weather: the pipeline's values from raw ERA5-Land (blst.weather.at: Berlin mean of the
    bilinear field), air temperature, radiation and wind at the overpass hour, precipitation
    summed over the w hours before it. Unit: the scene; two frames of a day share their
    weather (resampling whole days is reported next to it).

Method (fixed before the first R^2 was computed)
    residual   = valid cell minus the mean of the valid cells of its 1 km block (>= 50 cells).
    pattern    = mean residual per cell over the scenes of the training years only,
                 recomputed in every leave-one-year-out fold; cells need >= 20 scenes.
    amplitude  = OLS slope of a scene's residuals on the pattern (needs >= 1 000 cells).
                 Held-out scenes use the pattern of the training years.
    model      = OLS of amplitude on t2m, radiation, wind and log(1 + precipitation sum in
                 mm), predictors standardised on the training fold.
    score      = leave-one-year-out R^2 over all out-of-fold predictions, 1 - SSE / SS_total
                 around the mean of all observed amplitudes (mean of the per-year R^2 reported
                 as a second aggregation).
    bootstrap  = 5 000 resamples of the scenes (seed 0) of the out-of-fold predictions.

Criterion (fixed before the run)
    The window with the highest R^2 is taken if the 95 % bootstrap interval of its difference
    to the second best excludes zero. Otherwise 48 h. Reported alongside: R^2 without
    precipitation.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402

from blst import weather  # noqa: E402

WINDOWS = (12, 24, 48, 72)
FALLBACK_H = 48
MIN_CLEAR_SCENE, MIN_CLEAR_BLOCK, MIN_SCENES_CELL, MIN_CELLS_FIT = 5000, 50, 20, 1000
N_BOOT, SEED = 5000, 0


# ── scenes and amplitude (also used by decisions/weather_scalars) ─────────


def scene_data(cfg) -> tuple[pd.DataFrame, np.ndarray]:
    """Scenes with enough valid cells and their block residuals; prints the counts."""
    scenes, lst = _tree.scene_targets(cfg, _tree.overpasses(cfg))
    clear = np.isfinite(lst).sum((1, 2))
    keep = clear >= MIN_CLEAR_SCENE
    print(f"scenes 2017-2023: {len(scenes)}, with >= {MIN_CLEAR_SCENE} valid cells: {keep.sum()}")
    resid = _tree.block_residual(cfg, lst[keep], MIN_CLEAR_BLOCK)
    return scenes[keep].reset_index(drop=True).assign(n_scenes_all=len(scenes)), resid


def pattern_of(resid: np.ndarray) -> np.ndarray:
    """Mean residual per cell over the given scenes; NaN where fewer than 20 scenes have one."""
    n = np.isfinite(resid).sum(0)
    return np.where(n >= MIN_SCENES_CELL, np.nansum(resid, 0) / np.maximum(n, 1), np.nan)


def amplitude(resid: np.ndarray, pattern: np.ndarray) -> float:
    """OLS slope of one scene's residuals on the pattern."""
    ok = np.isfinite(resid) & np.isfinite(pattern)
    if ok.sum() < MIN_CELLS_FIT:
        return np.nan
    return float(np.cov(pattern[ok], resid[ok])[0, 1] / np.var(pattern[ok], ddof=1))


def loyo(year: np.ndarray, resid: np.ndarray, designs: dict) -> tuple[np.ndarray, dict]:
    """Out-of-fold amplitude and the out-of-fold predictions of every design matrix."""
    y = np.full(len(year), np.nan)
    pred = {name: np.full(len(year), np.nan) for name in designs}
    for held in np.unique(year):
        tr, te = year != held, year == held
        pattern = pattern_of(resid[tr])
        amp = np.array([amplitude(r, pattern) for r in resid])
        y[te] = amp[te]
        fit = tr & np.isfinite(amp)
        for name, x in designs.items():
            sc = StandardScaler().fit(x[fit])
            model = LinearRegression().fit(sc.transform(x[fit]), amp[fit])
            pred[name][te] = model.predict(sc.transform(x[te]))
    return y, pred


def r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def interval(a: np.ndarray) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def bootstrap(y: np.ndarray, pred: dict, idx: list) -> dict:
    """R^2 of every model on each resample of fixed out-of-fold predictions."""
    return {k: np.array([r2(y[i], p[i]) for i in idx]) for k, p in pred.items()}


def day_resamples(day: np.ndarray, rng, n: int | None = None) -> list[np.ndarray]:
    """n (default N_BOOT) resamples of whole days, as scene indices."""
    groups = [np.flatnonzero(day == d) for d in np.unique(day)]
    picks = rng.integers(0, len(groups), (n or N_BOOT, len(groups)))
    return [np.concatenate([groups[g] for g in row]) for row in picks]


# ── weather ───────────────────────────────────────────────────────────────


def weather_table(cfg, scenes: pd.DataFrame) -> pd.DataFrame:
    """Per scene: t2m, ssrd, wind and the precipitation sums tp_<w> (mm)."""
    months: dict = {}
    by_hour: dict = {}  # the frames of an overpass share the hour
    for when in scenes.when:
        hour = weather.overpass_hour(when)
        if hour not in by_hour:
            values = {w: _tree.weather_at(cfg, when, months, w) for w in WINDOWS}
            row = {k: values[FALLBACK_H][k] for k in ("t2m", "ssrd", "wind")}
            by_hour[hour] = row | {f"tp_{w}": values[w]["precip_48h"] for w in WINDOWS}
    return pd.DataFrame([by_hour[weather.overpass_hour(w)] for w in scenes.when])


def stage_agreement(cfg, scenes: pd.DataFrame, wx: pd.DataFrame) -> dict:
    """The 48 h values against weather.parquet of the overpass (second way)."""
    stage = pd.read_parquet(cfg.paths.weather).set_index("overpass").loc[scenes.overpass]
    pairs = {"t2m": "t2m", "ssrd": "ssrd", "wind": "wind", f"tp_{FALLBACK_H}": "precip_48h"}
    return {
        k: float(np.abs(wx[k].to_numpy() - stage[s].to_numpy()).max()) for k, s in pairs.items()
    }


# ── analysis ──────────────────────────────────────────────────────────────


def designs(wx: pd.DataFrame) -> dict:
    base = [wx.t2m, wx.ssrd, wx.wind]
    out = {"none": np.column_stack(base)}
    out |= {f"{w}h": np.column_stack([*base, np.log1p(wx[f"tp_{w}"])]) for w in WINDOWS}
    return out


def analyse(scenes: pd.DataFrame, resid: np.ndarray, wx: pd.DataFrame) -> dict:
    year = scenes.year.to_numpy()
    y, pred = loyo(year, resid, designs(wx))
    ok = np.isfinite(y)
    y, pred, year = y[ok], {k: p[ok] for k, p in pred.items()}, year[ok]
    wx, day = wx[ok].reset_index(drop=True), scenes.overpass.to_numpy()[ok]
    print(f"scenes with an amplitude: {ok.sum()} on {len(set(day))} days")

    point = {k: r2(y, p) for k, p in pred.items()}
    best, second = sorted(WINDOWS, key=lambda w: -point[f"{w}h"])[:2]
    rng = np.random.default_rng(SEED)
    boot = bootstrap(y, pred, list(rng.integers(0, len(y), (N_BOOT, len(y)))))
    ci = interval(boot[f"{best}h"] - boot[f"{second}h"])
    by_day = bootstrap(y, pred, day_resamples(day, rng))
    return {
        "scenes": {
            "all": int(scenes.n_scenes_all.iloc[0]),
            "enough_clear_cells": len(scenes),
            "used": int(ok.sum()),
            "days": len(set(day)),
            "per_year": {
                int(k): int(v) for k, v in pd.Series(year).value_counts().sort_index().items()
            },
        },
        "r2_loyo_pooled": point,
        "r2_loyo_mean_of_years": {
            k: float(np.mean([r2(y[year == t], p[year == t]) for t in np.unique(year)]))
            for k, p in pred.items()
        },
        "r2_interval_95": {k: interval(v) for k, v in boot.items()},
        "best_window_h": best,
        "second_best_window_h": second,
        "diff_best_second": {"point": point[f"{best}h"] - point[f"{second}h"], "interval_95": ci},
        "diff_best_second_95_resampling_days": interval(by_day[f"{best}h"] - by_day[f"{second}h"]),
        "diff_to_no_precipitation_95": {
            f"{w}h": interval(boot[f"{w}h"] - boot["none"]) for w in WINDOWS
        },
        "decision_window_h": best if (ci[0] > 0 or ci[1] < 0) else FALLBACK_H,
        "rule": f"best if the 95 % interval of best - second excludes 0, else {FALLBACK_H} h",
        "rain": {
            f"{w}h": {
                "scenes_tp_gt_0": int((wx[f"tp_{w}"] > 0).sum()),
                "scenes_tp_ge_0.1mm": int((wx[f"tp_{w}"] >= 0.1).sum()),
                "scenes_tp_ge_1mm": int((wx[f"tp_{w}"] >= 1).sum()),
                "spearman_amplitude": float(spearmanr(y, wx[f"tp_{w}"])[0]),
            }
            for w in WINDOWS
        },
    }


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    scenes, resid = scene_data(cfg)
    wx = weather_table(cfg, scenes)
    result = analyse(scenes, resid, wx)
    result["weather_vs_stage_max_abs_diff"] = stage_agreement(cfg, scenes, wx)
    _tree.write_result(out_dir, result)


if __name__ == "__main__":
    main()
