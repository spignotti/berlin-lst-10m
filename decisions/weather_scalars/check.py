"""weather_scalars: do vapour pressure deficit and 72 h mean radiation add to the weather group?

Question
    The weather group holds one value per driver and overpass (air temperature, radiation,
    wind, precipitation). Do two further values explain how strongly the thermal pattern of
    Berlin shows on a Landsat scene: the vapour pressure deficit (VPD) at the overpass, and
    the mean radiation of the 72 h before it?

Data
    As in `precipitation_window` (its functions are imported: same scenes, residuals, pattern,
    amplitude and folds). Weather: the pipeline's values from raw ERA5-Land (blst.weather.at,
    Berlin mean of the bilinear field) with precipitation over 48 h and radiation averaged
    over 72 h. VPD = es(t2m) - es(d2m) in kPa (Tetens) on the native grid, then the Berlin
    mean; the dew point is fetched for this check (the pipeline does not use it).

Method
    Models (OLS, predictors standardised on the training fold, leave-one-year-out):
    base = t2m, radiation, wind, log(1 + precipitation of 48 h in mm);
    base + VPD; base + radiation 72 h; base + both.
    R^2 pooled over all out-of-fold predictions. Resampling unit: the overpass day (both
    frames together), 5 000 resamples, seed 0, of fixed out-of-fold predictions. Also
    reported: a scene bootstrap of the base R^2, and Pearson correlations of the two
    candidate values with the four base predictors over days.

Criterion (fixed before the run, decisions/README.md)
    A candidate value joins the weather group if the 95 % bootstrap interval of the gain in
    R^2 over the base model excludes zero and the gain is at least 0.02.

Counter-check of every value that joins (stated after the first result, deciding nothing)
    the gain within each held-out year and with each year left out; the share of the gain
    (reduction of the squared error) that comes from the five days that reduce it most, and
    the gain without those days, with fixed predictions (with its day interval) and refitted.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402
from precipitation_window.check import (  # noqa: E402
    N_BOOT,
    SEED,
    bootstrap,
    day_resamples,
    interval,
    loyo,
    r2,
    scene_data,
)

from blst import weather  # noqa: E402

PRECIP_HOURS, RADIATION_HOURS = 48, 72
MIN_GAIN = 0.02
TOP_DAYS = 5
COUNTER_SEED, COUNTER_DRAWS = 1, 3000  # day bootstrap without the top days
BASE = ["t2m", "ssrd", "wind", "log_tp48"]
MODELS = {"base": BASE, "vpd": [*BASE, "vpd"], "ssrd72": [*BASE, "ssrd72"]}
MODELS["both"] = [*BASE, "vpd", "ssrd72"]


def weather_table(cfg, scenes: pd.DataFrame) -> pd.DataFrame:
    """Per scene: the base values, VPD and the 72 h mean radiation."""
    w = cfg.weather.model_copy(
        update={"precip_hours": PRECIP_HOURS, "radiation_mean_hours": RADIATION_HOURS}
    )
    fixed = cfg.model_copy(update={"weather": w})
    months: dict = {}
    by_hour: dict = {}  # the frames of an overpass share the hour
    for when in scenes.when:
        hour = weather.overpass_hour(when)
        if hour not in by_hour:
            v = weather.at(fixed, when, months)
            by_hour[hour] = {
                "t2m": v["t2m"],
                "ssrd": v["ssrd"],
                "wind": v["wind"],
                "tp48": v["precip_48h"],
                "log_tp48": np.log1p(v["precip_48h"]),
                "ssrd72": v["ssrd_72h_mean"],
                "vpd": _tree.vapour_pressure_deficit(cfg, when),
            }
    return pd.DataFrame([by_hour[weather.overpass_hour(w)] for w in scenes.when])


def gains(y, pred, day, rng) -> tuple[dict, dict, dict]:
    """R^2 of every model, its day interval, and the gain of each candidate over the base."""
    boot = bootstrap(y, pred, day_resamples(day, rng))
    point = {m: r2(y, p) for m, p in pred.items()}
    out = {}
    for m in MODELS:
        if m == "base":
            continue
        lo, hi = interval(boot[m] - boot["base"])
        gain = point[m] - point["base"]
        out[m] = {"gain": gain, "interval_95": [lo, hi], "joins": lo > 0 and gain >= MIN_GAIN}
    return point, {m: interval(b) for m, b in boot.items()}, out


def counter_check(name, y, pred, day, year, refit) -> dict:
    """How the gain of one value depends on single years and on a few days."""

    def gain(mask: np.ndarray) -> float:
        return r2(y[mask], pred[name][mask]) - r2(y[mask], pred["base"][mask])

    def sse(mask: np.ndarray, model: str) -> float:
        return float(((y[mask] - pred[model][mask]) ** 2).sum())

    days = np.unique(day)
    reduction = {d: sse(day == d, "base") - sse(day == d, name) for d in days}
    top = sorted(days, key=lambda d: -reduction[d])[:TOP_DAYS]
    rest = ~np.isin(day, top)
    rng = np.random.default_rng(COUNTER_SEED)
    resamples = day_resamples(day[rest], rng, COUNTER_DRAWS)
    boot = bootstrap(y[rest], {k: p[rest] for k, p in pred.items()}, resamples)
    y2, p2 = refit(rest)
    ok = np.isfinite(y2)
    return {
        "gain_within_held_out_year": {int(t): gain(year == t) for t in np.unique(year)},
        "gain_without_year": {int(t): gain(year != t) for t in np.unique(year)},
        "top_days": {str(d): reduction[d] for d in top},
        "top_days_share_of_sse_reduction": sum(reduction[d] for d in top) / sum(reduction.values()),
        "days_with_negative_contribution": int(sum(v < 0 for v in reduction.values())),
        "days": len(days),
        "without_top_days": {
            "gain_fixed_predictions": gain(rest),
            "gain_interval_95_resampling_days": interval(boot[name] - boot["base"]),
            "gain_refit": r2(y2[ok], p2[name][ok]) - r2(y2[ok], p2["base"][ok]),
        },
    }


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    scenes, resid = scene_data(cfg)
    wx = weather_table(cfg, scenes)
    year = scenes.year.to_numpy()
    designs = {m: wx[cols].to_numpy() for m, cols in MODELS.items()}
    y, pred = loyo(year, resid, designs)
    ok = np.isfinite(y)
    y, pred, year = y[ok], {m: p[ok] for m, p in pred.items()}, year[ok]
    day, wx_ok = scenes.overpass.to_numpy()[ok], wx[ok].reset_index(drop=True)
    print(f"scenes with an amplitude: {ok.sum()} on {len(set(day))} days")

    rng = np.random.default_rng(SEED)
    point, intervals, gain = gains(y, pred, day, rng)
    scene_boot = bootstrap(
        y, {"base": pred["base"]}, list(rng.integers(0, len(y), (N_BOOT, len(y))))
    )

    def refit(mask: np.ndarray):
        sub = {m: x[ok][mask] for m, x in designs.items()}
        return loyo(year[mask], resid[ok][mask], sub)

    per_day = wx_ok.assign(day=day).groupby("day")[[*BASE, "vpd", "ssrd72"]].mean()
    corr = {
        c: {b: float(np.corrcoef(per_day[c], per_day[b])[0, 1]) for b in BASE}
        for c in ("vpd", "ssrd72")
    }
    corr["vpd_vs_ssrd72"] = float(np.corrcoef(per_day.vpd, per_day.ssrd72)[0, 1])
    result = {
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
        "r2_interval_95_resampling_days": intervals,
        "gain_over_base": gain,
        "decision": {m: "joins" if gain[m]["joins"] else "stays out" for m in ("vpd", "ssrd72")},
        "rule": f"joins if the 95 % day interval of the gain excludes 0 and gain >= {MIN_GAIN}",
        "correlation_over_days": corr,
        "base_r2_scene_bootstrap_95": interval(scene_boot["base"]),
        "amplitude": {"mean": float(y.mean()), "sd": float(y.std())},
        "counter_check": {
            m: counter_check(m, y, pred, day, year, refit)
            for m in ("vpd", "ssrd72")
            if gain[m]["joins"]
        },
    }
    _tree.write_result(out_dir, result)


if __name__ == "__main__":
    main()
