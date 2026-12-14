"""series_min_coverage: how much of the city, and how many days, does the map series need?

Question
    Each value of the map series is the deviation of a cell from the mean of all valid cells
    of that day. (a) Which share of the city must be valid for that mean to stand for the
    city? (b) How many days does a cell need in a year for its yearly mean deviation to be
    stable?

Data
    The 10 m maps of the map model L4 (maps/l4/<overpass>.tif) of the overpasses 2025 and
    2026 (the comparison's check and test years; a map exists for every overpass with a valid
    cell), averaged to the 100 m grid (blst.maps.series.read_map, blst.grid.block_mean); a
    100 m cell is valid when all its 100 pixels are. City: the 100 m cells wholly inside
    Berlin, as the series stage takes them. Validity patterns: one per overpass 2017 to 2026,
    from the map where one exists, otherwise its validity mask (valid/<overpass>.tif).
    Unit: the overpass day.

Method and criterion (fixed before the run, decisions/README.md)
    (a) Reference days: map days with at least 75 % of the city valid. Each gets the pattern
    of every other day, intersected with its own valid cells; share = cells left / city
    cells. Bias = mean of the cells left - mean of the reference day's valid cells; relative
    bias = |bias| / spatial SD of the reference day. Unit: the combination, binned by share
    in 5-point bins. Minimum share: the lower edge of the lowest bin from which on, in it and
    every higher bin with at least 20 combinations, the 95th percentile of the relative bias
    is below 0.10.
    (b) Per year, the map days whose share passes (a) (25 % if none). Deviation = cell - mean
    of the day's valid city cells. For n = 2, 3, 4, 5, 6, 8: 500 random draws of n days; a
    cell valid on all n days gets its mean deviation. Noise(n) = sqrt(mean over cells of the
    variance over the draws in which the cell counts, cells in at least 2 draws; n stays below
    the number of days, since n = all days has no spread by construction). Signal =
    spatial SD of each cell's mean deviation over the days on which it is valid (cells valid on
    at least half of the days). Minimum: per year the smallest n with Noise(n) <= Signal / 2;
    the larger of the two years. Part (b) is also run at 25 % as a sensitivity.

    Joint day level (supplement): least squares fit of T = a(cell) + d(day) + e on all valid
    cell-days of both years' map days, on the city cells valid on at least 3 of them, with a
    averaging to zero over those cells; deviation = T - d(day). (a) and (b) are repeated with
    it: in (a) the reference day is masked, all other days stay, the model is refitted and
    bias = d(reference day) - mean of the unmasked reference day; same bins and criterion.
    Reported alongside, deciding nothing: the bias of the unmasked fit per reference day, the
    shift d(masked) - d(unmasked), and (a) with one fit per year.
"""

import math
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402

from blst import grid, landsat  # noqa: E402
from blst.maps.series import fit_cells, fit_levels, read_map  # noqa: E402

MODEL, YEARS = "l4", (2025, 2026)
REF_SHARE, BIN, MIN_COMBOS, P95_LIMIT = 0.75, 0.05, 20, 0.10
FALLBACK_SHARE, NS, DRAWS, SEED = 0.25, (2, 3, 4, 5, 6, 8), 500, 0
FIT_MIN_DAYS = 3


def city(cfg) -> np.ndarray:
    """100 m cells wholly inside Berlin (as blst.maps.series)."""
    f = cfg.grid.cell_m // cfg.grid.fine_m
    return grid.block_count(landsat.berlin_mask(cfg, cfg.grid.fine_m), f) == f * f


def load_maps(cfg, town: np.ndarray) -> dict[str, np.ndarray]:
    """Per map day of YEARS: the city cells at 100 m (K), NaN where not valid."""
    table = _tree.overpasses(cfg, YEARS)
    f = cfg.grid.cell_m // cfg.grid.fine_m
    return {
        op: grid.block_mean(read_map(cfg, MODEL, op), f)[town]
        for op in table.overpass
        if cfg.paths.map(MODEL, op).exists()
    }


def load_patterns(cfg, temps: dict, town: np.ndarray) -> tuple[dict, list]:
    """One validity pattern per overpass 2017 to 2026: the map where it exists, else the mask."""
    patterns, shares = {}, []
    for op in _tree.overpasses(cfg, range(2017, 2027)).overpass:
        if not cfg.paths.valid(op).exists():
            continue
        with rasterio.open(cfg.paths.valid(op)) as src:
            mask = (src.read(1) == 1)[town]
        if op in temps:
            shares.append((np.isfinite(temps[op]).mean(), mask.mean()))
        patterns[op] = np.isfinite(temps[op]) if op in temps else mask
    return dict(sorted(patterns.items())), shares


def estimators(x, days):
    """Day level of row r of x by each estimator; cell sets fixed from the unmasked x."""
    year = np.array([d[:4] for d in days])
    cells = {"all": fit_cells(x, FIT_MIN_DAYS)} | {
        y: fit_cells(x[year == y], FIT_MIN_DAYS) for y in set(year)
    }

    def per_year(xm, r):
        rows = year == year[r]
        return fit_levels(xm[rows], cells[year[r]])[rows[:r].sum()]

    return {
        "simple": lambda xm, r: np.nanmean(xm[r]),
        "joint": lambda xm, r: fit_levels(xm, cells["all"])[r],
        "joint_per_year": per_year,
    }


def binned(share, bias, sd):
    """Statistics per 5-point bin of share, and the minimum share by criterion (a)."""
    rel = np.abs(bias) / sd
    bins = []
    for lo in np.arange(0, 1, BIN):
        sel = (share >= lo) & (share < lo + BIN)
        b = {"lower_edge": round(lo, 2), "n": int(sel.sum())}
        if sel.any():
            b |= {
                "median_bias_K": float(np.median(bias[sel])),
                "median_abs_bias_K": float(np.median(np.abs(bias[sel]))),
                "p95_abs_bias_K": float(np.percentile(np.abs(bias[sel]), 95)),
                "median_rel": float(np.median(rel[sel])),
                "p95_rel": float(np.percentile(rel[sel], 95)),
            }
        bins.append(b)
    full = [b for b in bins if b["n"] >= MIN_COMBOS]
    ok_from = [b for i, b in enumerate(full) if all(x["p95_rel"] < P95_LIMIT for x in full[i:])]
    return {"bins": bins, "min_share": ok_from[0]["lower_edge"] if ok_from else None}


def part_a(x, days, patterns, n_city):
    est = estimators(x, days)
    refs = [r for r, t in enumerate(x) if np.isfinite(t).sum() / n_city >= REF_SHARE]
    unmasked = {e: {r: f(x, r) for r in refs} for e, f in est.items()}
    share, sd, level = [], [], {e: [] for e in est}
    ref_mean, ref_of = {}, []
    for r in refs:
        ok = np.isfinite(x[r])
        ref_mean[r] = x[r][ok].mean()
        for d, p in patterns.items():
            left = ok & p
            if d == days[r] or not left.any():
                continue
            xm = x.copy()
            xm[r, ~left] = np.nan
            share.append(left.sum() / n_city)
            sd.append(x[r][ok].std())
            ref_of.append(r)
            for e, f in est.items():
                level[e].append(f(xm, r))
    share, sd, ref_of = map(np.array, (share, sd, ref_of))
    mean = np.array([ref_mean[r] for r in ref_of])
    out = {"reference_days": [days[r] for r in refs], "n_combinations": len(share)}
    for e in est:
        lv, base = np.array(level[e]), np.array([unmasked[e][r] for r in ref_of])
        out[e] = binned(share, lv - mean, sd) | {
            "floor_K": {days[r]: float(unmasked[e][r] - ref_mean[r]) for r in refs},
            "shift_vs_unmasked": binned(share, lv - base, sd),
        }
    return out


def part_b(dev, days, rng):
    """Noise of the n-day mean deviation per cell, pooled over cells, and the signal."""
    valid = np.isfinite(dev)
    n_valid = valid.sum(0)
    keep = n_valid >= math.ceil(len(days) / 2)
    mean_dev = np.nansum(dev, 0) / np.maximum(n_valid, 1)
    out = {"days": days, "signal_K": float(mean_dev[keep].std()), "signal_cells": int(keep.sum())}
    out["curve"] = {}
    for n in [n for n in NS if n < len(days)]:  # n = all days has no spread by construction
        s, s2, k = (np.zeros(dev.shape[1:]) for _ in range(3))
        for _ in range(DRAWS):
            pick = rng.choice(len(days), n, replace=False)
            m = dev[pick].mean(0)  # NaN unless the cell is valid on all n days
            ok = np.isfinite(m)
            s[ok], s2[ok], k[ok] = s[ok] + m[ok], s2[ok] + m[ok] ** 2, k[ok] + 1
        cells = k >= 2
        var = np.maximum(s2[cells] / k[cells] - (s[cells] / k[cells]) ** 2, 0)
        out["curve"][n] = {"noise_K": float(np.sqrt(var.mean())), "cells": int(cells.sum())}
    passing = [n for n, c in out["curve"].items() if c["noise_K"] <= out["signal_K"] / 2]
    out["min_days"] = passing[0] if passing else None
    return out


def series_days(x, days, shares, level, use):
    """Part (b) per year on the deviations from `level`, at `use` and at 25 % as sensitivity."""
    out = {}
    for share in sorted({use, FALLBACK_SHARE}, reverse=True):
        rng = np.random.default_rng(SEED)
        for year in map(str, YEARS):
            rows = sorted((d, i) for i, d in enumerate(days) if d[:4] == year)
            ok = [i for d, i in rows if shares[i] >= share]
            dev = x[ok] - level[ok, None]
            run = part_b(dev, [days[i] for i in ok], rng)
            out[f"{year}_share{share:.2f}"] = run | {"map_days": len(rows)}
    return out


def min_days(runs, use):
    """Criterion (b): the larger of the two years' minima, None if either has none."""
    mins = [runs[f"{y}_share{use:.2f}"]["min_days"] for y in YEARS]
    return None if None in mins else max(mins)


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    town = city(cfg)
    temps = load_maps(cfg, town)
    if not temps:
        raise FileNotFoundError(f"no map of {MODEL} in {list(YEARS)}")
    patterns, map_vs_mask = load_patterns(cfg, temps, town)
    days, n_city = list(temps), int(town.sum())
    x = np.stack([temps[d] for d in days]).astype(np.float64)  # (map days, city cells)
    a = part_a(x, days, patterns, n_city)
    levels = {"simple": np.nanmean(x, 1), "joint": fit_levels(x, fit_cells(x, FIT_MIN_DAYS))}
    shares = np.isfinite(x).sum(1) / n_city
    use = {e: FALLBACK_SHARE if a[e]["min_share"] is None else a[e]["min_share"] for e in levels}
    b = {e: series_days(x, days, shares, lv, use[e]) for e, lv in levels.items()}
    n_valid = np.isfinite(x).sum(0)
    out = {
        "unit_a": "combination (reference day x validity pattern of another day)",
        "unit_b": "draw of n days; noise pooled over cells; signal over cells",
        "city_cells": n_city,
        "city_cells_by_valid_days": {
            "0": int((n_valid == 0).sum()),
            "1-2": int(((n_valid > 0) & (n_valid < FIT_MIN_DAYS)).sum()),
            "3+ (in the fit)": int((n_valid >= FIT_MIN_DAYS).sum()),
        },
        "patterns_per_year": {
            y: sum(d[:4] == y for d in patterns) for y in sorted({d[:4] for d in patterns})
        },
        "map_vs_mask_share": {
            "days": len(map_vs_mask),
            "mean_abs_diff": float(np.abs(np.diff(np.array(map_vs_mask), axis=1)).mean()),
        },
        "map_day_shares": {d: round(float(s), 4) for d, s in zip(days, shares, strict=True)},
        "day_levels_K": {
            e: dict(zip(days, map(float, lv), strict=True)) for e, lv in levels.items()
        },
        "a": a,
        "share_used_for_b": use,
        "b": b,
        "min_days": {e: min_days(b[e], use[e]) for e in levels},
    }
    _tree.write_result(out_dir, out)


if __name__ == "__main__":
    main()
