"""Paired bootstrap over overpass days, drawn within each check year."""

import numpy as np


def draws(years: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Day indices of n draws (n x days): each year's days drawn with replacement within it."""
    rng = np.random.default_rng(seed)
    blocks = []
    for year in np.unique(years):
        days = np.flatnonzero(years == year)
        blocks.append(days[rng.integers(0, len(days), size=(n, len(days)))])
    return np.concatenate(blocks, axis=1)


def summary(d: np.ndarray, years: np.ndarray, n: int, levels: list[float], seed: int) -> dict:
    """Mean over days of the paired difference d and its percentile interval at each level.

    Both methods of a pair enter through d, so they share every draw.
    """
    d, years = np.asarray(d, dtype=float), np.asarray(years)
    if len(d) == 0:
        raise ValueError("no counting day for a paired difference")
    stats = d[draws(years, n, seed)].mean(axis=1)
    out = {"n_days": len(d), "diff": float(d.mean())}
    for level in levels:
        lo, hi = np.quantile(stats, [(1 - level) / 2, (1 + level) / 2])
        out[f"lo_{level:g}"], out[f"hi_{level:g}"] = float(lo), float(hi)
    return out
