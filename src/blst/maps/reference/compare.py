"""Reference check, the numbers: a 10 m field on the reference grid and its statistics against it.

A field is brought to the reference grid as the exact area mean (NaN where any 10 m pixel under
a reference pixel is invalid); the reference itself is never resampled. The fine pattern is the
deviation of a pixel from the mean of its window of local_window_m (fixed blocks of the
reference grid), as the check without reference uses the 100 m cell.
"""

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from scipy.stats import spearmanr

from blst import grid, landsat
from blst.evaluate.groups import load_shares
from blst.maps import checks
from blst.urban_structure import GROUPS

if TYPE_CHECKING:
    from blst.maps.reference.scene import Case, Scene
    from blst.settings import Settings

FEATURES = list(checks.EXPECTED_SIGN)  # ndvi, imperviousness, shadow_building


def area_mean(
    values: np.ndarray,
    src_transform: Affine,
    src_crs: str,
    dst_transform: Affine,
    dst_shape: tuple[int, int],
    dst_crs: str,
) -> np.ndarray:
    """Exact area mean on another grid (blst.landsat), NaN where any source pixel under a cell is
    invalid or the cell reaches beyond the source."""
    padded = np.pad(values.astype(np.float64), 1, constant_values=np.nan)  # marks the edge
    args = (src_transform * Affine.translation(-1, -1), dst_transform, dst_shape, src_crs, dst_crs)
    mean = landsat.area_mean_on_grid(padded, *args)
    invalid = landsat.area_mean_on_grid((~np.isfinite(padded)).astype(np.float64), *args)
    return np.where(invalid > 0, np.nan, mean)


def window_pixels(cfg: "Settings") -> int:
    """Reference pixels along a side of the fine-pattern window (3 for 90 m on 30 m)."""
    k = cfg.reference_check.local_window_m / cfg.reference_check.grid_m
    if not math.isclose(k, round(k)) or round(k) < 2:
        raise ValueError("reference_check.local_window_m must be a multiple of grid_m")
    return round(k)


def errors(e: np.ndarray, suffix: str = "30m") -> dict:
    """Pixels, bias and mean absolute error of the finite errors (field - reference, K)."""
    e = e[np.isfinite(e)]
    return {f"pixels_{suffix}": e.size, f"bias_{suffix}_k": e.mean()} | {
        f"mae_{suffix}_k": np.abs(e).mean()
    }


def pattern(dev: np.ndarray, dev_ref: np.ndarray) -> dict:
    """Fine pattern: correlation and error of the deviations, ratio of their spread."""
    ok = np.isfinite(dev) & np.isfinite(dev_ref)
    d, r = dev[ok], dev_ref[ok]
    return {
        "pattern_pixels": int(ok.sum()),
        "pattern_corr": float(np.corrcoef(d, r)[0, 1]),
        "pattern_mae_k": float(np.abs(d - r).mean()),
        "pattern_std_ratio": float(d.std() / r.std()),
    }


def cell_means(scene: "Scene", window: tuple[int, int, int, int], values: np.ndarray):
    """Mean of the finite reference-grid values per 100 m cell of the window (by pixel centre)."""
    row, col, rows, cols = window
    r, c = scene.cells[0] - row, scene.cells[1] - col
    ok = np.isfinite(values) & (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
    index = r[ok] * cols + c[ok]
    total = np.bincount(index, values[ok], rows * cols)
    count = np.bincount(index, minlength=rows * cols)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total / count).reshape(rows, cols)


def by_group(cfg: "Settings", scene: "Scene", e: np.ndarray, pattern_error: np.ndarray):
    """Bias, MAE and fine-pattern MAE per urban structure group, each pixel weighted by the
    group's share of the 100 m cell holding its centre (as blst.evaluate.groups)."""
    table, shares = load_shares(cfg, [scene.when.year])[scene.when.year]
    r, c = scene.cells
    inside = (r >= 0) & (c >= 0) & (r < table.shape[0]) & (c < table.shape[1])
    index = np.where(
        inside, table[r.clip(0, table.shape[0] - 1), c.clip(0, table.shape[1] - 1)], -1
    )
    rows = []
    for g, group in enumerate(GROUPS):
        w = np.where(index >= 0, shares[index, g], 0.0)
        ok, okp = np.isfinite(e) & (w > 0), np.isfinite(pattern_error) & (w > 0)
        if not ok.any():
            continue
        row = {"group": group, "weight_pixels": w[ok].sum()}
        row["bias_k"] = np.average(e[ok], weights=w[ok])
        row["mae_k"] = np.average(np.abs(e[ok]), weights=w[ok])
        pe = np.average(pattern_error[okp], weights=w[okp]) if okp.any() else np.nan
        rows.append(row | {"pattern_mae_k": pe})
    return rows


def relation(dev: np.ndarray, features: np.ndarray, k: int) -> dict:
    """Within-window relation to the FEATURES: the share of windows with the expected sign
    (blst.maps.checks.slopes) and the pooled slope (K per unit) as its strength."""
    out = {}
    for name, (counted, expected) in checks.slopes(dev, features, k).items():
        f = checks.deviation(features[FEATURES.index(name)], k)
        ok = np.isfinite(f) & np.isfinite(dev)
        out[f"{name}_windows"] = counted
        out[f"{name}_expected_share"] = expected / counted if counted else np.nan
        out[f"{name}_slope"] = (f[ok] * dev[ok]).sum() / (f[ok] ** 2).sum() if ok.any() else np.nan
    return out


def compare(
    cfg: "Settings",
    scene: "Scene",
    case: "Case",
    window: tuple[int, int, int, int],
    fields: dict[str, np.ndarray],
    spreads: dict[str, np.ndarray],
    features: np.ndarray,
) -> dict[str, list[dict]]:
    """Rows of the tables methods, groups and verdict for one comparison of a scene.

    fields: 10 m LST of each method on the window; spreads: the seed spread of each map model;
    features: the FEATURES at 10 m. Every number is taken on the pixels valid for every method.
    """
    k = window_pixels(cfg)
    (ox, oy), cell = cfg.grid.origin, cfg.grid.cell_m
    fine = Affine(
        cfg.grid.fine_m, 0, ox + window[1] * cell, 0, -cfg.grid.fine_m, oy - window[0] * cell
    )

    def to_ref(a: np.ndarray) -> np.ndarray:
        return area_mean(a, fine, cfg.grid.crs, scene.transform, scene.values.shape, scene.crs)

    at30 = {m: to_ref(f) for m, f in fields.items()}
    common = np.isfinite(scene.values) & np.all([np.isfinite(v) for v in at30.values()], axis=0)
    if not common.any():
        raise ValueError(f"{scene.overpass} {case.name}: no pixel valid for every method")
    ref = np.where(common, scene.values, np.nan)
    dev_ref = checks.deviation(ref, k)
    key = {"sensor": scene.sensor, "scene": scene.overpass, "comparison": case.name}
    key["overpass"] = case.overpass
    out: dict[str, list[dict]] = {"methods": [], "groups": [], "verdict": []}
    common100 = np.all([np.isfinite(grid.block_mean(f, 10)) for f in fields.values()], axis=0)
    r0, c0 = grid.offset(cfg, 100)
    devs = {}
    for m, v in at30.items():
        v = np.where(common, v, np.nan)
        devs[m] = checks.deviation(v, k)
        row = key | {"method": m} | errors(v - ref) | pattern(devs[m], dev_ref)
        if case.coarse is not None:  # B: also against the measurement on the 100 m cells
            measured = case.coarse[window[0] - r0 :, window[1] - c0 :][: window[2], : window[3]]
            e100 = grid.block_mean(fields[m], 10) - measured
            row |= errors(np.where(common100, e100, np.nan), "100m")
        out["methods"].append(row)
        pattern_error = np.abs(devs[m] - dev_ref)
        out["groups"] += [
            key | {"method": m} | g for g in by_group(cfg, scene, v - ref, pattern_error)
        ]
    features30 = np.stack([to_ref(f) for f in features])
    out["verdict"].append(key | {"source": "reference"} | relation(dev_ref, features30, k))
    for variant, spread in spreads.items():
        m = f"map-{variant}"
        cell_spread = grid.block_mean(spread, 10)
        cell_error = cell_means(scene, window, np.abs(at30[m] - ref))
        ok = np.isfinite(cell_spread) & np.isfinite(cell_error)
        rho = spearmanr(cell_spread[ok], cell_error[ok]).statistic if ok.sum() > 2 else np.nan
        row = key | {"source": m, "spread_cells": int(ok.sum()), "spread_rho_abs_error": rho}
        out["verdict"].append(row | relation(devs[m], features30, k))
    return out


def landsat_agreement(cfg: "Settings", scene: "Scene", day: pd.Series, cells: np.ndarray) -> dict:
    """The two measurements on the same day at 100 m: reference minus Landsat."""
    with rasterio.open(cfg.paths.landsat(day.overpass)) as src:
        image = src.read(1)
    ok = np.isfinite(cells) & np.isfinite(image)
    e = (cells - image)[ok].astype(np.float64)
    row = {"sensor": scene.sensor, "scene": scene.overpass, "overpass": day.overpass}
    row["cells"] = int(ok.sum())
    if ok.sum() > 2:
        corr = float(np.corrcoef(cells[ok], image[ok])[0, 1])
        row |= {"bias_k": e.mean(), "mae_k": np.abs(e).mean(), "corr": corr}
    return row
