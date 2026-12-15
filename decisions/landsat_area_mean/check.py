"""landsat_area_mean: how much does the 100 m target depend on the aggregation?

Question
    How much does the 100 m Landsat target depend on how the 30 m pixels are
    brought to 100 m? The area mean is chosen by reasoning (the target and the
    10 x 10 mean of the prediction must be the same quantity); this check only
    reports the size of the choice.

Data
    Raw Landsat Collection 2 Level-2 ST_B10 and QA_PIXEL (30 m) of the scenes of
    the paired overpasses 2017 to 2023 (overpasses.parquet), read through the
    pipeline (blst.landsat, Planetary Computer, cached under raw/). The unit is
    the scene. The 100 m cells are the valid cells of the pipeline's target of each
    scene (blst.landsat.scene_target: mask bits, 150 to 400 K, 300 m buffer).

Method
    Per 100 m cell, three temperatures from the 30 m pixels (Kelvin = DN x
    0.00341802 + 149):
      area mean     the pipeline's target, the mean of the overlapping 30 m pixels
                    weighted by overlap area (GDAL's average resampling)
      nearest       the pixel that contains the cell centre
      radiance mean (mean of T^4)^(1/4), same weights as the area mean
    Per scene the median and the 95th percentile of the absolute difference to the
    area mean; then the median over scenes of both numbers.
    Control (not part of the question): the pipeline's area mean against an exact
    computation of the overlap areas of the same 30 m pixels.

Criterion
    None; the check reports sizes (K).

Run
    uv run python decisions/landsat_area_mean/check.py [--config FILE ...] [--out DIR]
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import _landsat_raw as L  # noqa: E402
import _tree  # noqa: E402

from blst import grid, landsat  # noqa: E402

ALTERNATIVES = ("nearest", "radiance_mean", "exact_overlap_area_mean")


def overlap(n_cells: int, cell_m: int, n_px: int, start_px: float, px_m: int) -> np.ndarray:
    """Overlap in metres of each cell with each pixel along one axis (cells start at 0)."""
    cell = cell_m * np.arange(n_cells)[:, None]
    px = start_px + px_m * np.arange(n_px)[None]
    return np.clip(np.minimum(cell + cell_m, px + px_m) - np.maximum(cell, px), 0, None)


def exact_area_mean(cfg, values: np.ndarray) -> np.ndarray:
    """Mean of the 30 m pixels per cell, weighted by their exactly computed overlap area."""
    src, shape = landsat.grid30(cfg)
    west, _, _, north = cfg.area.bounds
    rows, cols = grid.shape(cfg, cfg.grid.cell_m)
    wy = overlap(rows, cfg.grid.cell_m, shape[0], north - src.f, landsat.RES_M)
    wx = overlap(cols, cfg.grid.cell_m, shape[1], src.c - west, landsat.RES_M)
    return (wy @ values @ wx.T) / (wy @ np.ones(shape) @ wx.T)


def one_scene(cfg, item, berlin: np.ndarray) -> dict:
    """Absolute differences to the area mean on the valid cells of one scene inside Berlin."""
    kelvin, _ = landsat.read_scene(cfg, item)
    area = landsat.scene_target(cfg, item).astype(np.float64)
    ok = np.isfinite(area) & berlin
    out = {"n_cells": int(ok.sum())}
    if not ok.any():
        return out
    other = {
        "nearest": L.nearest(cfg, kelvin, cfg.grid.cell_m),
        "radiance_mean": L.to_cells(cfg, kelvin**4) ** 0.25,
        "exact_overlap_area_mean": exact_area_mean(cfg, kelvin),
    }
    for name, values in other.items():
        d = np.abs(values - area)[ok]
        out[name] = [float(np.median(d)), float(np.percentile(d, 95)), float(d.max())]
    out["signed_median_radiance_minus_area"] = float(np.median((other["radiance_mean"] - area)[ok]))
    out["signed_median_nearest_minus_area"] = float(np.median((other["nearest"] - area)[ok]))
    return out


def over_scenes(per_scene: dict, name: str) -> dict:
    """Median over scenes of the scene median and 95th percentile, their ranges and maximum."""
    a = np.array([s[name] for s in per_scene.values()])  # scenes x (median, p95, max)
    return {
        "median_over_scenes_of_scene_median_abs_diff_K": float(np.median(a[:, 0])),
        "median_over_scenes_of_scene_p95_abs_diff_K": float(np.median(a[:, 1])),
        "scene_median_abs_diff_range_over_scenes_K": [float(a[:, 0].min()), float(a[:, 0].max())],
        "scene_p95_abs_diff_range_over_scenes_K": [float(a[:, 1].min()), float(a[:, 1].max())],
        "largest_single_cell_diff_K": float(a[:, 2].max()),
    }


def main():
    cfg, out = _tree.setup(__file__, __doc__)
    scenes = L.paired_scenes(cfg)
    berlin = L.berlin_cells(cfg)
    res = {item["id"]: one_scene(cfg, item, berlin) for _, item in scenes}
    empty = [s for s, r in res.items() if r["n_cells"] == 0]
    used = {s: r for s, r in res.items() if r["n_cells"] > 0}
    if not used:
        raise ValueError("no scene has a valid cell")
    print(f"{len(used)} of {len(res)} scenes with valid cells")
    result = {
        "n_scenes": len(used),
        "scenes_without_training_valid_cells": empty,
        "years": sorted({int(s[17:21]) for s in used}),
        "n_cells_total": sum(r["n_cells"] for r in used.values()),
        "n_cells_per_scene_median": float(np.median([r["n_cells"] for r in used.values()])),
        **{name: over_scenes(used, name) for name in ALTERNATIVES},
        "median_signed_radiance_minus_area_K": float(
            np.median([r["signed_median_radiance_minus_area"] for r in used.values()])
        ),
        "median_signed_nearest_minus_area_K": float(
            np.median([r["signed_median_nearest_minus_area"] for r in used.values()])
        ),
        "per_scene": res,
    }
    _tree.write_result(out, result)
    for name in ALTERNATIVES:
        print(name, result[name])


if __name__ == "__main__":
    main()
