"""static_vintages: how large is the error of using a static layer for a year it was not made for?

Question
    How much does the city change between two vintages of a static layer?

Rule under test (chosen by reasoning, not decided here)
    The latest vintage that does not lie after the acquisition; where none exists, the
    earliest (blst.static.vintage.pick, vintages from static.vintages of the settings).

Data
    The layers of the static stage (static/<layer>_<vintage>.tif, 10 m) on the 100 m cells
    with at least 95 % of their 10 m pixels inside Berlin: imperviousness of its first and
    last vintage (2016, 2021), building cover and height of the first and last building
    vintage (2017, 2024). No Landsat value is read.

Report (fixed before the run)
    The share of 100 m cells whose value changes by more than 10 percentage points
    (imperviousness, building cover) or more than 3 m (building height), and the mean
    absolute change. Building height of a cell is the mean height of its building area, 0
    without a building. Cells with a gap in the building layer in either vintage are left out.

Unit: the 100 m cell.
"""

import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402

from blst import grid, landsat  # noqa: E402
from blst.static.vintage import pick  # noqa: E402

MIN_INSIDE = 0.95  # share of a cell's 10 m pixels inside Berlin
PP_LIMIT, HEIGHT_LIMIT_M = 10.0, 3.0  # percentage points (0..100), metres


def read(cfg, layer: str, vintage: int) -> np.ndarray:
    with rasterio.open(cfg.paths.static(layer, vintage)) as src:
        return src.read(1).astype(np.float64)


def cells(a: np.ndarray) -> np.ndarray:
    """10 x 10 pixels of each 100 m cell: shape (rows, cols, 100)."""
    r, c = a.shape[0] // 10, a.shape[1] // 10
    return a.reshape(r, 10, c, 10).transpose(0, 2, 1, 3).reshape(r, c, 100)


def building_cells(cfg, vintage: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per 100 m cell: cover (0..1), mean height of the building area (m), share of valid pixels."""
    cover, height = (
        cells(read(cfg, "building_cover", vintage)),
        cells(read(cfg, "building_height", vintage)),
    )
    valid = np.isfinite(cover) & np.isfinite(height)
    cov0, h0 = np.where(valid, cover, 0.0), np.where(valid, height, 0.0)
    area = cov0.sum(-1)
    mean_h = np.divide((cov0 * h0).sum(-1), area, out=np.zeros_like(area), where=area > 0)
    return area / np.maximum(valid.sum(-1), 1), mean_h, valid.mean(-1)


def change(a: np.ndarray, b: np.ndarray, limit: float) -> dict:
    d = b - a
    return {
        "n_cells": int(d.size),
        "share_changed_over_limit": float((np.abs(d) > limit).mean()),
        "mean_abs_change": float(np.abs(d).mean()),
        "mean_change": float(d.mean()),
    }


def imperviousness(cfg, inside: np.ndarray, aoi: np.ndarray, first: int, last: int) -> tuple:
    """Imperviousness change in percentage points, per 100 m cell and per 10 m pixel."""
    px = {v: 100 * read(cfg, "imperviousness", v) for v in (first, last)}
    cell = {v: np.nanmean(cells(px[v]), -1) for v in (first, last)}
    ok = inside & np.isfinite(cell[first]) & np.isfinite(cell[last])
    out = change(cell[first][ok], cell[last][ok], PP_LIMIT) | {"unit": "percentage points (0-100)"}
    both = aoi & np.isfinite(px[first]) & np.isfinite(px[last])
    out["share_over_limit_pooled_10m_pixels"] = float(
        (np.abs(px[last] - px[first])[both] > PP_LIMIT).mean()
    )
    return out, cell, ok


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    v = cfg.static.vintages
    aoi = landsat.berlin_mask(cfg, cfg.grid.fine_m)
    inside = grid.block_mean(aoi.astype(np.float64), 10) >= MIN_INSIDE
    i0, i1, b0, b1 = (
        min(v["imperviousness"]),
        max(v["imperviousness"]),
        min(v["buildings"]),
        max(v["buildings"]),
    )
    out = {"cells_inside_berlin": int(inside.sum()), "min_inside_share": MIN_INSIDE}

    imp, imp_cell, imp_ok = imperviousness(cfg, inside, aoi, i0, i1)
    out[f"imperviousness_{i0}_vs_{i1}"] = imp

    c0, h0, v0 = building_cells(cfg, b0)
    c1, h1, v1 = building_cells(cfg, b1)
    ok = inside & (v0 >= MIN_INSIDE) & (v1 >= MIN_INSIDE)
    both = ok & (c0 > 0) & (c1 > 0)
    out[f"buildings_{b0}_vs_{b1}"] = {
        "cells_left_out_by_source_gap": int((inside & ~ok).sum()),
        "coverage": change(c0[ok], c1[ok], PP_LIMIT / 100) | {"unit": "fraction of cell area"},
        "height_all_cells": change(h0[ok], h1[ok], HEIGHT_LIMIT_M) | {"unit": "m, 0 without"},
        "height_cells_with_buildings_in_both": change(h0[both], h1[both], HEIGHT_LIMIT_M),
    }
    same_cover = ok & imp_ok & (np.abs(c1 - c0) <= 0.02)
    out["imperviousness_where_building_coverage_unchanged_2pp"] = change(
        imp_cell[i0][same_cover], imp_cell[i1][same_cover], PP_LIMIT
    )
    out["cell_means"] = {
        f"imperviousness_pct_{i0}_{i1}": [imp_cell[i0][imp_ok].mean(), imp_cell[i1][imp_ok].mean()],
        f"building_coverage_{b0}_{b1}": [c0[ok].mean(), c1[ok].mean()],
    }
    out["vintages_that_exist"] = v
    out["vintage_used_by_year"] = {y: {s: pick(vs, y) for s, vs in v.items()} for y in _tree.YEARS}
    _tree.write_result(out_dir, out)


if __name__ == "__main__":
    main()
