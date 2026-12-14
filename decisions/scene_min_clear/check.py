"""scene_min_clear: does "at least 5 % of Berlin clear" remove scenes that would yield patches?

Question
    Does the rule "at least 5 % of Berlin clear" ever remove a scene that would
    have yielded training patches?

Data
    Raw Landsat QA_PIXEL and ST_B10 (30 m) of every scene 2017 to 2023 that the
    pipeline's Landsat search finds over the area (blst.sources.stac: months of the
    period, Tier 1), read through blst.landsat and cached under raw/. The unit is
    the scene. No stage applies the rule any more, so the check applies it as the
    selection step did: a scene fails it for "insufficient_aoi_overlap" when its
    valid footprint (QA fill bit unset) covers less than 5 % of Berlin, and for
    "insufficient_clear_fraction" when, with enough footprint, its day is clear on
    less than 5 % of Berlin. The scenes that pass both serve as control. The patch
    lattice: the pipeline's positions (blst.patches.folds, 16 x 16 cells of 100 m,
    1.6 km); a patch is eligible when at least 244 of its 256 cells (95 %,
    blst.patches.index.min_cells) are valid.

Method
    Clear as the rule defined it: no fill, no cloud confidence medium or high, no
    cloud shadow, cirrus or snow bit, read at 10 m (the 30 m pixel containing the
    10 m pixel centre) over the 10 m pixels inside Berlin. Three shares per scene:
    footprint and clear share of the scene alone, and the clear share of the day's
    mosaic of all scenes of that date (the first scene in id order with a non-fill
    pixel wins). A cell is eligible on the Landsat side when the pipeline's target
    of the scene has it valid (blst.landsat.scene_target: mask bits, 150 to 400 K,
    300 m buffer). The Sentinel-2 side of the eligibility is not judged. A patch
    lies "in Berlin" when at least half of its cells lie at least half inside the
    boundary.

Criterion (fixed before the run)
    If no rejected scene has a patch that passes the lattice rule on the Landsat
    side, the rule is a pure cost filter and is replaced by "at least one
    eligible patch". If some do, their number and clear share are reported and the
    rule is dropped in favour of the patch rule.

Run
    uv run python decisions/scene_min_clear/check.py [--config FILE ...] [--out DIR]
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import _landsat_raw as L  # noqa: E402
import _tree  # noqa: E402

from blst import grid, landsat  # noqa: E402
from blst.patches.folds import positions as patch_positions  # noqa: E402
from blst.patches.index import min_cells  # noqa: E402
from blst.sources import stac  # noqa: E402

MIN_SHARE = 0.05  # the rule under test
SETS = ("rejected_clear", "rejected_overlap", "passing")


# --- data ------------------------------------------------------------------------------------
def rule_clear(qa: np.ndarray) -> np.ndarray:
    """Clear as the rule read QA_PIXEL: no fill, cloud confidence < 2, shadow, cirrus, snow."""
    return ~landsat.has_bits(qa, [0, 2, 4, 5]) & (((qa >> 8) & 0b11) < 2)


def scenes_by_day(cfg) -> dict[str, list[dict]]:
    """Every scene of the check years, grouped by date, each date in id order."""
    days = defaultdict(list)
    for year in L.check_years(cfg):
        for item in stac.search_landsat(cfg, year):
            days[item["id"][17:25]].append(item)
    return {d: sorted(items, key=lambda it: it["id"]) for d, items in sorted(days.items())}


def lattice(cfg):
    """Cell windows of the patch positions and whether each lies in Berlin."""
    r0, c0 = grid.offset(cfg, cfg.grid.cell_m)
    n = cfg.patches.cells
    windows = [
        (slice(r - r0, r - r0 + n), slice(c - c0, c - c0 + n))
        for r, c in patch_positions(cfg)[["row", "col"]].itertuples(index=False)
    ]
    berlin = L.berlin_cells(cfg)
    in_berlin = np.array([berlin[w].sum() >= n * n // 2 for w in windows])
    return windows, in_berlin


# --- measurement -----------------------------------------------------------------------------
def one_day(cfg, items, inside10, windows, in_berlin) -> dict:
    """Shares and eligible patches of every scene of one date."""
    share = lambda plane: float((plane & inside10).sum() / inside10.sum())  # noqa: E731
    qa = {it["id"]: landsat.read_scene(cfg, it)[1] for it in items}
    mosaic = np.ones_like(next(iter(qa.values())))  # fill bit set
    for q in reversed(qa.values()):  # the first scene with a non-fill pixel wins
        mosaic = np.where((q & 1) == 0, q, mosaic)
    clear_day = share(L.nearest(cfg, rule_clear(mosaic), cfg.grid.fine_m))
    out = {}
    for item in items:
        q = qa[item["id"]]
        valid = np.isfinite(landsat.scene_target(cfg, item))
        counts = np.array([valid[w].sum() for w in windows])
        hit = counts >= min_cells(cfg)
        out[item["id"]] = {
            "footprint": share(L.nearest(cfg, (q & 1) == 0, cfg.grid.fine_m)),
            "clear_alone": share(L.nearest(cfg, rule_clear(q), cfg.grid.fine_m)),
            "clear_day": clear_day,
            "patches": int(hit.sum()),
            "patches_in_berlin": int((hit & in_berlin).sum()),
            "max_eligible_cells": int(counts.max()),
        }
    return out


def rule_set(scene: dict) -> str:
    if scene["footprint"] < MIN_SHARE:
        return "rejected_overlap"
    return "rejected_clear" if scene["clear_day"] < MIN_SHARE else "passing"


def set_summary(scenes: dict) -> dict:
    """Patches of the scenes of one set, and those with a patch inside Berlin."""
    in_city = {s: v for s, v in scenes.items() if v["patches_in_berlin"] > 0}
    below = [v for v in scenes.values() if v["clear_day"] < MIN_SHARE]
    return {
        "n_scenes": len(scenes),
        "n_scenes_with_patch": sum(v["patches"] > 0 for v in scenes.values()),
        "n_patches": sum(v["patches"] for v in scenes.values()),
        "n_scenes_with_patch_in_berlin": len(in_city),
        "n_patches_in_berlin": sum(v["patches_in_berlin"] for v in scenes.values()),
        "scenes_with_day_clear_below_5pct": len(below),
        "scenes_with_patch_and_day_clear_below_5pct": sum(v["patches"] > 0 for v in below),
        "scenes_with_patch_in_berlin_and_day_clear_below_5pct": sum(
            v["patches_in_berlin"] > 0 for v in below
        ),
        "scenes_with_patch_in_berlin": dict(
            sorted(in_city.items(), key=lambda kv: -kv[1]["patches_in_berlin"])
        ),
    }


# --- output ----------------------------------------------------------------------------------
def main():
    cfg, out = _tree.setup(__file__, __doc__)
    days = scenes_by_day(cfg)
    L.fetch(cfg, [it for items in days.values() for it in items])
    inside10 = landsat.berlin_mask(cfg, cfg.grid.fine_m)
    windows, in_berlin = lattice(cfg)
    scenes = {}
    for items in days.values():
        scenes |= one_day(cfg, items, inside10, windows, in_berlin)
    print(f"{len(scenes)} scenes on {len(days)} days, {len(windows)} patch positions")
    sets = {k: {s: v for s, v in scenes.items() if rule_set(v) == k} for k in SETS}
    result = {"min_cells_per_patch": min_cells(cfg), "years": L.check_years(cfg)}
    result |= {k: set_summary(v) for k, v in sets.items()}
    rejected = [v for k in SETS[:2] for v in sets[k].values()]
    result["decision_inputs"] = {
        "rejected_scenes": len(rejected),
        "with_patch": sum(v["patches"] > 0 for v in rejected),
        "with_patch_in_berlin": sum(v["patches_in_berlin"] > 0 for v in rejected),
        "rejected_by_clear_rule_with_patch_in_berlin": result["rejected_clear"][
            "n_scenes_with_patch_in_berlin"
        ],
    }
    result["passing_scenes_without_patch"] = sum(
        v["patches"] == 0 for v in sets["passing"].values()
    )
    result["passing_scenes_without_patch_in_berlin"] = sum(
        v["patches_in_berlin"] == 0 for v in sets["passing"].values()
    )
    result["decision"] = (
        "no rejected scene has an eligible patch: the rule is a pure cost filter, "
        "replace by 'at least one eligible patch'"
        if result["decision_inputs"]["with_patch"] == 0
        else "rejected scenes have eligible patches: drop the 5 % rule in favour of the patch rule"
    )
    _tree.write_result(out, result)
    print(result["decision_inputs"], result["decision"], sep="\n")
    for k in SETS:
        print(k, {a: b for a, b in result[k].items() if a != "scenes_with_patch_in_berlin"})


if __name__ == "__main__":
    main()
