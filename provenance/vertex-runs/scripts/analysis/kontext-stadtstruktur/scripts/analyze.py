# reads the 2025 test year; reported once, never used for a decision
# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Per Stadtstruktur class (Proposal B), per context-feature group: paired MAE difference in K for
three evaluations (validation 2024, test 2025 [descriptive only], spatial holdout unseen anchors).

Reuses analysis.spatial_error unchanged: group_weights, group_scene_metrics, group_paired_differences
(unit scene, mean over seeds, B = 10 000, rng 0, 95 % percentile CI, >= 50 effective cells per
scene-group, >= 10 supported scenes for an interval). Sign: positive = the group helps (the arm
without it is worse), i.e. (arm without group) - L4; total context is reported as L1 - L4.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from berlin_lst_downscaling.analysis import spatial_error as se
from berlin_lst_downscaling.modeling import v6_val_rescore as rescore

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

SHARES = C.ROOT / "exports" / "spatial-analysis-runs" / "inputs" / "shares-2024.parquet"
ARMS = ["L1", "L2", "L3", "L4", "L5", "LOO-M", "LOO-S", "NO-NDVI-NDWI", "NO-RED-NIR-IDX"]
# name -> (arm A = arm without the group, arm B = L4); total context: L1 - L4
CONTRIB = {
    "morphology (LOO-M - L4)": ("LOO-M", "L4"),
    "shadow (LOO-S - L4)": ("LOO-S", "L4"),
    "ERA5 (L3 - L4)": ("L3", "L4"),
    "NDVI/NDWI (NO-NDVI-NDWI - L4)": ("NO-NDVI-NDWI", "L4"),
    "RED/NIR/indices (NO-RED-NIR-IDX - L4)": ("NO-RED-NIR-IDX", "L4"),
    "total context (L1 - L4)": ("L1", "L4"),
}
EVALS = {
    "validation": ("validation 2024, all 27 scenes", "matrix_validation", "cells_validation"),
    "test": ("test 2025 (descriptive, not for selection)", "matrix_test", "cells_test"),
    "holdout": ("spatial holdout v1, unseen anchors, validation 2024", "holdout", "cells_holdout"),
}


def labels_for(ev: str) -> list[tuple[str, int, str]]:
    out = []
    for arm in ARMS:
        for seed in (0, 1, 2):
            if ev == "holdout":
                lab = C.holdout_label(arm, seed)
                f = C.PRED_DIR / f"holdout_{lab}.npy"
            else:
                lab = f"v6m-070b33c-{C.ARM_SLUG[arm]}-seed{seed}-ep40-cos"
                f = C.PRED_DIR / f"matrix_{ev}_{lab}.npy"
            if f.exists():
                out.append((arm, seed, lab))
    return out


def load_cell_errors(ev: str, runs: list[tuple[str, int, str]]) -> se.CellErrors:
    cells = pd.read_parquet(C.PRED_DIR / f"{EVALS[ev][2]}.parquet")
    order = np.lexsort((cells["col"].to_numpy(), cells["row"].to_numpy(), cells["scene_id"].to_numpy()))
    cells = cells.iloc[order].reset_index(drop=True)
    errs, ids = [], []
    for arm, seed, lab in runs:
        f = C.PRED_DIR / (f"holdout_{lab}.npy" if ev == "holdout" else f"matrix_{ev}_{lab}.npy")
        pred = np.load(f).astype(np.float64)[order]
        errs.append(pred - cells["target_k"].to_numpy(dtype=np.float64))
        ids.append(se.RunIdentity(arm, seed, lab))
    return se.CellErrors(
        cells[["scene_id", "patch_id", "row", "col", "target_k"]], tuple(ids), np.vstack(errs)
    )


def analyse(ev: str, weights, roles) -> dict:
    runs = labels_for(ev)
    arms = sorted({a for a, _, _ in runs})
    ce = load_cell_errors(ev, runs)
    per_run = se.group_scene_metrics(ce, weights, min_effective_cells=se.DEFAULT_MIN_EFFECTIVE_CELLS)
    summary = se.group_summary(per_run)
    res = {
        "label": EVALS[ev][0],
        "arms": arms,
        "n_runs": len(runs),
        "n_cells": int(len(ce.cells)),
        "n_scenes": int(ce.cells["scene_id"].nunique()),
        "levels": {},
        "contrib": {},
    }
    for arm in ("L1", "L4"):
        if arm in arms:
            sub = summary[summary["arm"] == arm]
            for r in sub.to_dict("records"):
                res["levels"].setdefault(r["group"], {})[arm] = {
                    k: (float(r[k]) if k != "n_scenes" else int(r[k]))
                    for k in ("n_scenes", "effective_cells", "scene_equal_mae_k", "pooled_mae_k")
                }
    for name, (a, b) in CONTRIB.items():
        if a not in arms or b not in arms:
            continue
        sub = per_run[per_run["arm"].isin([a, b])]
        diffs = se.group_paired_differences(sub, a, b)
        alt = {d['group']: d['ci'] for d in se.group_paired_differences(sub, a, b, min_scenes=5)}
        ssub = se.group_summary(sub)
        eff = {
            g: float(ssub[(ssub["arm"] == b) & (ssub["group"] == g)]["effective_cells"].iloc[0])
            for g in set(ssub["group"])
        }
        res["contrib"][name] = {
            d["group"]: {
                "diff_k": d["diff"], "ci": d["ci"], "ci_min5_sensitivity": alt[d["group"]], "n_scenes": d["n_scenes"],
                "effective_cells": eff[d["group"]], "mae_without_group": d["mae_a"] if name != "total context (L1 - L4)" else d["mae_a"],
                "mae_b": d["mae_b"], "fraction_scenes_a_worse": 1.0 - d["fraction_scenes_a_better"],
                "interval_note": d["interval_note"], "role": roles.get(d["group"]),
            }
            for d in diffs
        }  # fmt: skip
    return res


def main() -> None:
    typ_to_group, roles = se._typ_to_group()
    shares = pq.read_table(SHARES).to_pandas()
    weights = se.group_weights(shares, typ_to_group)
    out = {
        "note": "Exploratory, unadjusted 95 % percentile intervals (scene bootstrap, B=10000, rng 0). "
        "Positive = the group helps (arm without it has higher MAE). Test 2025: descriptive only.",
        "stadtstruktur_vintage": int(shares["vintage"].iloc[0]),
        "parameters": {
            "n_bootstrap": se.DEFAULT_N_BOOTSTRAP, "rng_seed": se.DEFAULT_RNG_SEED,
            "min_effective_cells": se.DEFAULT_MIN_EFFECTIVE_CELLS, "min_scenes": se.DEFAULT_MIN_SCENES,
            "share_column": se.DEFAULT_SHARE_COLUMN, "unit": "scene", "seed_handling": "mean over seeds",
        },  # fmt: skip
        "evals": {},
    }
    for ev in sys.argv[1:] or list(EVALS):
        out["evals"][ev] = analyse(ev, weights, roles)
        print(ev, out["evals"][ev]["n_runs"], "runs", flush=True)
    path = C.OUT / ("result.json" if not sys.argv[1:] else "result_partial.json")
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
