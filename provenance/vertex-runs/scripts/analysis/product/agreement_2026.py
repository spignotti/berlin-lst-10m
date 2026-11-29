"""100 m agreement of the 2026 full-scene product against the Landsat observation.

2026 variant of agreement_2025.py (no test split exists for 2026; only the all-scenes rows).
Per scene the inference JSON holds `native_100m` = {mae, bias, count}: the 10 m output
averaged 10x10 on cells whose 100 pixels are all output-valid, against the native-valid
100 m Landsat cell. Here: pooled (cell-weighted) and scene-equal MAE over all 2026 scenes
(no test scenes in 2026; the --recheck of the 2025 script is not carried over).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROD = Path.home() / "vertex-runs/final/products/block1000-masked"
TEST = Path.home() / "vertex-runs/test2025/matrix-test"
RUNS = {"l4": "v6m-070b33c-l4-seed2-ep40-cos", "l1": "v6m-070b33c-l1-seed0-ep40-cos"}

rows = []
for arm in RUNS:
    for js in sorted((PROD / arm / "2026").glob("*/*.inference.json")):
        d = json.loads(js.read_text())
        n = d["native_100m"]
        rows.append({"arm": arm, "scene_id": d["scene_id"], "mae": n["mae"], "bias": n["bias"],
                     "cells": n["count"], "output_valid_px": d["output_valid_px"]})
df = pd.DataFrame(rows)
print("rows", len(df), "nulls", int(df.isna().sum().sum()), "scenes per arm", df.groupby("arm").size().to_dict())
df = df[df.cells > 0].copy()
df["abs_sum"] = df.mae * df.cells
df["bias_sum"] = df.bias * df.cells

out = []
for arm, run in RUNS.items():
    s = df[df.arm == arm]
    out.append({"arm": arm, "menge": "alle 2026-Szenen", "szenen": len(s), "zellen": int(s.cells.sum()),
                "MAE gepoolt": s.abs_sum.sum() / s.cells.sum(), "MAE szenengleich": s.mae.mean(),
                "Bias gepoolt": s.bias_sum.sum() / s.cells.sum()})
res = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))
res.to_csv(Path(__file__).with_name("agreement_2026.csv"), index=False)
df.to_csv(Path(__file__).with_name("agreement_2026_per_scene.csv"), index=False)
