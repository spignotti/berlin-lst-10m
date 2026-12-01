# reads the 2025 test year; reported once, never used for a decision
"""100 m agreement of the 2025 full-scene product against the Landsat observation.

Per scene the inference JSON holds `native_100m` = {mae, bias, count}: the 10 m output
averaged 10x10 on cells whose 100 pixels are all output-valid, against the native-valid
100 m Landsat cell. Here: pooled (cell-weighted) and scene-equal MAE over all 2025 scenes
and over the 24 test scenes, next to the stored patch test numbers. A second, independent
recomputation from the written GeoTIFFs and the ARD Landsat COGs checks the JSON values
for a sample of scenes.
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
    for js in sorted((PROD / arm / "2025").glob("*/*.inference.json")):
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
    t = pd.read_parquet(TEST / run / "eval_test_patches.parquet")
    sc = t.groupby("scene_id")[["abs_error_sum", "valid_cells"]].sum()
    test_scenes = set(sc.index)
    for label, sel in [("alle 2025-Szenen", df.arm == arm), ("24 Testszenen", (df.arm == arm) & df.scene_id.isin(test_scenes))]:
        s = df[sel]
        out.append({"arm": arm, "menge": label, "szenen": len(s), "zellen": int(s.cells.sum()),
                    "MAE gepoolt": s.abs_sum.sum() / s.cells.sum(), "MAE szenengleich": s.mae.mean(),
                    "Bias gepoolt": s.bias_sum.sum() / s.cells.sum()})
    out.append({"arm": arm, "menge": "Test 2025 (Patches, gespeichert)", "szenen": len(sc), "zellen": int(sc.valid_cells.sum()),
                "MAE gepoolt": sc.abs_error_sum.sum() / sc.valid_cells.sum(),
                "MAE szenengleich": (sc.abs_error_sum / sc.valid_cells).mean(), "Bias gepoolt": np.nan})
res = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))
res.to_csv(Path(__file__).with_name("agreement_2025.csv"), index=False)
df.to_csv(Path(__file__).with_name("agreement_2025_per_scene.csv"), index=False)

if "--recheck" in sys.argv:
    # independent recomputation for 3 scenes from the GeoTIFF and the Landsat COG
    import rasterio
    from rasterio.windows import from_bounds
    led = pd.read_parquet(Path.home() / "vertex-runs/inference/state/ard_v10_ledger.parquet")
    led = led[led.source == "landsat-c2-l2"].set_index("scene_id")
    for sid in df[df.arm == "l4"].sort_values("cells").scene_id.iloc[[-1, -2, len(df[df.arm == "l4"]) // 2]]:
        with rasterio.open(PROD / "l4" / "2025" / sid / f"{sid}.lst10m.tif") as s:
            a = s.read(1); tr = s.transform; assert str(s.crs) == "EPSG:25833"
        h, w = (a.shape[0] // 10) * 10, (a.shape[1] // 10) * 10
        blk = a[:h, :w].reshape(h // 10, 10, w // 10, 10)
        full = np.isfinite(blk).all(axis=(1, 3))
        mean100 = np.nanmean(blk, axis=(1, 3))
        cog = str(led.loc[sid, "path_cog"]); flag = str(led.loc[sid, "path_flag"])
        cog = cog.replace("gs://<retired-bucket>/", "gs://<data-bucket>/"); flag = flag.replace("gs://<retired-bucket>/", "gs://<data-bucket>/")
        with rasterio.open(cog) as L, rasterio.open(flag) as F:
            win = from_bounds(tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f, L.transform)
            st = L.read(1, window=win, boundless=True, fill_value=np.nan).astype("float64")
            fl = F.read(1, window=win, boundless=True, fill_value=255)
        ok = full & np.isfinite(st) & (fl == 0) & (st >= 150) & (st <= 400)
        diff = mean100[ok] - st[ok]
        j = df[(df.arm == "l4") & (df.scene_id == sid)].iloc[0]
        print(f"recheck {sid}: by hand MAE {np.abs(diff).mean():.4f} bias {diff.mean():+.4f} cells {ok.sum()} | json MAE {j.mae:.4f} bias {j.bias:+.4f} cells {j.cells}")
