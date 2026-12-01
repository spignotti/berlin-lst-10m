# reads the 2025 test year; reported once, never used for a decision
"""Scenes with few valid 100 m cells in the 2025 product agreement (from agreement_2025_per_scene.csv, arm l4)."""
import json
from pathlib import Path
import pandas as pd
d = pd.read_csv(Path(__file__).with_name("agreement_2025_per_scene.csv")); l = d[d.arm == "l4"].sort_values("cells")
res = {"scenes": len(l), "total_cells": int(l.cells.sum()), "scene_equal_mae": l.mae.mean(),
       "pooled_mae": (l.mae * l.cells).sum() / l.cells.sum()}
for thr in (100, 1000, 5000, 10000):
    s = l[l.cells < thr]; r = l[l.cells >= thr]
    res[f"cells_lt_{thr}"] = {"n_scenes": len(s), "cell_share": s.cells.sum() / l.cells.sum(), "mae_scene_mean_small": s.mae.mean(),
                              "scene_equal_mae_rest": r.mae.mean(), "max_cells_small": int(s.cells.max())}
res["smallest_15"] = {"max_cells": int(l.cells.iloc[14]), "cell_share": l.cells.iloc[:15].sum() / l.cells.sum(),
                      "mae_mean_small": l.mae.iloc[:15].mean(), "scene_equal_mae_rest_24": l.mae.iloc[15:].mean()}
Path(__file__).with_name("few_cells_2025.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))

# The 15 scenes without an accepted test patch (2025 scenes not in eval_test_patches) vs the 24 test scenes
t = pd.read_parquet(Path.home() / "vertex-runs/test2025/matrix-test/v6m-070b33c-l4-seed2-ep40-cos/eval_test_patches.parquet")
m = pd.read_parquet(Path(__file__).parents[1] / "methodik-belege/v4-bundle/manifest.parquet").set_index("scene_id")
non = l[~l.scene_id.isin(set(t.scene_id))]; tst = l[l.scene_id.isin(set(t.scene_id))]
nt = {"n_scenes": len(non), "cells": int(non.cells.sum()), "cell_share": non.cells.sum() / l.cells.sum(), "mae_scene_equal": non.mae.mean(),
      "mae_pooled": (non.mae * non.cells).sum() / non.cells.sum(), "max_cells": int(non.cells.max()),
      "aoi_clear_frac_mean": float(m.loc[non.scene_id, "aoi_clear_frac"].mean()), "cloud_cover_mean": float(m.loc[non.scene_id, "cloud_cover"].mean()),
      "test_scenes_aoi_clear_frac_mean": float(m.loc[tst.scene_id, "aoi_clear_frac"].mean()), "test_scenes_cloud_cover_mean": float(m.loc[tst.scene_id, "cloud_cover"].mean()),
      "test_scenes_mae_scene_equal": tst.mae.mean()}
Path(__file__).with_name("few_cells_2025.json").write_text(json.dumps({**res, "scenes_not_in_test_patches": nt}, indent=1)); print(json.dumps(nt, indent=1))
