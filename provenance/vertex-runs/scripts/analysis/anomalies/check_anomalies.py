# reads the 2025 test year; reported once, never used for a decision
"""Check the four stage-1 anomalies against the v6 matrix data (val 2024, test 2025).

Reads only local exports and evidence; recomputes nothing on a model.
(a) clamping: unclamped vs clamped pooled MAE per run and split, plus the share of
    predictions outside 150-400 K per epoch.
(b) selection metric recorded in the evidence; argmin of the epoch curve.
(c) pooled vs scene-equal vs patch-equal MAE, two independent ways.
(d) best-of-40 optimism (best vs last vs mean 36-40) and seed spread.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / "vertex-runs"
ARMS = ["l1", "l2", "l3", "l4", "l5", "loo-m", "loo-s", "no-ndvi-ndwi", "no-red-nir-idx"]
manifest = json.loads((ROOT / "test2025/matrix-test/test_export_manifest.json").read_text())
man = {r["run_label"]: r for r in manifest["runs"]}


def aggregations_pandas(df: pd.DataFrame) -> tuple[float, float, float]:
    pooled = df.abs_error_sum.sum() / df.valid_cells.sum()
    sc = df.groupby("scene_id")[["abs_error_sum", "valid_cells"]].sum()
    scene = (sc.abs_error_sum / sc.valid_cells).mean()
    patch = (df.abs_error_sum / df.valid_cells).mean()
    return float(pooled), float(scene), float(patch)


def aggregations_by_hand(df: pd.DataFrame) -> tuple[float, float, float]:
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    tot_n = tot_d = 0.0
    patch_vals = []
    for s, a, c in zip(df.scene_id, df.abs_error_sum, df.valid_cells, strict=True):
        num[s] = num.get(s, 0.0) + float(a)
        den[s] = den.get(s, 0.0) + float(c)
        tot_n += float(a)
        tot_d += float(c)
        patch_vals.append(float(a) / float(c))
    scene = sum(num[s] / den[s] for s in num) / len(num)
    return tot_n / tot_d, scene, sum(patch_vals) / len(patch_vals)


rows = []
for arm in ARMS:
    for seed in (0, 1, 2):
        label = f"v6m-070b33c-{arm}-seed{seed}-ep40-cos"
        ev = json.loads((ROOT / f"exports/evidence-matrix/{label}.evidence.json").read_text())
        summ = ev["full"]["summary"]
        epochs = ev["full"]["epoch_metrics"]
        curve = np.array([e["validation_mae_100m"] for e in epochs])
        outside = max(float(e.get("validation_pred_outside_lst_range_frac") or 0.0) for e in epochs)
        val = pd.read_parquet(ROOT / f"exports/matrix/{label}.parquet")
        test = pd.read_parquet(ROOT / f"test2025/matrix-test/{label}/eval_test_patches.parquet")
        assert val.valid_cells.gt(0).all() and test.valid_cells.gt(0).all()
        vp, vs, vpa = aggregations_pandas(val)
        tp, ts, tpa = aggregations_pandas(test)
        hv = aggregations_by_hand(val)
        ht = aggregations_by_hand(test)
        assert np.allclose((vp, vs, vpa), hv, atol=1e-9), (label, hv)
        assert np.allclose((tp, ts, tpa), ht, atol=1e-9), (label, ht)
        m = man[label]
        rows.append(
            {
                "run": label,
                "arm": arm.upper(),
                "seed": seed,
                "selection_metric": summ["selection_metric"],
                "best_epoch": summ["best_epoch"],
                "argmin_epoch": int(curve.argmin()) + 1,
                "val_best_unclamped": summ["best_metric"],
                "val_recomputed_unclamped": m["recomputed_validation_mae_100m"],
                "val_pooled_clamped": vp,
                "val_scene": vs,
                "val_patch": vpa,
                "test_unclamped": m["recomputed_test_mae_100m"],
                "test_pooled_clamped": tp,
                "test_report_clamped": m["test_report"]["mae_100m"],
                "test_scene": ts,
                "test_patch": tpa,
                "max_outside_frac_any_epoch": outside,
                "val_last": float(curve[-1]),
                "val_mean_36_40": float(curve[35:40].mean()),
                "n_epochs": len(curve),
                "val_scenes": val.scene_id.nunique(),
                "test_scenes": test.scene_id.nunique(),
                "val_patches": len(val),
                "test_patches": len(test),
            }
        )

df = pd.DataFrame(rows)
df["clamp_effect_val"] = df.val_pooled_clamped - df.val_recomputed_unclamped
df["clamp_effect_test"] = df.test_pooled_clamped - df.test_unclamped
df["scene_minus_pooled_val"] = df.val_scene - df.val_pooled_clamped
df["scene_minus_pooled_test"] = df.test_scene - df.test_pooled_clamped
df["best_minus_last"] = df.val_best_unclamped - df.val_last
df["best_minus_mean36_40"] = df.val_best_unclamped - df.val_mean_36_40
out = ROOT / "analysis/anomalies"
df.to_csv(out / "per_run.csv", index=False)

print("rows", len(df), "nulls", int(df.isna().sum().sum()))
print("patches val/test", df.val_patches.unique(), df.test_patches.unique())
print("scenes val/test", df.val_scenes.unique(), df.test_scenes.unique())
print("selection metrics", df.selection_metric.unique())
print("best_epoch == argmin of curve:", bool((df.best_epoch == df.argmin_epoch).all()))
print("best_metric vs recomputed val (max abs diff)", float((df.val_best_unclamped - df.val_recomputed_unclamped).abs().max()))
print("(a) max outside-range share any epoch", df.max_outside_frac_any_epoch.max())
print("(a) clamp effect val max abs", df.clamp_effect_val.abs().max(), "test max abs", df.clamp_effect_test.abs().max())
print("(a) test export pooled vs test_report max abs", float((df.test_pooled_clamped - df.test_report_clamped).abs().max()))
agg = df.groupby("arm").agg(
    val_pooled=("val_pooled_clamped", "mean"),
    val_scene=("val_scene", "mean"),
    val_patch=("val_patch", "mean"),
    test_pooled=("test_pooled_clamped", "mean"),
    test_scene=("test_scene", "mean"),
    test_patch=("test_patch", "mean"),
    seed_sd_val_pooled=("val_pooled_clamped", lambda s: s.std(ddof=1)),
    seed_sd_val_scene=("val_scene", lambda s: s.std(ddof=1)),
    seed_sd_test_scene=("test_scene", lambda s: s.std(ddof=1)),
    best_minus_last=("best_minus_last", "mean"),
    best_minus_mean36_40=("best_minus_mean36_40", "mean"),
)
pd.set_option("display.width", 250)
print(agg.round(4))
agg.to_csv(out / "per_arm.csv")
print("sample rows")
print(df[["run", "best_epoch", "val_best_unclamped", "val_pooled_clamped", "val_scene", "test_unclamped", "test_pooled_clamped", "test_scene"]].head(4).to_string())
