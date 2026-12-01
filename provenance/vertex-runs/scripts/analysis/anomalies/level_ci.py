# reads the 2025 test year; reported once, never used for a decision
"""Scene-cluster bootstrap CI of the MAE level (scene-equal and pooled), B=10000, rng 0."""
from pathlib import Path
import numpy as np, pandas as pd
R = Path.home() / "vertex-runs"
def ci(df):
    sc = df.groupby("scene_id")[["abs_error_sum", "valid_cells"]].sum()
    a, c = sc.abs_error_sum.to_numpy(), sc.valid_cells.to_numpy()
    rng = np.random.default_rng(0); n = len(a)
    idx = rng.integers(0, n, size=(10000, n))
    scene = (a / c)[idx].mean(1); pooled = a[idx].sum(1) / c[idx].sum(1)
    return ((a / c).mean(), *np.percentile(scene, [2.5, 97.5]), a.sum() / c.sum(), *np.percentile(pooled, [2.5, 97.5]), n)
for arm, seed in [("l4", 2), ("l1", 0)]:
    lab = f"v6m-070b33c-{arm}-seed{seed}-ep40-cos"
    for split, f in [("val2024", R / f"exports/matrix/{lab}.parquet"), ("test2025", R / f"test2025/matrix-test/{lab}/eval_test_patches.parquet")]:
        s, sl, sh, p, pl, ph, n = ci(pd.read_parquet(f))
        print(f"{lab} {split} scenes={n} scene-equal {s:.4f} [{sl:.4f}, {sh:.4f}]  pooled {p:.4f} [{pl:.4f}, {ph:.4f}]")
