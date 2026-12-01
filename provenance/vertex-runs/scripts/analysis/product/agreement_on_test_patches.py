# reads the 2025 test year; reported once, never used for a decision
"""Product 2025 (full-scene, form B) scored on exactly the test-patch windows vs the stored patch test.

Separates the two reasons the full-scene 100 m agreement can differ from the test number:
cell population (whole AOI vs anchor patches) and inference context (scene tiling vs patch).
Patch window: patch_id `<scene>:E<x>N<y>`, x/y = upper-left corner in EPSG:25833, 160 x 160 px.
Cells: 100 m cells in the window whose 100 product pixels are valid and whose Landsat cell is
native-valid. The stored test uses the training eligibility mask instead (stricter or equal).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds

arm, run = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("l4", "v6m-070b33c-l4-seed2-ep40-cos")
PROD = Path(sys.argv[3]) if len(sys.argv) > 3 else Path.home() / f"vertex-runs/final/products/block1000-masked/{arm}/2025"
EXPORT = Path(sys.argv[4]) if len(sys.argv) > 4 else Path.home() / f"vertex-runs/test2025/matrix-test/{run}/eval_test_patches.parquet"
t = pd.read_parquet(EXPORT)
if len(sys.argv) > 5:
    t = t[t.scene_id == sys.argv[5]]
led = pd.read_parquet(Path.home() / "vertex-runs/inference/state/ard_v10_ledger.parquet")
led = led[led.source == "landsat-c2-l2"].set_index("scene_id")
rows = []
for sid, g in t.groupby("scene_id"):
    with rasterio.open(PROD / sid / f"{sid}.lst10m.tif") as P:
        cog = str(led.loc[sid, "path_cog"]).replace("gs://<retired-bucket>/", "gs://<data-bucket>/")
        flg = str(led.loc[sid, "path_flag"]).replace("gs://<retired-bucket>/", "gs://<data-bucket>/")
        with rasterio.open(cog) as L, rasterio.open(flg) as F:
            st_all = L.read(1).astype("float64"); fl_all = F.read(1); LT = L.transform
        for _, r in g.iterrows():
            e, n = r.patch_id.split(":")[1][1:].split("N")
            x0, y1 = float(e), float(n)
            win = from_bounds(x0, y1 - 1600, x0 + 1600, y1, P.transform)
            a = P.read(1, window=win, boundless=True, fill_value=np.nan)
            assert a.shape == (160, 160)
            blk = a.reshape(16, 10, 16, 10)
            full = np.isfinite(blk).all(axis=(1, 3))
            m100 = np.nanmean(blk, axis=(1, 3)) if full.any() else np.full((16, 16), np.nan)
            c0 = int(round((x0 - LT.c) / 100)); r0 = int(round((LT.f - y1) / 100))
            st = st_all[r0:r0 + 16, c0:c0 + 16]; fl = fl_all[r0:r0 + 16, c0:c0 + 16]
            assert st.shape == (16, 16), (sid, r.patch_id)
            ok = full & np.isfinite(st) & (fl == 0) & (st >= 150) & (st <= 400)
            rows.append({"scene_id": sid, "patch_id": r.patch_id, "prod_abs": float(np.abs(m100[ok] - st[ok]).sum()),
                         "prod_cells": int(ok.sum()), "test_abs": r.abs_error_sum, "test_cells": r.valid_cells})
d = pd.DataFrame(rows)
print(arm, "patches", len(d), "scenes", d.scene_id.nunique())
print("cells product/test:", int(d.prod_cells.sum()), int(d.test_cells.sum()))
print(f"pooled MAE product on test windows {d.prod_abs.sum()/d.prod_cells.sum():.4f} | stored test {d.test_abs.sum()/d.test_cells.sum():.4f}")
sc = d.groupby("scene_id")[["prod_abs", "prod_cells", "test_abs", "test_cells"]].sum()
print(f"scene-equal MAE product {(sc.prod_abs/sc.prod_cells).mean():.4f} | stored test {(sc.test_abs/sc.test_cells).mean():.4f}")
same = d[d.prod_cells == d.test_cells]
print(f"patches with identical cell count: {len(same)}; pooled MAE there product {same.prod_abs.sum()/same.prod_cells.sum():.4f} vs test {same.test_abs.sum()/same.test_cells.sum():.4f}")
d.to_csv(Path(__file__).with_name(f"agreement_on_patches_{arm}_{EXPORT.stem}.csv"), index=False)
