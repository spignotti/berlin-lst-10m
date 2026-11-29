"""Read-only statistics of the L4-minus-L1 difference rasters (written by diffmap.py), per year:
season-mean map (mean, SD, 5/95 %), overpass count per pixel (max, median over pixels with count > 0),
and the number of per-overpass difference rasters. Writes diffmap-stats.json next to this script; never writes into final/.
Run: uv run --with rasterio --with numpy python diffmap-stats.py"""
import json
from pathlib import Path
import numpy as np
import rasterio

D = Path.home() / "vertex-runs/final/products/block1000-masked/diff_l4_minus_l1"
out = {"source_dir": str(D)}
for year in ("2025", "2026"):
    n_rasters = len(sorted(D.glob(f"LC*_{year}????.diff_l4_minus_l1.tif")))
    with rasterio.open(D / f"season_{year}.mean_diff_l4_minus_l1.tif") as s:
        m = s.read(1).astype("float64"); shape = list(m.shape)
    with rasterio.open(D / f"season_{year}.count.tif") as s:
        c = s.read(1)
    v = m[np.isfinite(m)]
    cv = c[c > 0]
    out[year] = {
        "n_overpass_diff_rasters": n_rasters, "shape": shape, "valid_px_season_mean": int(v.size),
        "season_mean_K": float(v.mean()), "season_sd_K": float(v.std()), "season_sd_ddof1_K": float(v.std(ddof=1)),
        "season_p5_K": float(np.percentile(v, 5)), "season_p95_K": float(np.percentile(v, 95)),
        "count_max": int(cv.max()), "count_median": float(np.median(cv)), "count_px_gt0": int(cv.size),
        "count_mean": float(cv.mean()), "count_equals_finite_mask": bool(((c > 0) == np.isfinite(m)).all()),
    }
Path(__file__).with_name("diffmap-stats.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
