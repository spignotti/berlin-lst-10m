"""10 m difference map L4 minus L1 from the product mosaics, with the geodaten checks.

Per overpass: L4 - L1 on pixels valid in both (no fill). Season map per year: mean of the
per-overpass differences, with a count raster. Checks printed: CRS, transform/shape equality,
nodata, units, value ranges, valid counts, tile-seam test (output columns/rows on the tile
centre-crop boundaries vs other 100 m cell edges), and a plot.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio

PROD = Path.home() / "vertex-runs/final/products/block1000-masked"
OUT = Path.home() / "vertex-runs/final/products/block1000-masked/diff_l4_minus_l1"
OUT.mkdir(parents=True, exist_ok=True)
summary: dict[str, object] = {}


def read(p: Path):
    with rasterio.open(p) as s:
        assert str(s.crs) == "EPSG:25833", (p, s.crs)
        assert s.count == 1 and s.dtypes[0] == "float32"
        assert s.nodata is None or np.isnan(s.nodata), s.nodata
        return s.read(1), s.transform, s.profile


def seam_stats(a: np.ndarray, col_off: int, row_off: int) -> dict[str, float]:
    # product tiles are 160 px on the patch lattice (multiples of 160 from the grid origin);
    # 1 km prior-block edges are multiples of 100. Steps are mean |difference| between
    # neighbouring 10 m pixels across each kind of line (K).
    out = {}
    for axis, off in (("x", col_off), ("y", row_off)):
        ax = 1 if axis == "x" else 0
        g = np.abs(np.diff(a, axis=ax))
        idx = np.arange(g.shape[ax]) + 1 + off
        km = idx % 100 == 0
        seam = (idx % 160 == 0) & ~km
        cell = (idx % 10 == 0) & ~km & ~(idx % 160 == 0)
        inside = idx % 10 != 0
        sel = (lambda m: g[:, m]) if ax == 1 else (lambda m: g[m, :])
        for name, m in (("tile_edge", seam), ("km_edge", km & ~(idx % 160 == 0)), ("cell_edge", cell), ("inside", inside)):
            out[f"{axis}_{name}"] = round(float(np.nanmean(sel(m))), 4)
    return out

for year in ("2025", "2026"):
    l4 = sorted((PROD / "l4" / year / "overpass").glob("*.lst10m.tif"))
    diffs, ref = [], None
    per = []
    for p4 in l4:
        p1 = PROD / "l1" / year / "overpass" / p4.name
        assert p1.exists(), p1
        a4, t4, prof = read(p4)
        a1, t1, _ = read(p1)
        assert t4 == t1 and a4.shape == a1.shape, (p4.name, t4, t1)
        if ref is None:
            ref = (t4, a4.shape, prof)
        assert t4 == ref[0] and a4.shape == ref[1], "overpasses not on one grid"
        both = np.isfinite(a4) & np.isfinite(a1)
        d = np.where(both, a4 - a1, np.nan).astype("float32")
        diffs.append(d)
        per.append({"overpass": p4.name.split(".")[0], "valid_px": int(both.sum()),
                    "mean_K": float(np.nanmean(d)) if both.any() else None,
                    "p5_K": float(np.nanpercentile(d, 5)) if both.any() else None,
                    "p95_K": float(np.nanpercentile(d, 95)) if both.any() else None})
        prof_out = dict(prof, dtype="float32", nodata=np.nan, compress="deflate", tiled=True, blockxsize=512, blockysize=512)
        with rasterio.open(OUT / f"{p4.name.split('.')[0]}.diff_l4_minus_l1.tif", "w", **prof_out) as dst:
            dst.write(d, 1)
            dst.update_tags(units="K", definition="L4 seed 2 minus L1 seed 0, product form block1000 masked")
    stack = np.stack(diffs)
    cnt = np.isfinite(stack).sum(0).astype("int16")
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(stack, axis=0).astype("float32")
    prof_out = dict(ref[2], dtype="float32", nodata=np.nan, compress="deflate", tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(OUT / f"season_{year}.mean_diff_l4_minus_l1.tif", "w", **prof_out) as dst:
        dst.write(mean, 1)
        dst.update_tags(units="K", definition=f"mean over {len(diffs)} overpasses of L4-L1 where both valid")
    prof_c = dict(ref[2], dtype="int16", nodata=-1, compress="deflate", tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(OUT / f"season_{year}.count.tif", "w", **prof_c) as dst:
        dst.write(cnt, 1)
    tr = ref[0]
    col_off = int(round((tr.c - 369190.0) / 10)); row_off = int(round((5838410.0 - tr.f) / 10))
    seams = [seam_stats(np.stack([d])[0], col_off, row_off) for d in diffs[:3]]
    l4seam = seam_stats(read(l4[0])[0], col_off, row_off)
    summary[year] = {"overpasses": len(diffs), "grid": {"crs": "EPSG:25833", "transform": list(tr)[:6], "shape": list(ref[1]), "grid_offset_px": [col_off, row_off]},
                     "per_overpass": per, "season_mean_K": float(np.nanmean(mean)),
                     "season_p5_p95_K": [float(np.nanpercentile(mean, 5)), float(np.nanpercentile(mean, 95))],
                     "season_valid_px": int(np.isfinite(mean).sum()), "seams_diff_first3": seams, "seams_l4_first_overpass": l4seam}
    print(year, json.dumps({k: v for k, v in summary[year].items() if k != "per_overpass"}, indent=1))

(OUT / "diff_summary.json").write_text(json.dumps(summary, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
for i, year in enumerate(("2025", "2026")):
    with rasterio.open(OUT / f"season_{year}.mean_diff_l4_minus_l1.tif") as s:
        m = s.read(1); b = s.bounds
    im = ax[i].imshow(m, cmap="RdBu_r", vmin=-1.5, vmax=1.5, extent=(b.left, b.right, b.bottom, b.top))
    ax[i].set_title(f"L4 - L1, mean of overpasses {year}"); ax[i].set_xlabel("E (m, EPSG:25833)")
    plt.colorbar(im, ax=ax[i], label="K", shrink=0.8)
plt.tight_layout(); plt.savefig(OUT / "diff_l4_minus_l1_season.png", dpi=80)
