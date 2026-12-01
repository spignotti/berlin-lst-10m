# reads the 2025 test year; reported once, never used for a decision
# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Part B3: plausibility of the 10 m product. Within-100 m-cell deviation of the prediction (pixel minus mean of the 100 pixels of its cell)
against the 10 m features' own within-cell deviation (pixel minus cell mean) and against the raw feature, per dominant class.
Scenes: sample of 2025 L4 scenes (feature stack v6 downloaded one by one, deleted after use). Only complete cells (100 valid prediction px and 100 finite feature px with feature_valid == 1).
Run: part_b3.py <ss_dir> <scratch_dir>"""
import sys, os, json, subprocess
import numpy as np, pandas as pd, rasterio
from scipy.stats import spearmanr
from berlin_lst_downscaling.data.eda.rules import PROPOSAL_B
SS, TMP = sys.argv[1], sys.argv[2]; OUT = os.path.dirname(os.path.abspath(__file__))
SCENES = ['LC09_L2SP_193023_20250702_02_T1', 'LC08_L2SP_193023_20250928_02_T1', 'LC08_L2SP_193023_20250811_02_T1', 'LC08_L2SP_193023_20250507_02_T1',
          'LC08_L2SP_192024_20250617_02_T1', 'LC09_L2SP_193023_20250819_02_T1']
FE = ['ndvi', 'imperviousness', 'building_height_mean', 'svf']
H, W = 3884, 4699; NR, NC = 388, 469; ORIGIN = (369190.0, 5838410.0)
sh = pd.read_parquet(f'{SS}/100m/2024/shares.parquet'); ce = pd.read_parquet(f'{SS}/100m/2024/cells.parquet')
inside = set(ce.loc[ce.inside_aoi.astype(bool), 'cell_id'].astype(str)); sh = sh[sh.cell_id.astype(str).isin(inside)].copy()
sh['cls'] = sh.typ.map(lambda t: PROPOSAL_B[int(t)])
ar = sh.groupby(['row', 'col', 'cls']).area_m2.sum().reset_index().sort_values('area_m2', ascending=False)
tot = ar.groupby(['row', 'col']).area_m2.transform('sum'); ar['share'] = ar.area_m2 / tot
dom = ar.drop_duplicates(['row', 'col']); dom = dom[(dom.row < NR) & (dom.col < NC) & (dom.share >= 0.5)]
CL = sorted(dom.cls.unique()); ci = {c: i for i, c in enumerate(CL)}
D = np.full((NR, NC), -1, np.int16); D[dom.row.values, dom.col.values] = dom.cls.map(ci).values
def cells(a): return a[:NR * 10, :NC * 10].reshape(NR, 10, NC, 10).transpose(0, 2, 1, 3).reshape(NR, NC, 100)
rng = np.random.default_rng(0)
stats = []; samp = {}
for s in SCENES:
    tif = f'{TMP}/{s}.tif'; vt = f'{TMP}/{s}.feature_valid.tif'
    if not os.path.exists(tif):
        subprocess.run(['gsutil', '-q', 'cp', f'gs://<data-bucket>/features/v6/{s}/{s}.tif', f'gs://<data-bucket>/features/v6/{s}/{s}.feature_valid.tif', TMP], check=True)
    with rasterio.open(f'~/vertex-runs/final/products/block1000-masked/l4/2025/{s}/{s}.lst10m.tif') as r:
        assert r.crs.to_epsg() == 25833 and (r.transform.c, r.transform.f) == ORIGIN and r.shape == (H, W); y = r.read(1)
    with rasterio.open(tif) as r:
        assert r.crs.to_epsg() == 25833 and (r.transform.c, r.transform.f) == ORIGIN and r.shape == (H, W)
        names = list(r.descriptions); fx = {n: r.read(names.index(n) + 1) for n in FE}
    with rasterio.open(vt) as r: fv = r.read(1) == 1
    ok = np.isfinite(y) & fv
    for n in FE: ok &= np.isfinite(fx[n])
    oc = cells(ok).all(-1)                                           # complete cells
    cy = cells(y); dy = cy - cy.mean(-1, keepdims=True)
    print(s, 'pred px', int(np.isfinite(y).sum()), 'complete cells', int(oc.sum()), 'with class', int((oc & (D >= 0)).sum()))
    # sanity: in complete cells, is the 100 m block mean of the prediction within the cell (also compare with std of features)
    for n in FE:
        cx = cells(fx[n]); dx = cx - cx.mean(-1, keepdims=True)
        for c in range(len(CL) + 1):
            m = oc & ((D >= 0) if c == len(CL) else (D == c))
            if not m.any(): continue
            a, b, raw = dx[m].ravel().astype(np.float64), dy[m].ravel().astype(np.float64), cx[m].ravel().astype(np.float64)
            stats.append(dict(scene=s, cls='ALL' if c == len(CL) else CL[c], feat=n, n=a.size, sx=a.sum(), sy=b.sum(), sxx=(a * a).sum(), syy=(b * b).sum(), sxy=(a * b).sum(),
                              rx=raw.sum(), rxx=(raw * raw).sum(), rxy=(raw * b).sum(),
                              sd_dx=float(a.std()), sd_dy=float(b.std())))
            k = rng.choice(a.size, min(a.size, 15000), replace=False)
            samp.setdefault((('ALL' if c == len(CL) else CL[c]), n), []).append((a[k], b[k], raw[k]))
    os.remove(tif); os.remove(vt); del fx, cy, dy
S = pd.DataFrame(stats); S.to_csv(f'{OUT}/b3_scene_class_stats.csv', index=False)
def corr(n, sx, sy, sxx, syy, sxy):
    return (sxy - sx * sy / n) / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))
res = []
for (cls, f), g in S.groupby(['cls', 'feat']):
    t = g[['n', 'sx', 'sy', 'sxx', 'syy', 'sxy', 'rx', 'rxx', 'rxy']].sum()
    r_dev = corr(t.n, t.sx, t.sy, t.sxx, t.syy, t.sxy)
    r_raw = corr(t.n, t.rx, t.sy, t.rxx, t.syy, t.rxy)
    per = [corr(q.n, q.sx, q.sy, q.sxx, q.syy, q.sxy) for q in g.itertuples() if q.n >= 5000]
    A = np.concatenate([x[0] for x in samp[(cls, f)]]); B = np.concatenate([x[1] for x in samp[(cls, f)]]); R = np.concatenate([x[2] for x in samp[(cls, f)]])
    rs_dev = spearmanr(A, B)[0] if A.std() > 0 else np.nan; rs_raw = spearmanr(R, B)[0]
    # slope of within-cell deviation (K per unit of feature deviation)
    slope = (t.sxy - t.sx * t.sy / t.n) / (t.sxx - t.sx ** 2 / t.n)
    res.append(dict(cls=cls, feat=f, n_px=int(t.n), pearson_dev=r_dev, spearman_dev_sample=rs_dev, pearson_raw=r_raw, spearman_raw_sample=rs_raw, slope_K_per_unit=slope,
                    per_scene_median_pearson_dev=float(np.median(per)) if per else np.nan, per_scene_min=float(np.min(per)) if per else np.nan, per_scene_max=float(np.max(per)) if per else np.nan, n_scenes=len(per),
                    sd_feature_dev=float(np.sqrt((t.sxx - t.sx ** 2 / t.n) / t.n)), sd_pred_dev=float(np.sqrt((t.syy - t.sy ** 2 / t.n) / t.n))))
R = pd.DataFrame(res); R.to_csv(f'{OUT}/b3_correlations.csv', index=False)
json.dump(dict(scenes=SCENES, features=FE, dominant_min_share=0.5, correlations=json.loads(R.to_json(orient='records'))), open(f'{OUT}/result_b3.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(R.pivot(index='cls', columns='feat', values='pearson_dev').round(2).to_string())
print(R.pivot(index='cls', columns='feat', values='pearson_raw').round(2).to_string())
