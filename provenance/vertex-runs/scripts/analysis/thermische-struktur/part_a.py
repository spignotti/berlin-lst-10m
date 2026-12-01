# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Part A: thermal structure by Proposal-B class, training scenes 2017-2023 (split == train), May-Sept.
Inputs (read-only copies): EDA v3 observations (gs://.../evaluation/eda/v3/observations), Stadtstruktur v1 100 m grid.
Run: $BLST_OLD_REPO/.venv/bin/python part_a.py <obs_dir> <ss_dir>"""
import sys, json, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from berlin_lst_downscaling.data.eda.rules import PROPOSAL_B, proposal_b_fingerprint, scene_vintage, group_label, group_role
OBS, SS = sys.argv[1], sys.argv[2]
OUT = __file__.rsplit('/', 1)[0]
assert proposal_b_fingerprint() == 'f05b67b68c59475c'
FEATS = ['imperviousness', 'ndvi', 'building_height_mean', 'svf', 'shadow_building', 'shadow_vegetation']
MIN_CELLS_SCENE_CLASS = 30   # effective cells (area/1e4) for a scene x class to enter the across-scene SD
DOM_MIN = 0.5                # share of cell area for "pure-ish" dominant assignment (sensitivity)

# --- shares -> class areas per vintage/cell
frames = []
for v in range(2020, 2025):
    sh = pd.read_parquet(f'{SS}/100m/{v}/shares.parquet'); ce = pd.read_parquet(f'{SS}/100m/{v}/cells.parquet')
    inside = set(ce.loc[ce.inside_aoi.astype(bool), 'cell_id'].astype(str))
    k = sh[sh.cell_id.astype(str).isin(inside)].copy(); k['vintage'] = v; frames.append(k)
sh = pd.concat(frames, ignore_index=True)
sh['cls'] = sh.typ.map(lambda t: PROPOSAL_B.get(int(t), f'unmapped_{int(t)}'))
ar = sh.groupby(['vintage', 'row', 'col', 'cls'], sort=False).area_m2.sum().reset_index()
print('unmapped classes:', sorted(set(ar.cls[ar.cls.str.startswith('unmapped')])))
# dominant class per cell
ar = ar.sort_values(['vintage', 'row', 'col', 'area_m2'], ascending=[True, True, True, False])
dom = ar.drop_duplicates(['vintage', 'row', 'col']).rename(columns={'cls': 'dom', 'area_m2': 'dom_area'})
# area per class in AOI (support)
cell_area_total = {v: float(ar[ar.vintage == v].area_m2.sum()) for v in range(2020, 2025)}
area_km2 = ar.groupby(['vintage', 'cls']).area_m2.sum().div(1e6).unstack(0)

# --- observations
cols = ['scene_id', 'year', 'month', 'split', 'cell_id', 'row', 'col', 'lst_k', 'lst_anomaly_k', *FEATS]
o = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(f'{OBS}/*.parquet'))], ignore_index=True)
print('rows all', len(o)); o = o[o.split == 'train'].copy()
print('train rows', len(o), 'scenes', o.scene_id.nunique(), 'years', o.year.min(), o.year.max(), 'months', sorted(o.month.unique()))
chk = o[['lst_anomaly_k', 'lst_k', *FEATS]].describe().T[['count', 'min', 'max']]
chk['null'] = o[['lst_anomaly_k', 'lst_k', *FEATS]].isna().sum(); print(chk)
print('dup scene x cell:', int(o.duplicated(['scene_id', 'cell_id']).sum()))
# independent check of anomaly: lst - scene mean of lst
m = o.groupby('scene_id').lst_k.transform('mean'); print('max |anomaly - (lst-scenemean)|', float((o.lst_anomaly_k - (o.lst_k - m)).abs().max()))
o['vintage'] = o.year.map(lambda y: scene_vintage(int(y))).astype(int)
o['shadow_total'] = o.shadow_building + o.shadow_vegetation
FE = FEATS + ['shadow_total']

# ===== A1/A2: area-weighted (observation_area, as EDA)
w = o.merge(ar, on=['vintage', 'row', 'col'], how='inner')
print('obs rows', len(o), '-> weighted rows', len(w), 'obs without class', len(o) - w.groupby(['scene_id', 'cell_id']).ngroups)
def wmean(g, c): return float(np.average(g[c], weights=g.area_m2))
res = {}
# reproduce EDA row
g = w[(w.cls == 'interwar_block_and_row') & (w.vintage == 2020)]
print('EDA check interwar 2020: n', len(g), 'mean', wmean(g, 'lst_anomaly_k'), '(EDA: 106899, 1.837217)')
for cls, g in w.groupby('cls'):
    W = g.area_m2.values
    mean = float(np.average(g.lst_anomaly_k, weights=W))
    tot_sd = float(np.sqrt(np.average((g.lst_anomaly_k - mean) ** 2, weights=W)))
    # per scene
    gs = g.assign(wx=g.area_m2 * g.lst_anomaly_k, wx2=g.area_m2 * g.lst_anomaly_k ** 2)
    s = gs.groupby('scene_id').agg(W=('area_m2', 'sum'), wx=('wx', 'sum'), wx2=('wx2', 'sum'), n=('area_m2', 'size'))
    s['mean'] = s.wx / s.W; s['var'] = (s.wx2 / s.W - s['mean'] ** 2).clip(lower=0); s['eff'] = s.W / 1e4
    ok = s[s.eff >= MIN_CELLS_SCENE_CLASS]
    within = float(np.sqrt(np.average(ok['var'], weights=ok.W))) if len(ok) else np.nan
    row = dict(cls=cls, label=group_label(cls) if not cls.startswith('unmapped') else cls, role=group_role(cls) if not cls.startswith('unmapped') else '',
               n_obs=int(g.drop_duplicates(['scene_id', 'cell_id']).shape[0]), eff_cells_obs=float(W.sum() / 1e4),
               n_unique_cells=int(g.drop_duplicates(['vintage', 'row', 'col']).shape[0]), eff_unique_cells=float(g.drop_duplicates(['vintage', 'row', 'col', 'cls']).area_m2.sum() / 1e4),
               anomaly_mean=mean, anomaly_sd_total=tot_sd,
               across_scene_sd=float(ok['mean'].std(ddof=1)) if len(ok) > 2 else np.nan, n_scenes_used=int(len(ok)),
               across_scene_min=float(ok['mean'].min()), across_scene_max=float(ok['mean'].max()),
               within_scene_class_sd=within, unweighted_scene_mean_of_means=float(ok['mean'].mean()))
    for f in FE: row['f_' + f] = wmean(g, f)
    res[cls] = row
A = pd.DataFrame(res).T
# area share (vintage 2020 and 2024) of AOI-covered area
for v in (2020, 2024):
    A[f'area_km2_{v}'] = [float(area_km2.loc[c, v]) for c in A.index]
    A[f'area_share_{v}'] = A[f'area_km2_{v}'] / (cell_area_total[v] / 1e6)
A = A.sort_values('anomaly_mean', ascending=False)

# second way: cell_area weighting (each cell once, mean anomaly over scenes) as in EDA
cm = o.groupby(['vintage', 'row', 'col']).lst_anomaly_k.mean().rename('a').reset_index().merge(ar, on=['vintage', 'row', 'col'])
A['anomaly_mean_cellweighted'] = [float(np.average(g.a, weights=g.area_m2)) for c, g in cm.groupby('cls') for _ in [0]] if False else pd.Series({c: float(np.average(g.a, weights=g.area_m2)) for c, g in cm.groupby('cls')})
# second way for mean: dominant class (unweighted)
od = o.merge(dom[['vintage', 'row', 'col', 'dom', 'dom_area']], on=['vintage', 'row', 'col'], how='left')
od['dom_share'] = od.dom_area / 1e4
A['anomaly_mean_dominant'] = od.groupby('dom').lst_anomaly_k.mean()
A['dominant_n_obs'] = od.groupby('dom').size()
A['dominant_median_share'] = od.groupby('dom').dom_share.median()
print(A[['anomaly_mean', 'anomaly_mean_cellweighted', 'anomaly_mean_dominant']].round(2))

# ===== A3: Spearman
def sp(x, y):
    if len(x) < 100: return np.nan
    return float(spearmanr(x, y)[0])
def pers(g, f):  # median of per-scene spearman, scenes with >=200 obs
    v = [sp(h.lst_anomaly_k.values, h[f].values) for _, h in g.groupby('scene_id') if len(h) >= 200]
    v = [x for x in v if np.isfinite(x)]
    return (float(np.median(v)) if v else np.nan, len(v))
SPR = {}
SPR['ALL'] = {f: dict(pooled=sp(od.lst_anomaly_k.values, od[f].values), per_scene_median=pers(od, f)[0], n_scenes=pers(od, f)[1], n=len(od)) for f in FE}
# hand check: pooled spearman via ranks
r1 = od.lst_anomaly_k.rank().values; r2 = od.imperviousness.rank().values
print('hand check spearman ALL imperv', float(np.corrcoef(r1, r2)[0, 1]), SPR['ALL']['imperviousness']['pooled'])
for cls, g in od.groupby('dom'):
    gp = g[g.dom_share >= DOM_MIN]
    SPR[cls] = {f: dict(pooled=sp(g.lst_anomaly_k.values, g[f].values), per_scene_median=pers(g, f)[0], n_scenes=pers(g, f)[1], n=len(g),
                        pooled_pure=sp(gp.lst_anomaly_k.values, gp[f].values), n_pure=len(gp)) for f in FE}
# ===== hot/cold: per scene q90 / q10 of anomaly (EDA rule), on train rows
q = o.groupby('scene_id').lst_anomaly_k
o['hot'] = o.lst_anomaly_k >= q.transform(lambda s: s.quantile(0.9)); o['cold'] = o.lst_anomaly_k <= q.transform(lambda s: s.quantile(0.1))
od['hot'] = o.hot.values; od['cold'] = o.cold.values
H = pd.DataFrame({'n_obs': od.groupby('dom').size(), 'n_hot': od.groupby('dom').hot.sum(), 'n_cold': od.groupby('dom').cold.sum()})
H['share_of_obs'] = H.n_obs / H.n_obs.sum(); H['share_of_hot'] = H.n_hot / H.n_hot.sum(); H['share_of_cold'] = H.n_cold / H.n_cold.sum()
H['hot_ratio'] = H.share_of_hot / H.share_of_obs; H['cold_ratio'] = H.share_of_cold / H.share_of_obs
H['hot_rate'] = H.n_hot / H.n_obs; H['cold_rate'] = H.n_cold / H.n_obs
# second way: pooled quantiles over all training anomalies
p90, p10 = o.lst_anomaly_k.quantile(.9), o.lst_anomaly_k.quantile(.1)
H['hot_rate_pooled_q'] = od[od.lst_anomaly_k >= p90].groupby('dom').size() / H.n_obs
H['cold_rate_pooled_q'] = od[od.lst_anomaly_k <= p10].groupby('dom').size() / H.n_obs
H = H.fillna(0).sort_values('share_of_hot', ascending=False)
print(H.round(3))
# class labels
for t in (A, H):
    pass
meta = dict(n_train_obs=int(len(o)), n_train_scenes=int(o.scene_id.nunique()), years=[int(o.year.min()), int(o.year.max())], months=[int(x) for x in sorted(o.month.unique())],
            min_cells_scene_class=MIN_CELLS_SCENE_CLASS, dom_min_share=DOM_MIN, proposal_b_fingerprint='f05b67b68c59475c',
            obs_without_class=int(len(o) - w.groupby(['scene_id', 'cell_id']).ngroups), cell_median_dominant_share=float(od.dom_share.median()),
            frac_cells_dom_ge_half=float((od.dom_share >= .5).mean()), pooled_q90_q10=[float(p90), float(p10)])
json.dump(dict(meta=meta, classes=json.loads(A.to_json(orient='index')), spearman=SPR, hotcold=json.loads(H.to_json(orient='index'))), open(f'{OUT}/result.json', 'w'), indent=1, default=float)
A.to_csv(f'{OUT}/a1_a2_classes.csv'); H.to_csv(f'{OUT}/a3_hotcold.csv')
pd.DataFrame({(c, f): v for c, d in SPR.items() for f, v in d.items()}).T.to_csv(f'{OUT}/a3_spearman.csv')
print('done')
