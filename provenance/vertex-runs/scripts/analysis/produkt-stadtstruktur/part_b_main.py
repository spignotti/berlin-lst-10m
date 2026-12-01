# reads the 2025 test year; reported once, never used for a decision
# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Part B1/B2/B4: season-mean anomaly, sub-pixel variability and hotspots of the 10 m product (L4 seed 2, block1000-masked) by Proposal-B class.
Read-only inputs: ~/vertex-runs/final/products/block1000-masked/l4/<year>/overpass/*.lst10m.tif ; Stadtstruktur v1 100 m shares (vintage 2024, carried forward to 2025 and 2026).
Run: $BLST_OLD_REPO/.venv/bin/python part_b_main.py <ss_dir>"""
import sys, glob, json, os
import numpy as np, pandas as pd, rasterio
from berlin_lst_downscaling.data.eda.rules import PROPOSAL_B, group_label
SS = sys.argv[1]; OUT = os.path.dirname(os.path.abspath(__file__))
P = os.path.expanduser('~/vertex-runs/final/products/block1000-masked/l4')
H, W = 3884, 4699; NR, NC = H // 10, W // 10   # 388, 469 full 100 m cells; edge strip (4 rows, 9 cols) is cropped
MIN_COUNT = 3          # overpasses per pixel for season mean
ORIGIN = (369190.0, 5838410.0)
# ---- class weights per 100 m cell (vintage 2024)
sh = pd.read_parquet(f'{SS}/100m/2024/shares.parquet'); ce = pd.read_parquet(f'{SS}/100m/2024/cells.parquet')
inside = set(ce.loc[ce.inside_aoi.astype(bool), 'cell_id'].astype(str)); sh = sh[sh.cell_id.astype(str).isin(inside)].copy()
sh['cls'] = sh.typ.map(lambda t: PROPOSAL_B[int(t)])
ar = sh.groupby(['row', 'col', 'cls']).area_m2.sum().reset_index()
CL = sorted(ar.cls.unique()); K = len(CL); ci = {c: i for i, c in enumerate(CL)}
Wt = np.zeros((NR, NC, K), np.float32)
ar = ar[(ar.row < NR) & (ar.col < NC)]
Wt[ar.row.values, ar.col.values, ar.cls.map(ci).values] = ar.area_m2.values
tot = Wt.sum(-1, keepdims=True); Wn = np.divide(Wt, tot, out=np.zeros_like(Wt), where=tot > 0)   # shares of the classified area of the cell
print('cells with class:', int((tot[..., 0] > 0).sum()), 'of', NR * NC, '; classes', K)
def cells(a):  # (3884,4699)->(388,469,100)
    return a[:NR * 10, :NC * 10].reshape(NR, 10, NC, 10).transpose(0, 2, 1, 3).reshape(NR, NC, 100)
def read(p):
    with rasterio.open(p) as r:
        assert r.crs.to_epsg() == 25833 and r.transform.a == 10 and r.transform.e == -10 and (r.transform.c, r.transform.f) == ORIGIN and r.shape == (H, W) and np.isnan(r.nodata)
        return r.read(1)
def per_class(cellsum, cellcnt, cellsq=None):
    """class mean (and total SD) of pixel values; weights = class share of the cell"""
    n = np.tensordot(Wn * cellcnt[..., None], np.ones(1), 0)[..., 0] if False else None
    cnt = (Wn * cellcnt[..., None]).sum((0, 1)); s = (Wn * cellsum[..., None]).sum((0, 1))
    mean = s / cnt; out = {'mean': mean, 'n_px_eff': cnt}
    if cellsq is not None:
        out['sd'] = np.sqrt(np.maximum((Wn * cellsq[..., None]).sum((0, 1)) / cnt - mean ** 2, 0))
    return out

def run(year, min_valid=0, min_count=MIN_COUNT, write=False, tag=''):
    fs = sorted(glob.glob(f'{P}/{year}/overpass/*.lst10m.tif'))
    info = []; S = np.zeros((H, W), np.float64); N = np.zeros((H, W), np.int16)
    per_ov_class = []; sd_sum = np.zeros((NR, NC)); sd_n = np.zeros((NR, NC), np.int16)
    for f in fs:
        a = read(f); v = np.isfinite(a); nv = int(v.sum())
        info.append((os.path.basename(f).split('.')[0], nv, float(np.nanmean(a)) if nv else np.nan))
        if nv < min_valid or nv == 0: continue
        an = a - np.nanmean(a)                                # anomaly: pixel minus overpass mean of valid pixels (K)
        S[v] += an[v]; N[v] += 1
        c = cells(an); cv = np.isfinite(c); cnt = cv.sum(-1)
        cs = np.where(cv, c, 0).sum(-1)
        per_ov_class.append(per_class(cs, cnt)['mean'])
        full = cnt == 100                                      # B2: only complete cells (100 valid px)
        cc = cells(a); sd = np.where(full, cc.std(-1), np.nan)
        m = np.isfinite(sd); sd_sum[m] += sd[m]; sd_n[m] += 1
    S = np.where(N >= min_count, S / np.maximum(N, 1), np.nan).astype(np.float32); Nn = N
    sv = np.isfinite(S); c = cells(S); cv = np.isfinite(c); cnt = cv.sum(-1); cs = np.where(cv, c, 0).sum(-1); cq = np.where(cv, c, 0).__pow__(2).sum(-1)
    B1 = per_class(cs, cnt, cq)
    # between-cell part and across-overpass SD of class mean
    po = np.array(per_ov_class)
    res = dict(year=year, n_overpass_listed=len(fs), n_overpass_used=len(po), min_valid_px=min_valid, min_count=min_count,
               season_valid_px=int(sv.sum()), season_mean_all=float(np.nanmean(S)), season_sd_all=float(np.nanstd(S)),
               overpass_valid_px={n: v for n, v, _ in info}, B1={k: dict(mean=float(B1['mean'][i]), sd_px=float(B1['sd'][i]), n_px_eff=float(B1['n_px_eff'][i]), sd_across_overpass_of_class_mean=float(np.nanstd(po[:, i], ddof=1))) for i, k in enumerate(CL)})
    # B2
    has = sd_n > 0; msd = np.where(has, sd_sum / np.maximum(sd_n, 1), np.nan)
    cnt2 = (Wn * has[..., None]).sum((0, 1)); s2 = (Wn * np.where(has, msd, 0)[..., None]).sum((0, 1)); s22 = (Wn * np.where(has, msd, 0)[..., None] ** 2).sum((0, 1))
    res['B2'] = {k: dict(mean_cell_sd=float(s2[i] / cnt2[i]), sd_across_cells=float(np.sqrt(max(s22[i] / cnt2[i] - (s2[i] / cnt2[i]) ** 2, 0))), n_cells_eff=float(cnt2[i])) for i, k in enumerate(CL)}
    res['B2_all'] = dict(n_cells=int(has.sum()), mean_cell_sd=float(np.nanmean(msd)), median_cell_sd=float(np.nanmedian(msd)), mean_overpasses_per_cell=float(sd_n[has].mean()))
    if year == 2025 and not tag:
        thr = float(np.nanpercentile(S, 95)); hot = (np.isfinite(S) & (S >= thr))
        hc = cells(hot).sum(-1); area_hot = (Wn * hc[..., None]).sum((0, 1)) * 100.0       # m2
        area_valid = (Wn * cnt[..., None]).sum((0, 1)) * 100.0
        unclass_hot = float(hc[tot[..., 0] == 0].sum() * 100.0)
        res['B4'] = dict(threshold_k=thr, n_hot_px=int(hot.sum()), hot_area_km2_total=float(hot.sum() * 100 / 1e6), hot_area_unclassified_km2=unclass_hot / 1e6,
                         classes={k: dict(hot_area_km2=float(area_hot[i] / 1e6), share_of_hot=float(area_hot[i] / area_hot.sum()), valid_area_km2=float(area_valid[i] / 1e6),
                                          share_of_valid=float(area_valid[i] / area_valid.sum()), ratio=float((area_hot[i] / area_hot.sum()) / (area_valid[i] / area_valid.sum())),
                                          frac_of_class_hot=float(area_hot[i] / area_valid[i])) for i, k in enumerate(CL)})
    if write:
        prof = dict(driver='GTiff', height=H, width=W, count=1, dtype='float32', crs='EPSG:25833', transform=rasterio.Affine(10, 0, ORIGIN[0], 0, -10, ORIGIN[1]), nodata=np.nan, compress='deflate', tiled=True, blockxsize=512, blockysize=512)
        with rasterio.open(f'{OUT}/season_anomaly_{year}.tif', 'w', **prof) as d:
            d.write(S, 1); d.update_tags(desc=f'L4 seed2 block1000-masked: season-mean LST anomaly (K) {year}; pixel minus overpass mean, min {min_count} overpasses, {len(po)} overpasses')
        prof.update(dtype='uint8', nodata=0)
        with rasterio.open(f'{OUT}/season_count_{year}.tif', 'w', **prof) as d: d.write(Nn.astype(np.uint8), 1)
    return res

R = {'classes': CL, 'weights': 'class share of the classified area of the 100 m cell, Stadtstruktur vintage 2024 (carried forward to 2025/2026)'}
for y in (2025, 2026):
    R[str(y)] = run(y, write=True)
    print(y, R[str(y)]['n_overpass_used'], R[str(y)]['season_valid_px'], R[str(y)]['season_mean_all'])
# sensitivities (2025 and 2026): overpasses with >=4.5 Mpx valid; and min_count 1
for y in (2025, 2026):
    R[f'sens_bigoverpass_{y}'] = run(y, min_valid=4_500_000, tag='s1'); R[f'sens_count1_{y}'] = run(y, min_count=1, tag='s2')
json.dump(R, open(f'{OUT}/result_b_main.json', 'w'), indent=1)
d = pd.DataFrame({k: [R['2025']['B1'][k]['mean'], R['2025']['B1'][k]['sd_px'], R['2026']['B1'][k]['mean'], R['2025']['B2'][k]['mean_cell_sd'], R['2026']['B2'][k]['mean_cell_sd'], R['2025']['B4']['classes'][k]['ratio']] for k in CL}, index=['m25', 'sd25', 'm26', 'cellsd25', 'cellsd26', 'hot_ratio']).T
print(d.round(2).to_string()); print(R['2025']['B2_all'], R['2025']['B4']['threshold_k'])
