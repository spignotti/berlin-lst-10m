# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Supplement to part_a.py: unique 100 m cells (row,col) per class that have at least one training observation (class touches the cell; and class dominant), train scenes 2017-2023."""
import sys, glob, json, pandas as pd
from berlin_lst_downscaling.data.eda.rules import PROPOSAL_B, scene_vintage
OBS, SS = sys.argv[1], sys.argv[2]; OUT = __file__.rsplit('/', 1)[0]
fr = []
for v in range(2020, 2025):
    sh = pd.read_parquet(f'{SS}/100m/{v}/shares.parquet'); ce = pd.read_parquet(f'{SS}/100m/{v}/cells.parquet')
    k = sh[sh.cell_id.astype(str).isin(set(ce.loc[ce.inside_aoi.astype(bool), 'cell_id'].astype(str)))].copy(); k['vintage'] = v; fr.append(k)
sh = pd.concat(fr); sh['cls'] = sh.typ.map(lambda t: PROPOSAL_B[int(t)])
ar = sh.groupby(['vintage', 'row', 'col', 'cls']).area_m2.sum().reset_index().sort_values('area_m2', ascending=False)
dom = ar.drop_duplicates(['vintage', 'row', 'col'])
o = pd.concat([pd.read_parquet(f, columns=['year', 'split', 'row', 'col']) for f in glob.glob(f'{OBS}/*.parquet')]); o = o[o.split == 'train']
o['vintage'] = o.year.map(lambda y: scene_vintage(int(y))); u = o.drop_duplicates(['vintage', 'row', 'col'])
t = u.merge(ar, on=['vintage', 'row', 'col']); d = u.merge(dom, on=['vintage', 'row', 'col'])
out = dict(touch=t.drop_duplicates(['row', 'col', 'cls']).groupby('cls').size().to_dict(), dominant=d.drop_duplicates(['row', 'col', 'cls']).groupby('cls').size().to_dict(),
           all_unique_cells=int(o.drop_duplicates(['row', 'col']).shape[0]))
json.dump(out, open(f'{OUT}/cells_per_class.json', 'w'), indent=1); print(out['all_unique_cells'], out['touch']['forest'], out['dominant']['forest'])
