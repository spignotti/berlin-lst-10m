"""3.8 Positions, folds, valid cells, sums: stage outputs -> valid/, patches/."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio

from blst import grid, report
from blst.narrate import step
from blst.patches import folds
from blst.patches.index import NAMES, index_overpass, min_cells
from blst.paths import INDEX_COLUMNS, POSITION_COLUMNS

if TYPE_CHECKING:
    from blst.settings import Settings


def run(cfg: "Settings", force: bool = False) -> None:
    """Valid raster per overpass, positions with check block and fold, the patch index."""
    p = cfg.paths
    if report.done(cfg, "patches", force):
        return
    overpasses = pd.read_parquet(p.overpasses)
    if overpasses.empty:
        raise ValueError(f"{p.overpasses} lists no overpass")
    table = folds.positions(cfg)
    rows, lost = [], 0
    for op, year in overpasses[["overpass", "year"]].itertuples(index=False):
        valid, op_rows, op_lost = index_overpass(cfg, op, table)
        _write_valid(cfg, op, valid)
        rows += [{**r, "year": int(year)} for r in op_rows]
        lost += op_lost
        step(f"patches: {op} {int(valid.sum())} valid cells, {len(op_rows)} positions with cells")
    index = pd.DataFrame(rows)
    if index.empty:
        raise ValueError("no position has a valid cell in any overpass")
    sums = [f"{k}_{n}" for n in NAMES for k in ("sum", "sumsq")]
    index = index[[*INDEX_COLUMNS, *sums]]
    patch = index.valid_cells >= min_cells(cfg)
    train = patch & index.year.isin(cfg.stages.comparison.train_years)
    per_position = index[train].groupby(["row", "col"]).size()
    counts = per_position.reindex(pd.MultiIndex.from_frame(table[["row", "col"]]), fill_value=0)
    if cfg.models:  # fetched models, nothing is trained or checked: no folds
        table["fold"] = folds.NO_FOLD
    else:
        table["fold"] = folds.assign(cfg, table, counts.reset_index(drop=True))
    p.positions.parent.mkdir(parents=True, exist_ok=True)
    table[list(POSITION_COLUMNS)].to_parquet(p.positions, index=False)
    index.to_parquet(p.patch_index, index=False)
    report.write(cfg, "patches", _counts(cfg, overpasses, table, index, lost))


def _write_valid(cfg: "Settings", overpass: str, valid: np.ndarray) -> None:
    box = grid.geobox(cfg, cfg.grid.cell_m)
    path = cfg.paths.valid(overpass)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", width=box.shape[1], height=box.shape[0], count=1)
    profile |= dict(dtype="uint8", crs=cfg.grid.crs, transform=box.affine, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(valid[None])


def _counts(cfg: "Settings", overpasses, table, index, lost: int) -> dict:
    """The numbers the thesis quotes, from the overpasses to the patches per fold."""
    patch = index.valid_cells >= min_cells(cfg)
    patches = index[patch].merge(table, on=["row", "col"])
    roles = {}
    for stage, years in cfg.stages.model_dump().items():
        roles[stage] = {
            role.removesuffix("_years"): int(patches.year.isin(ys).sum())
            for role, ys in years.items()
        }
    train = patches[patches.year.isin(cfg.stages.comparison.train_years)]
    fold_ids = sorted(table.fold.unique())
    return {
        "overpasses": len(overpasses),
        "positions": len(table),
        "positions_without_fold": int((table.fold == folds.NO_FOLD).sum()),
        "excluded_empty_block": lost,
        "patches": int(patch.sum()),
        "patches_per_year": patches.groupby("year").size().astype(int).to_dict(),
        "patches_per_stage_and_role": roles,
        "patches_at_share": {
            s: int((index.valid_cells >= min_cells(cfg, s)).sum()) for s in cfg.patches.count_shares
        },
        "blocks_per_fold": {
            int(k): len(table[table.fold == k][["block_row", "block_col"]].drop_duplicates())
            for k in fold_ids
        },
        "positions_per_fold": {int(k): int((table.fold == k).sum()) for k in fold_ids},
        "training_patches_per_fold": {int(k): int((train.fold == k).sum()) for k in fold_ids},
        "patches_per_fold": {int(k): int((patches.fold == k).sum()) for k in fold_ids},
    }
