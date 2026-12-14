"""fold_geometry: what the block size of the spatial folds means on the patch positions.

Question
    How many blocks, how even the folds, and how far held-out cells lie from trained area,
    for blocks of 3, 4, 5 and 6 patch positions (4.8, 6.4, 8.0, 9.6 km)? Also: what a buffer
    of one position around held-out blocks would cost in training positions.

A count of geometry only. No criterion: the block size is set by the author, this count
shows what each size means. No Landsat value and no model error is read.

Data
    The positions of the patches stage (patches/positions.parquet) that hold at least one
    patch in patches/index.parquet, with their number of training patches (comparison
    training years). Folds per size: the pipeline's own assignment (blst.patches.folds.assign);
    at the configured size it must equal the stored folds. Distance to trained area and its
    classes: the evaluation's own functions (blst.evaluate.spatial), classes from
    evaluate.distance_classes_m. Positions in a block without a training patch belong to no
    fold and are left out, as in the evaluation.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402

from blst.evaluate.spatial import class_labels, distance_class, distance_to_trained  # noqa: E402
from blst.patches import folds  # noqa: E402
from blst.patches.index import min_cells  # noqa: E402

SIZES = (3, 4, 5, 6)  # positions per block side


def positions_with_patches(cfg) -> pd.DataFrame:
    """Positions with at least one patch; stored fold and training patches per position."""
    positions = pd.read_parquet(cfg.paths.positions)
    index = pd.read_parquet(cfg.paths.patch_index)
    patch = index[index.valid_cells >= min_cells(cfg)]
    key = pd.MultiIndex.from_frame(positions[["row", "col"]])
    train = patch[patch.year.isin(cfg.stages.comparison.train_years)]
    positions["train"] = train.groupby(["row", "col"]).size().reindex(key, fill_value=0).to_numpy()
    positions["patches"] = (
        patch.groupby(["row", "col"]).size().reindex(key, fill_value=0).to_numpy()
    )
    return positions


def one_size(cfg, positions: pd.DataFrame, k: int) -> dict:
    n, edges = cfg.patches.cells, cfg.evaluate.distance_classes_m
    span = n * k
    table = positions.assign(block_row=positions.row // span, block_col=positions.col // span)
    table["fold"] = folds.assign(cfg, table, table.train)
    if k == cfg.patches.block_positions:
        assert (table.fold == positions.fold).all(), "assignment differs from positions.parquet"
    used = table[(table.patches > 0) & (table.fold != folds.NO_FOLD)].reset_index(drop=True)
    dist = distance_to_trained(used[["row", "col", "fold", "train"]], n, cfg.grid.cell_m)
    labels = class_labels(edges)
    counts, far, per_fold, buffer = np.zeros(len(labels)), [], [], []
    slots = {
        (r // n, c // n): f for r, c, f in used[["row", "col", "fold"]].itertuples(index=False)
    }
    for f in range(cfg.patches.folds):
        held = used[used.fold == f]
        rows = np.concatenate([np.repeat(np.arange(r, r + n), n) for r in held.row])
        cols = np.concatenate([np.tile(np.arange(c, c + n), n) for c in held.col])
        c = np.bincount(distance_class(dist[rows, cols], edges), minlength=len(labels))
        counts += c
        far.append(round(float(c[-1] / c.sum()), 3))
        trained = [p for p, g in slots.items() if g != f]
        near = [
            p
            for p in trained
            if any(slots.get((p[0] + a, p[1] + b)) == f for a in (-1, 0, 1) for b in (-1, 0, 1))
        ]
        per_fold.append(len(held))
        buffer.append(round(len(near) / len(trained), 3))
    blocks = used.groupby(["block_row", "block_col"])
    return {
        "block_km": span * cfg.grid.cell_m / 1000,
        "blocks": blocks.ngroups,
        "complete_blocks": int((blocks.size() == k * k).sum()),
        "blocks_per_fold": [int(blocks.fold.first().eq(f).sum()) for f in range(cfg.patches.folds)],
        "positions_per_fold": per_fold,
        "positions_without_fold": int(((table.patches > 0) & (table.fold == folds.NO_FOLD)).sum()),
        "held_out_cells_by_distance": dict(
            zip(labels, np.round(counts / counts.sum(), 3), strict=True)
        ),
        "share_of_last_class_per_fold": far,
        "training_positions_next_to_held_out_block_per_fold": buffer,
    }


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    positions = positions_with_patches(cfg)
    out = {
        "positions": len(positions),
        "positions_with_a_patch": int((positions.patches > 0).sum()),
        "folds": cfg.patches.folds,
        "distance_classes_m": cfg.evaluate.distance_classes_m,
        "sizes": [one_size(cfg, positions, k) for k in SIZES],
    }
    _tree.write_result(out_dir, out)


if __name__ == "__main__":
    main()
