"""Positions, check blocks of 4 x 4 positions and their fixed assignment to folds."""

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from blst import grid

if TYPE_CHECKING:
    from blst.settings import Settings

NO_FOLD = -1  # a block without any training patch: never trained, unseen for every run


def positions(cfg: "Settings") -> pd.DataFrame:
    """Every position inside the area: upper-left cell on multiples of patches.cells."""
    n = cfg.patches.cells
    r0, c0 = grid.offset(cfg, 100)
    h, w = grid.shape(cfg, 100)
    rows = np.arange(math.ceil(r0 / n) * n, r0 + h - n + 1, n)
    cols = np.arange(math.ceil(c0 / n) * n, c0 + w - n + 1, n)
    if not len(rows) or not len(cols):
        raise ValueError("the area holds no patch position")
    row, col = (a.ravel() for a in np.meshgrid(rows, cols, indexing="ij"))
    span = n * cfg.patches.block_positions
    return pd.DataFrame(
        {"row": row, "col": col, "block_row": row // span, "block_col": col // span}
    )


def assign(cfg: "Settings", table: pd.DataFrame, train_patches: pd.Series) -> pd.Series:
    """Fold of each position, without a random draw (old model/spatial_holdout.partition_blocks).

    Blocks with at least one training patch are sorted by their number of training patches
    (descending, then block row and column); each goes to the fold with the fewest training
    patches so far, ties to the lowest fold. Positions of other blocks get NO_FOLD.
    """
    blocks = list(zip(table.block_row, table.block_col, strict=True))
    per_block: dict[tuple[int, int], int] = {}
    for block, n in zip(blocks, train_patches.to_numpy(), strict=True):
        per_block[block] = per_block.get(block, 0) + int(n)
    trained = {b: n for b, n in per_block.items() if n > 0}
    folds = cfg.patches.folds
    if len(trained) < folds:
        raise ValueError(f"{len(trained)} blocks with training patches cannot fill {folds} folds")
    load = [0] * folds
    fold_of: dict[tuple[int, int], int] = {}
    for block in sorted(trained, key=lambda b: (-trained[b], b[0], b[1])):
        fold = min(range(folds), key=lambda k: (load[k], k))
        load[fold] += trained[block]
        fold_of[block] = fold
    return pd.Series([fold_of.get(b, NO_FOLD) for b in blocks], index=table.index, name="fold")


def held_out(positions_table: pd.DataFrame, fold: int | None) -> set[tuple[int, int]]:
    """Check blocks a run must not train on: its fold and blocks without a fold."""
    if fold is None:
        return set()
    mask = positions_table.fold.isin([fold, NO_FOLD])
    return set(zip(positions_table.block_row[mask], positions_table.block_col[mask], strict=True))
