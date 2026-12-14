"""Valid cells and per-channel sums per overpass and position."""

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from blst import grid, inputs
from blst.channels import CHANNELS, transform

if TYPE_CHECKING:
    from blst.settings import Settings

NAMES = [c.name for c in CHANNELS]


def min_cells(cfg: "Settings", share: float | None = None) -> int:
    """Valid cells a patch needs at a share (default patches.min_valid_share): 244 of 256."""
    share = cfg.patches.min_valid_share if share is None else share
    return math.ceil(share * cfg.patches.cells**2 - 1e-9)


def empty_block(cfg: "Settings", overpass: str, row: int, col: int) -> bool:
    """Whether a window touches a 1 km block without any valid Landsat cell (no coarse input)."""
    _, counts = inputs.coarse_blocks(cfg, overpass)
    b0r, b0c = grid.offset(cfg, 1000)
    n = cfg.patches.cells
    rows = np.arange(row // 10, (row + n - 1) // 10 + 1) - b0r
    cols = np.arange(col // 10, (col + n - 1) // 10 + 1) - b0c
    return bool((counts[np.ix_(rows, cols)] == 0).any())


def index_overpass(
    cfg: "Settings", overpass: str, positions: pd.DataFrame
) -> tuple[np.ndarray, list[dict], int]:
    """Valid raster of the area, index rows of the positions, positions lost to an empty block.

    The area is composed in strips of patches.cells rows on the global lattice, so every
    position lies whole inside one strip and is read exactly as compose reads it.
    """
    n = cfg.patches.cells
    r0, c0 = grid.offset(cfg, 100)
    h, w = grid.shape(cfg, 100)
    valid = np.zeros((h, w), np.uint8)
    rows, lost = [], 0
    starts = [r0, *range((r0 // n + 1) * n, r0 + h, n)]
    for top, bottom in zip(starts, [*starts[1:], r0 + h], strict=True):
        window = inputs.compose(cfg, overpass, top, c0, (bottom - top, w), NAMES)
        valid[top - r0 : bottom - r0] = window.valid
        for row, col in positions.loc[positions.row == top, ["row", "col"]].itertuples(index=False):
            if empty_block(cfg, overpass, row, col):
                lost += 1
                continue
            cells = window.valid[:, col - c0 : col - c0 + n]
            if cells.any():
                pixels = window.channels[:, :, (col - c0) * 10 : (col - c0 + n) * 10]
                rows.append(_row(overpass, row, col, cells, pixels))
    return valid, rows, lost


def _row(overpass: str, row: int, col: int, cells: np.ndarray, pixels: np.ndarray) -> dict:
    """Counts and per-channel sums over the valid pixels of the valid cells."""
    mask = np.kron(cells, np.ones((10, 10), bool))
    out = {"overpass": overpass, "row": row, "col": col}
    out |= {"valid_cells": int(cells.sum()), "pixels": int(mask.sum())}
    for name, plane in zip(NAMES, pixels, strict=True):
        values = transform(name, plane[mask].astype(np.float64))
        out[f"sum_{name}"] = values.sum()
        out[f"sumsq_{name}"] = (values**2).sum()
    return out
