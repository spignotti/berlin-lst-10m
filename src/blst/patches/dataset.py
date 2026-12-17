"""Training windows of a run, composed through blst.inputs."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from blst import grid, inputs
from blst.channels import channels
from blst.patches import folds, scaler
from blst.patches.index import empty_block, min_cells

if TYPE_CHECKING:
    from blst.settings import Run, Settings


def patches(cfg: "Settings", years: list[int]) -> pd.DataFrame:
    """Patches of the years at every position: overpass, year, row, col, valid_cells, fold."""
    index = pd.read_parquet(
        cfg.paths.patch_index, columns=["overpass", "year", "row", "col", "valid_cells"]
    )
    positions = pd.read_parquet(cfg.paths.positions)
    rows = index[index.year.isin(years) & (index.valid_cells >= min_cells(cfg))]
    return rows.merge(positions, on=["row", "col"]).sort_values(["overpass", "row", "col"])


def training(cfg: "Settings", run: "Run") -> pd.DataFrame:
    """Patches of the training years outside the blocks the run holds out."""
    table = patches(cfg, getattr(cfg.stages, run.stage).train_years)
    held = folds.held_out(pd.read_parquet(cfg.paths.positions), run.fold)
    inside = [(r, c) not in held for r, c in zip(table.block_row, table.block_col, strict=True)]
    return table[inside].reset_index(drop=True)


def checking(cfg: "Settings", run: "Run") -> pd.DataFrame:
    """Patches of the check years at all positions, with known = trained-on area of the run."""
    table = patches(cfg, getattr(cfg.stages, run.stage).check_years)
    held = folds.held_out(pd.read_parquet(cfg.paths.positions), run.fold)
    known = [(r, c) not in held for r, c in zip(table.block_row, table.block_col, strict=True)]
    return table.assign(known=known).reset_index(drop=True)


def patch_cells(
    cfg: "Settings", overpass: str, patches: pd.DataFrame, valid: np.ndarray, pred: np.ndarray
) -> pd.DataFrame:
    """overpass, row, col, lst, pred of the patches' valid cells (valid, pred: 100 m, area)."""
    n, (r0, c0) = cfg.patches.cells, grid.offset(cfg, 100)
    inside = np.zeros(valid.shape, bool)
    for row, col in patches[["row", "col"]].itertuples(index=False):
        inside[row - r0 : row - r0 + n, col - c0 : col - c0 + n] = True
    r, c = np.nonzero(inside & valid)
    lst = inputs.landsat(cfg, overpass)[r, c]
    part = {"overpass": overpass, "row": r + r0, "col": c + c0, "lst": lst, "pred": pred[r, c]}
    return pd.DataFrame(part)


class Windows(Dataset):
    """Composed, scaled windows: (inputs, coarse K, target K, valid) as float32 tensors.

    shift: training windows move by a random whole number of cells in both directions
    (all offsets of the position lattice), kept only if the moved window lies in the area,
    touches no held-out block and no empty 1 km block, and has enough valid cells.
    """

    def __init__(
        self, cfg: "Settings", run: "Run", table: pd.DataFrame, norm: scaler.Scaler, shift: bool
    ):
        self.cfg, self.table, self.norm, self.shift = cfg, table, norm, shift
        self.names = channels(run.variant)
        self.smooth = run.training.smooth_coarse
        positions = pd.read_parquet(cfg.paths.positions)
        self.held = folds.held_out(positions, run.fold)
        self._valid: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, ...]:
        item = self.table.iloc[i]
        row, col = int(item.row), int(item.col)
        if self.shift:
            row, col = self.shifted(item.overpass, row, col)
        n = self.cfg.patches.cells
        w = inputs.compose(self.cfg, item.overpass, row, col, n, self.names, smooth=self.smooth)
        x = scaler.apply(self.norm, self.names, w.channels)
        target = np.nan_to_num(w.target, nan=0.0)
        return tuple(torch.from_numpy(a) for a in (x, w.coarse, target, w.valid.astype(np.float32)))

    def shifted(self, overpass: str, row: int, col: int) -> tuple[int, int]:
        """A random shift of the window, or the fixed window if the shifted one does not qualify."""
        n = self.cfg.patches.cells
        dy, dx = torch.randint(-(n // 2), n - n // 2, (2,)).tolist()
        r, c = row + dy, col + dx
        return (r, c) if self.allowed(overpass, r, c) else (row, col)

    def allowed(self, overpass: str, row: int, col: int) -> bool:
        """Whether a window may be used for training (area, held-out blocks, validity)."""
        n = self.cfg.patches.cells
        r0, c0 = grid.offset(self.cfg, 100)
        h, w = grid.shape(self.cfg, 100)
        if row < r0 or col < c0 or row + n > r0 + h or col + n > c0 + w:
            return False
        span = n * self.cfg.patches.block_positions
        blocks = {
            (br, bc)
            for br in range(row // span, (row + n - 1) // span + 1)
            for bc in range(col // span, (col + n - 1) // span + 1)
        }
        if blocks & self.held or empty_block(self.cfg, overpass, row, col):
            return False
        valid = self.valid(overpass)[row - r0 : row - r0 + n, col - c0 : col - c0 + n]
        return int(valid.sum()) >= min_cells(self.cfg)

    def valid(self, overpass: str) -> np.ndarray:
        if overpass not in self._valid:
            with rasterio.open(self.cfg.paths.valid(overpass)) as src:
                self._valid[overpass] = src.read(1)
        return self._valid[overpass]
