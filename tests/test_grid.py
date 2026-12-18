import numpy as np

from blst import grid
from blst.settings import load


def test_grids_nest():
    for files in (["config/full.yaml"], ["config/demo.yaml"]):
        cfg = load(files)
        fine, cell, block = (grid.geobox(cfg, r) for r in (10, 100, 1000))
        assert fine.shape == (cell.shape[0] * 10, cell.shape[1] * 10)
        assert cell.shape == (block.shape[0] * 10, block.shape[1] * 10)
        assert fine.extent.boundingbox == cell.extent.boundingbox == block.extent.boundingbox
        row, col = grid.offset(cfg, 100)
        assert grid.offset(cfg, 10) == (row * 10, col * 10)
        assert row % 10 == col % 10 == 0  # the area starts on a 1 km block


def test_block_mean_exact():
    a = np.arange(400, dtype=np.float64).reshape(20, 20)
    assert grid.block_mean(a, 10)[1, 0] == a[10:20, 0:10].mean()
    a[0, 0] = np.nan
    assert np.isnan(grid.block_mean(a, 10)[0, 0])
    assert grid.block_mean(a, 10, skipna=True)[0, 0] == np.nanmean(a[:10, :10])
    assert np.isnan(grid.block_mean(np.full((10, 10), np.nan), 10, skipna=True)[0, 0])


def test_even_slope_of_a_plane_and_of_noise():
    r, c = np.mgrid[0:10, 0:10] - 4.5
    noise = np.random.default_rng(0).normal(size=(200, 10, 10))
    noise -= noise.mean((1, 2), keepdims=True)
    plane, whole = grid.even_slope(np.stack([0.3 * r - 0.1 * c]))
    assert np.allclose(plane, whole)
    plane, whole = grid.even_slope(noise)
    assert plane.sum() / whole.sum() < 0.05
