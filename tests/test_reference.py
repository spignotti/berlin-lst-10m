import dataclasses

import numpy as np
import pandas as pd
import pytest
import yaml
from synthetic import make_tree

from blst import consistency, grid, inputs, patches, reference
from blst.patches import dataset, folds
from blst.reference import forest, tsharp
from blst.settings import load


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("tree")
    override = root / "test.yaml"
    override.write_text(yaml.safe_dump({"data": str(root / "data")}))
    cfg = load(["config/demo.yaml", override])
    make_tree(cfg, per_year=2)
    patches.run(cfg)
    return cfg


def _whole_area(cfg, overpass, ndvi=None):
    """TsHARP at 100 m on the whole area, the window, and the coarse input per cell."""
    (r0, c0), shape = grid.offset(cfg, 100), grid.shape(cfg, 100)
    w = inputs.compose(cfg, overpass, r0, c0, shape, ["ndvi"])
    if ndvi is not None:
        w = dataclasses.replace(w, channels=ndvi[None])
    pred = tsharp.method(cfg, "tsharp").predict(lambda: iter([(overpass, r0, c0, w)]))[0]
    coarse = np.kron(inputs.coarse_blocks(cfg, overpass)[0], np.ones((10, 10)))
    return pred, w, coarse


def test_tsharp_preserves_the_block_mean(cfg):
    op = pd.read_parquet(cfg.paths.overpasses).overpass.iloc[1]  # the one with a cloud hole
    pred, w, coarse = _whole_area(cfg, op)
    blocks = grid.block_mean(np.where(w.valid, pred, np.nan), 10, skipna=True)
    has = grid.block_count(w.valid, 10) > 0
    assert np.allclose(blocks[has], grid.block_mean(coarse, 10)[has], atol=1e-3)
    assert np.abs(pred - coarse)[w.valid].mean() > 0.1  # and it does sharpen


def test_tsharp_returns_the_coarse_value_where_ndvi_is_constant(cfg, monkeypatch):
    op = pd.read_parquet(cfg.paths.overpasses).overpass.iloc[0]
    h, w = grid.shape(cfg, 1000)
    per_block = 0.1 + 0.07 * (np.add.outer(np.arange(h), np.arange(w)) % 9)  # varies by block
    ndvi = np.kron(per_block, np.ones((100, 100))).astype(np.float32)
    monkeypatch.setattr(tsharp, "_ndvi", lambda cfg, overpass: ndvi)
    pred, window, coarse = _whole_area(cfg, op, ndvi)
    assert np.allclose(pred[window.valid], coarse[window.valid], atol=1e-3)


def test_forest_never_sees_a_cell_of_a_held_out_position(cfg):
    n = cfg.patches.cells
    positions = pd.read_parquet(cfg.paths.positions)
    for k in range(cfg.patches.folds):
        cells = forest.sample(cfg, forest.network_run(cfg, f"forest-l1-fold{k}"))
        assert len(cells) == cfg.reference.forest.cells
        at = cells.assign(row=cells.row // n * n, col=cells.col // n * n)
        fold = at.merge(positions, on=["row", "col"], how="left").fold
        assert fold.notna().all() and not fold.isin([k, folds.NO_FOLD]).any()


def test_correction_draws_the_block_means_to_the_coarse_values():
    rng = np.random.default_rng(0)
    valid = rng.random((60, 60)) > 0.1
    cells = np.where(valid, 300 + rng.normal(size=(60, 60)), np.nan)
    blocks = 300 + rng.normal(size=(6, 6))
    before, after = (
        np.abs(blocks - grid.block_mean(np.where(valid, v, np.nan), 10, skipna=True)).mean()
        for v in (cells, consistency.match(cells, valid, blocks, 10))
    )
    assert after < 0.2 * before
    # The 100 m cells of the corrected 10 m field are the corrected 100 m cells.
    field = np.kron(cells, np.ones((10, 10)))
    at_10m = grid.block_mean(consistency.match(field, valid, blocks, 3), 10)
    assert np.allclose(at_10m[valid], consistency.match(cells, valid, blocks, 3)[valid], atol=1e-3)


def test_every_reference_method_writes_the_valid_cells_of_the_patches(cfg):
    year = cfg.stages.comparison.check_years[0]
    for name in ("coarse", "tsharp"):
        reference.run(cfg, name, year)
    tables = [pd.read_parquet(cfg.paths.predictions(n, year)) for n in ("coarse", "tsharp")]
    table = dataset.patches(cfg, [year])
    assert len(tables[0]) == table[table.fold != folds.NO_FOLD].valid_cells.sum()
    assert tables[0][["overpass", "row", "col", "lst"]].equals(
        tables[1][["overpass", "row", "col", "lst"]]
    )
