import pandas as pd
import pytest
import yaml
from synthetic import make_tree

from blst import patches
from blst.evaluate import predict
from blst.model import train
from blst.patches import dataset, folds, scaler
from blst.patches.index import min_cells
from blst.paths import CURVE_COLUMNS, INDEX_COLUMNS, POSITION_COLUMNS, PREDICTION_COLUMNS
from blst.settings import load

RUN = "development-l4-1-candidates"  # smooth coarse, shifted windows and ema all on


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("tree")
    override = root / "test.yaml"
    override.write_text(
        yaml.safe_dump(
            {
                "data": str(root / "data"),
                "static": {"horizon_directions": 4},
                "model": {"base_channels": 8},
                "training": {"epochs": 1, "warmup_epochs": 0},
            }
        )
    )
    cfg = load(["config/demo.yaml", override])
    make_tree(cfg, per_year=2)
    patches.run(cfg)
    return cfg


def test_chain_writes_the_files_of_paths(cfg):
    p = cfg.paths
    assert tuple(pd.read_parquet(p.positions).columns) == POSITION_COLUMNS
    assert tuple(pd.read_parquet(p.patch_index).columns[:6]) == INDEX_COLUMNS
    train.run(cfg, RUN)
    assert tuple(pd.read_csv(p.run(RUN) / "curve.csv").columns) == CURVE_COLUMNS
    assert (p.run(RUN) / "model_ema.ckpt").exists() and (p.run(RUN) / "config.yaml").exists()
    predict.run(cfg, RUN, 2024)
    table = pd.read_parquet(p.predictions(RUN, 2024))
    assert tuple(table.columns) == (*PREDICTION_COLUMNS, "pred_ema")
    assert len(table) and table.notna().all().all()


def test_shifted_windows_never_touch_a_held_out_block(cfg):
    run = cfg.runs[RUN]
    held = folds.held_out(pd.read_parquet(cfg.paths.positions), run.fold)
    assert held
    windows = dataset.Windows(cfg, run, dataset.training(cfg, run), {}, shift=True)
    n, span = cfg.patches.cells, cfg.patches.cells * cfg.patches.block_positions
    moved = 0
    for item in windows.table.itertuples():
        for _ in range(20):
            row, col = windows.shifted(item.overpass, item.row, item.col)
            moved += (row, col) != (item.row, item.col)
            corners = {
                (r // span, c // span) for r in (row, row + n - 1) for c in (col, col + n - 1)
            }
            assert not corners & held
    assert moved > 0


def test_scaler_of_a_fold_uses_no_held_out_position(cfg):
    run = cfg.runs[RUN]
    index = pd.read_parquet(cfg.paths.patch_index).merge(
        pd.read_parquet(cfg.paths.positions), on=["row", "col"]
    )
    rows = index[
        index.year.isin(cfg.stages.development.train_years) & (index.valid_cells >= min_cells(cfg))
    ]
    assert (rows.fold == run.fold).any()  # the held-out fold has training-year patches
    kept = rows[rows.fold != run.fold]
    mean, _ = scaler.fit(cfg, run)["B04"]
    assert mean == pytest.approx(kept.sum_B04.sum() / kept.pixels.sum(), rel=1e-12)
    assert mean != pytest.approx(rows.sum_B04.sum() / rows.pixels.sum(), rel=1e-6)
