"""Evaluation on synthetic prediction tables with built-in differences between the methods."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from blst.evaluate import merge, rule
from blst.paths import overpass_id
from blst.settings import load
from blst.urban_structure import GROUPS

# Error scale per method; l3 has the scale of l2 but its own noise: no difference to l2.
EFFECT = {"l1": 1.0, "l2": 0.95, "l3": 0.95, "l4": 0.9, "l4_no_structure": 0.97}
EFFECT |= {"l4_no_shadow": 0.92, "coarse": 1.5, "tsharp": 1.3, "forest-l1": 1.1, "forest-l4": 1.05}
OWN_NOISE = {"l3"}
UNSEEN = 1.2  # error factor on the cells a run held out


def positions_table(n: int, cells: int, block: int, folds: int) -> pd.DataFrame:
    """n x n positions, check blocks of block x block positions, folds dealt round."""
    i, j = (a.ravel() for a in np.indices((n, n)))
    blocks = (n + block - 1) // block
    fold = (i // block * blocks + j // block) % folds
    return pd.DataFrame(
        {"row": i * cells, "col": j * cells, "block_row": i // block, "block_col": j // block}
        | {"fold": fold}
    )


def day_cells(positions, cells: int, years: list[int], per_year: int, seed: int) -> pd.DataFrame:
    """Valid cells per overpass: 90 % of all cells; the first day of each year only 1 000."""
    rng = np.random.default_rng(seed)
    dr, dc = (a.ravel() for a in np.indices((cells, cells)))
    rows = (positions["row"].to_numpy()[:, None] + dr).ravel()
    cols = (positions["col"].to_numpy()[:, None] + dc).ravel()
    frames = []
    for year in years:
        for i in range(per_year):
            keep = rng.random(len(rows)) < 0.9 if i else np.arange(len(rows)) < 1000
            op = overpass_id(date(year, 5, 1) + timedelta(days=4 * i), ("LC08", "LC09")[i % 2])
            scale = 0.6 + 0.8 * rng.random()  # how hard the day is, shared by every method
            frames.append(
                pd.DataFrame({"overpass": op, "row": rows[keep], "col": cols[keep]}).assign(
                    year=year, scale=scale
                )
            )
    days = pd.concat(frames, ignore_index=True)
    return days.assign(lst=290 + 5 * np.random.default_rng(seed + 1).random(len(days)))


def prediction(days, fold: np.ndarray, effect: float, k: int | None, own: bool, ema=1.0):
    """One run's table: error = effect x day scale x (UNSEEN on held-out cells) x noise."""
    noise = np.random.default_rng(100 + (k or 0) + 50 * own).standard_normal(len(days))
    held = UNSEEN if k is None else np.where(fold == k, UNSEEN, 1.0)
    err = effect * days["scale"].to_numpy() * held * noise
    out = days[["overpass", "row", "col", "lst"]].assign(pred=days["lst"] + err)
    return out.assign(pred_ema=out["lst"] + ema * err) if ema != 1.0 else out


def write_tree(cfg, n: int = 10, per_year: int = 8, seed: int = 0) -> None:
    """Positions, predictions of every run and reference, urban structure and curves."""
    p, folds, cells = cfg.paths, cfg.patches.folds, cfg.patches.cells
    positions = positions_table(n, cells, cfg.patches.block_positions, folds)
    p.positions.parent.mkdir(parents=True, exist_ok=True)
    positions.to_parquet(p.positions, index=False)
    stage = cfg.stages.comparison
    days = day_cells(positions, cells, stage.check_years + stage.test_years, per_year, seed)
    fold = merge.fold_of_cells(days["row"].to_numpy(), days["col"].to_numpy(), positions, cells)
    tables = {}
    for r in cfg.runs.values():
        if r.stage == "comparison":
            tables[r.name] = prediction(
                days, fold, EFFECT[r.variant], r.fold, r.variant in OWN_NOISE
            )
    for name in cfg.reference_names:
        method, _, k = name.partition("-fold")
        tables[name] = prediction(days, fold, EFFECT[method], int(k) if k else None, False)
    dev_years = cfg.stages.development.check_years
    dev_days = day_cells(positions, cells, dev_years, per_year, seed + 7)
    dev_fold = merge.fold_of_cells(dev_days["row"].values, dev_days["col"].values, positions, cells)
    step: dict[str, int] = {}
    for r in cfg.runs.values():
        if r.stage == "development":
            step[r.variant] = step.get(r.variant, -1) + 1
            effect = EFFECT[r.variant] * (1 - 0.015 * step[r.variant])
            ema = 0.995 if r.training.ema else 1.0
            tables[r.name] = prediction(dev_days, dev_fold, effect, r.fold, False, ema)
            curve = pd.DataFrame({"epoch": np.arange(1, 11), "lr": 1e-3, "train_mae": 0.5})
            decay = 0.3 * np.exp(-curve["epoch"] / 3)
            curve = curve.assign(check_mae_known=0.8 + decay, check_mae_unseen=0.9 + decay)
            p.run(r.name).mkdir(parents=True, exist_ok=True)
            curve.to_csv(p.run(r.name) / "curve.csv", index=False)
    for name, table in tables.items():
        for year, part in table.groupby(table["overpass"].str[:4].astype(int)):
            p.predictions(name, year).parent.mkdir(parents=True, exist_ok=True)
            part.to_parquet(p.predictions(name, year), index=False)
    u = np.random.default_rng(seed).random(len(days.drop_duplicates(["row", "col"])))
    shares = days.drop_duplicates(["row", "col"])[["row", "col"]].assign(
        **dict.fromkeys(GROUPS, 0.0)
    )
    shares = shares.assign(dense_closed_block=u, park_cemetery=1 - u)
    for vintage in cfg.static.vintages["urban_structure"]:
        p.urban_structure(vintage).parent.mkdir(parents=True, exist_ok=True)
        shares.to_parquet(p.urban_structure(vintage), index=False)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("evaluate")
    override = root / "override.yaml"
    override.write_text(f"data: {root}\nevaluate: {{bootstrap_draws: 2000}}\n")
    settings = load(["config/full.yaml", override])
    write_tree(settings)
    return settings


def days_of(cfg, methods: list[str]) -> pd.DataFrame:
    positions = pd.read_parquet(cfg.paths.positions)
    years = cfg.stages.comparison.check_years + cfg.stages.comparison.test_years
    frames = []
    for m in methods:
        names = [f"comparison-{m}-fold{k}" for k in range(cfg.patches.folds)]
        cells = pd.concat(
            [
                merge.merge(
                    [cfg.paths.predictions(n, y) for n in names], positions, cfg.patches.cells
                ).assign(year=y)
                for y in years
            ]
        )
        frames.append(merge.day_errors(cells, cfg.patches.folds, cfg.evaluate.min_cells))
        frames[-1]["method"] = m
    return pd.concat(frames, ignore_index=True)


def test_merge_takes_unseen_from_the_fold_that_held_it_out(tmp_path):
    positions = positions_table(10, 16, 4, 5)
    days = day_cells(positions, 16, [2025], 2, 0)
    paths = []
    for k in range(5):  # run k predicts its own index
        paths.append(tmp_path / f"fold{k}.parquet")
        days[["overpass", "row", "col"]].assign(lst=0.0, pred=float(k)).to_parquet(paths[-1])
    cells = merge.merge(paths, positions, 16)
    areas = merge.area_errors(cells)
    fold = cells["fold"].to_numpy()
    assert set(fold) == set(range(5))
    assert np.array_equal(areas["unseen"][0], fold)
    assert np.allclose(areas["known"][1], (10 - fold) / 4)  # mean |error| of the other four


def test_a_day_below_the_minimum_does_not_count(cfg):
    days = days_of(cfg, ["l1", "l4"])
    small = days[days["cells"] < cfg.evaluate.min_cells]
    assert len(small) and not small["counts"].any()
    pair = rule.paired(days, "l4", "l1", "unseen")
    years = cfg.stages.comparison.check_years + cfg.stages.comparison.test_years
    assert len(pair) == 7 * len(years)  # 8 days per year, the small first one dropped


def test_bootstrap_recovers_the_built_in_difference(cfg):
    days = days_of(cfg, ["l1", "l2", "l3", "l4"])
    l1 = days[(days["method"] == "l1") & (days["part"] == "all") & days["counts"]]
    for area in rule.AREAS:
        row, _ = rule.judge(days, "l4", "l1", area, cfg)
        built_in = (EFFECT["l4"] - 1) * l1[l1["area"] == area]["mae"].mean()
        assert row["diff"] == pytest.approx(built_in)
        assert row["hi_0.95"] < 0 and row["verdict"] == "improved"
        same, _ = rule.judge(days, "l3", "l2", area, cfg)
        assert same["lo_0.95"] < 0 < same["hi_0.95"]
        assert same["verdict"] == "no robust difference"
