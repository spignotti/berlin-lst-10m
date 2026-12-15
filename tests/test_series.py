"""The map series on synthetic maps: a known place effect plus a day level plus noise, with
cloud holes of very different size per day. write_tree is also used for the full-size run."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from scipy.ndimage import gaussian_filter, zoom

from blst import grid, landsat
from blst.maps import series
from blst.paths import overpass_id
from blst.settings import Settings, load
from blst.urban_structure import GROUPS


def berlin(cfg: Settings, res_m: int = 10) -> np.ndarray:
    """A synthetic Berlin: the ellipse filling the area."""
    h, w = grid.shape(cfg, res_m)
    r, c = np.ogrid[:h, :w]
    return ((r + 0.5 - h / 2) / (0.48 * h)) ** 2 + ((c + 0.5 - w / 2) / (0.48 * w)) ** 2 <= 1


def place_effect(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Usual value of each pixel (K): warm east, kilometre-sized patches, fine texture."""
    coarse = zoom(rng.normal(size=(h // 100 + 4, w // 100 + 4)), 100, order=3)[:h, :w]
    fine = gaussian_filter(rng.normal(size=(h, w)).astype(np.float32), 1)
    east = np.linspace(-2, 2, w, dtype=np.float32)[None, :]
    return (east + 2 * coarse / coarse.std() + 0.5 * fine / fine.std()).astype(np.float32)


def clouds(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """0 to 3 cloud discs of very different size."""
    r, c = np.ogrid[:h, :w]
    hole = np.zeros((h, w), bool)
    for _ in range(rng.integers(0, 4)):
        cr, cc, radius = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(0.05, 0.6) * w
        hole |= (r - cr) ** 2 + (c - cc) ** 2 < radius**2
    return hole


def write_tree(cfg: Settings, years: list[int], per_year: int, seed: int = 0) -> pd.DataFrame:
    """overpasses.parquet, urban_structure/ and identical maps for every map model.

    Returns the built-in level of each day.
    """
    rng = np.random.default_rng(seed)
    h, w = grid.shape(cfg, cfg.grid.fine_m)
    effect, inside = place_effect(rng, h, w), berlin(cfg)
    rows = []
    for year in years:
        for i in range(per_year):
            day = date(year, 5 + i * 5 // per_year, 1 + i % 28)
            op = overpass_id(day, "LC08")
            level = rng.uniform(285, 305)
            t = effect + level + rng.standard_normal((h, w), np.float32) * 0.3
            t[clouds(rng, h, w) | ~inside] = np.nan
            band = np.stack([np.round(t * 64) / 64, np.zeros_like(t)]).astype(np.float32)
            for model in series.models(cfg):
                landsat.write(cfg, cfg.paths.map(model, op), band, cfg.grid.fine_m, np.nan)
            rows.append({"overpass": op, "date": day, "year": year, "level": level})
    truth = pd.DataFrame(rows)
    truth.drop(columns="level").to_parquet(cfg.paths.overpasses, index=False)
    warm = np.clip(0.5 + grid.block_mean(effect, 10) / 6, 0, 1).ravel()
    r0, c0 = grid.offset(cfg, cfg.grid.cell_m)
    rr, cc = np.indices(grid.shape(cfg, cfg.grid.cell_m))
    table = pd.DataFrame({"row": (rr + r0).ravel(), "col": (cc + c0).ravel()})
    table = table.assign(**dict.fromkeys(GROUPS, np.float32(0)))
    table["dense_closed_block"], table["forest"] = warm, 1 - warm
    for vintage in cfg.static.vintages["urban_structure"]:
        cfg.paths.urban_structure(vintage).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(cfg.paths.urban_structure(vintage), index=False)
    return truth


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("series")
    override = root / "test.yaml"
    area = {"bounds": [388190, 5822410, 392190, 5825410]}  # 4 x 3 km
    override.write_text(yaml.safe_dump({"data": str(root), "area": area}))
    cfg = load(["config/full.yaml", override])
    truth = write_tree(cfg, [2017, 2018, 2019], per_year=8)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(landsat, "berlin_mask", lambda cfg, res_m: berlin(cfg, res_m))
        series.run(cfg)
    days = pd.read_csv(cfg.paths.results / "series" / "l4_day_levels.csv").merge(truth)
    return cfg, days


def test_joint_level_recovers_the_day_levels_where_the_plain_mean_is_biased(tree):
    _, days = tree
    days = days[days["valid_share"] > 0.05]
    joint = days["level_k"] - days["level"]  # equal up to one constant: the mean place effect
    plain = days["plain_mean_k"] - days["level"]
    assert plain.max() - plain.min() > 1.0
    assert joint.max() - joint.min() < 0.02


def test_counted_days_and_minimum_days_per_pixel(tree):
    cfg, days = tree
    assert (days["counts"] == (days["valid_share"] >= cfg.maps.min_valid_share)).all()
    assert ((days["valid_share"] > 0) & ~days["counts"]).any()
    inside, single = berlin(cfg), False
    for year, group in days[days["counts"]].groupby("year"):
        n = sum(np.isfinite(series.read_map(cfg, "l4", op)) & inside for op in group["overpass"])
        with rasterio.open(cfg.paths.series("l4") / f"days_{year}.tif") as src:
            assert (src.read(1) == n).all()
        with rasterio.open(cfg.paths.series("l4") / f"deviation_{year}.tif") as src:
            assert (np.isfinite(src.read(1)) == (n >= cfg.maps.min_days)).all()
        single |= ((n > 0) & (n < cfg.maps.min_days)).any()
    assert single  # some pixel had too few days
