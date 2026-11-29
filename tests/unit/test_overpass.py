"""Overpass-unit bootstrap (sensitivity next to the frozen scene rule): synthetic, offline."""

from __future__ import annotations

import numpy as np
import pytest
from test_scene_bootstrap import build_arm, effect_fn, make_world

from blst.evaluate import bootstrap as sb
from blst.evaluate import overpass as se


def test_batch_constant_matches_the_bootstrap() -> None:
    assert se._BATCH_INDICES == sb._BATCH_INDICES


@pytest.mark.parametrize("n_bootstrap", [200, 10_000])
def test_bootstrap_reproduces_compare_arms(n_bootstrap: int) -> None:
    world = make_world()
    effects = {i: 0.3 * np.sin(i) - 0.05 for i in range(20)}
    fn = effect_fn(effects)
    result = sb.compare_arms(
        build_arm("A", world, fn), build_arm("B", world, fn), n_bootstrap=n_bootstrap, rng_seed=7
    )
    ci = se.scene_bootstrap_ci(
        [scene.diff for scene in result.scenes], n_bootstrap=n_bootstrap, rng_seed=7
    )
    assert ci.point == pytest.approx(result.point_estimate, rel=1e-12)
    assert (ci.ci_low, ci.ci_high) == (result.ci_low, result.ci_high)
    assert ci.n_units == len(result.scenes)


def test_weighted_bootstrap_is_the_ratio_estimator() -> None:
    values = np.array([0.1, -0.4, 0.3, 0.0, -0.2])
    weights = np.array([10.0, 1000.0, 5.0, 20.0, 50.0])
    equal = se.scene_bootstrap_ci(values, n_bootstrap=500)
    flat = se.scene_bootstrap_ci(values, weights=np.full(5, 3.0), n_bootstrap=500)
    assert (flat.ci_low, flat.ci_high) == pytest.approx((equal.ci_low, equal.ci_high))
    pooled = se.scene_bootstrap_ci(values, weights=weights, n_bootstrap=500)
    assert pooled.point == pytest.approx((values * weights).sum() / weights.sum())
    assert pooled.ci_low <= pooled.point <= pooled.ci_high
    assert pooled.point < equal.point  # the heavy scene carries the negative difference


@pytest.mark.parametrize(
    "kwargs",
    [
        {"values": [1.0]},
        {"values": [1.0, float("nan")]},
        {"values": [1.0, 2.0], "weights": [1.0, 0.0]},
        {"values": [1.0, 2.0], "n_bootstrap": 0},
        {"values": [1.0, 2.0], "rng_seed": -1},
        {"values": [1.0, 2.0], "level": 1.0},
    ],
)
def test_bootstrap_rejects_bad_input(kwargs: dict) -> None:
    with pytest.raises(se.OverpassError):
        se.scene_bootstrap_ci(**kwargs)


def test_unit_bootstrap_groups_scenes_and_keeps_the_estimand() -> None:
    values = np.array([0.1, -0.4, 0.3, 0.0, -0.2, 0.05])
    weights = np.array([10.0, 1000.0, 5.0, 20.0, 50.0, 7.0])
    singles = [f"u{i}" for i in range(6)]
    same = se.unit_bootstrap_ci(values, singles, n_bootstrap=400, rng_seed=2)
    plain = se.scene_bootstrap_ci(values, n_bootstrap=400, rng_seed=2)
    assert (same.point, same.ci_low, same.ci_high) == pytest.approx(
        (plain.point, plain.ci_low, plain.ci_high)
    )
    units = ["x", "x", "y", "z", "z", "w"]
    grouped = se.unit_bootstrap_ci(values, units, n_bootstrap=400, rng_seed=2)
    assert grouped.n_units == 4
    assert grouped.point == pytest.approx(values.mean())  # same estimand, other unit
    pooled = se.unit_bootstrap_ci(values, units, weights=weights, n_bootstrap=400, rng_seed=2)
    assert pooled.point == pytest.approx((values * weights).sum() / weights.sum())
    # manual cluster bootstrap with the same draws; unit labels sort as w, x, y, z
    idx = np.random.default_rng(2).integers(0, 4, size=(400, 4))
    numerator = np.array([0.05, 0.1 - 0.4, 0.3, 0.0 - 0.2])
    denominator = np.array([1.0, 2.0, 1.0, 2.0])
    reps = numerator[idx].sum(axis=1) / denominator[idx].sum(axis=1)
    assert (grouped.ci_low, grouped.ci_high) == pytest.approx(
        tuple(np.quantile(reps, [0.025, 0.975]))
    )
    assert grouped.as_dict("overpass")["unit"] == "overpass"
    with pytest.raises(se.OverpassError, match="one entry per scene"):
        se.unit_bootstrap_ci(values, units[:-1])


def test_overpass_id_joins_adjacent_rows_only() -> None:
    a = se.overpass_id("LC09_L2SP_193023_20240629_02_T1")
    assert a == se.overpass_id("LC09_L2SP_193024_20240629_02_T1") == "LC09_193_20240629"
    assert a != se.overpass_id("LC08_L2SP_193023_20240629_02_T1")  # other platform
    assert a != se.overpass_id("LC09_L2SP_192023_20240629_02_T1")  # other path
    assert a != se.overpass_id("LC09_L2SP_193023_20240715_02_T1")  # other date
    with pytest.raises(se.OverpassError):
        se.overpass_id("scene00")


def test_overpass_sensitivity_with_one_overpass_is_not_available() -> None:
    ids = ["LC09_L2SP_193023_20240629_02_T1", "LC09_L2SP_193024_20240629_02_T1"]
    entry = se.overpass_sensitivity_ci(ids, [0.1, 0.2], n_bootstrap=50)
    assert entry["available"] is False and entry["n_overpasses"] == 1
