"""Old-vs-new parity for the dynamic, features and training data steps on synthetic inputs.

``data/data_synthetic.npz`` holds what ``berlin_lst_downscaling.data`` computed for the seeded
cases of ``data_inputs.py`` (written by ``legacy/make_data_golden.py``); the new ``blst.data``
code must reproduce it. Synthetic years only.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("data_inputs", HERE / "data_inputs.py")
assert _spec is not None and _spec.loader is not None
inp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inp)

ATOL = 1e-6


@pytest.fixture(scope="module")
def golden():
    return np.load(HERE / "data" / "data_synthetic.npz")


@pytest.fixture(scope="module")
def new():
    return inp.compute_all(inp.make_api("blst", legacy=False))


def _same(new, golden, key: str, atol: float | None = ATOL) -> None:
    a, b = np.asarray(new[key]), golden[key]
    assert a.shape == b.shape and a.dtype == b.dtype, key
    if atol is None or a.dtype.kind != "f":
        np.testing.assert_array_equal(a, b, err_msg=key)
    else:
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN pattern differs: {key}"
        np.testing.assert_allclose(a, b, rtol=0, atol=atol, equal_nan=True, err_msg=key)


def _all(new, golden, *prefixes: str, exact: bool = False) -> None:
    keys = sorted(k for k in golden.files if k.startswith(prefixes))
    assert keys, prefixes
    for key in keys:
        _same(new, golden, key, None if exact else ATOL)


def test_golden_covers_the_case_set(new, golden):
    assert sorted(new) == sorted(golden.files)
    assert (HERE / "data" / "data_synthetic.npz").stat().st_size < 500_000


def test_shadows_from_horizon_cube(new, golden):
    _all(new, golden, "shadow_", exact=True)


def test_era5_reduction_and_representation(new, golden):
    _all(new, golden, "era5_")


def test_feature_stack_composition(new, golden):
    """Indices, albedo, LoD zeroing, ERA5, shadows, mask and counters, both representations."""
    _all(new, golden, "roster", "stack_", "mask_", "coverage_", "aoi", exact=False)
    assert np.isfinite(golden["stack_scene_value"]).any()


def test_feature_config_hash(new, golden):
    _all(new, golden, "hash_", exact=True)


def test_training_eligibility(new, golden):
    _all(new, golden, "elig_", exact=True)


def test_welford_and_scaler(new, golden):
    _all(new, golden, "welford", "scaler_")
