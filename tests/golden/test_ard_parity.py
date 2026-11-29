"""The new ARD and selection code computes what the old code computed.

``data/ard_synthetic.npz`` comes from the OLD code (``legacy/make_ard_golden.py``, run under the
old working repository's environment) on the seeded synthetic cases of ``ard_inputs.py``. Here
the NEW code runs the same cases through the same runner. Everything deterministic is compared
exactly: QA clear bits, flag bytes, NaN patterns, counts and the selection decisions. Floating
values are compared with the tolerances below; both sides are the same numpy/scipy/GDAL stack,
so the expected difference is 0 and the margin only absorbs a different BLAS or GDAL build.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from blst.data.ard.aoi import compute_aoi_metrics
from blst.data.ard.contract import contract_for_source
from blst.data.ard.masking import (
    landsat_qa_to_clear_bits,
    mask_ecostress,
    mask_landsat_area_mean,
    mask_s2,
)
from blst.data.ard.s2_mosaic import coverage_metrics, mosaic_s2_items
from blst.data.ard.s2_reflectance import (
    resolve_s2_reflectance_scale,
    scale_s2_digital_numbers,
)
from blst.data.ard.solar_position import solar_position
from blst.data.select.couple import couple_one_anchor
from blst.data.select.s2_coverage import footprint_missing_fraction, partition_by_footprint_gate

HERE = Path(__file__).resolve().parent
REFLECTANCE_ATOL = 1e-6  # reflectance in [0, 1], float32
KELVIN_ATOL = 1e-4  # Kelvin, float32 (values near 300 K carry ~3e-5 of float32 resolution)
SUN_ATOL = 1e-9  # degrees, pure float64 arithmetic

_spec = importlib.util.spec_from_file_location("ard_inputs", HERE / "ard_inputs.py")
assert _spec is not None and _spec.loader is not None
inp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inp)


@pytest.fixture(scope="module")
def golden():
    return np.load(HERE / "data" / "ard_synthetic.npz")


@pytest.fixture(scope="module")
def new():
    api = SimpleNamespace(
        compute_aoi_metrics=compute_aoi_metrics,
        contract_for_source=contract_for_source,
        landsat_qa_to_clear_bits=landsat_qa_to_clear_bits,
        mask_ecostress=mask_ecostress,
        mask_landsat_area_mean=mask_landsat_area_mean,
        mask_s2=mask_s2,
        coverage_metrics=coverage_metrics,
        mosaic_s2_items=mosaic_s2_items,
        resolve_s2_reflectance_scale=resolve_s2_reflectance_scale,
        scale_s2_digital_numbers=scale_s2_digital_numbers,
        solar_position=solar_position,
        couple_one_anchor=couple_one_anchor,
        footprint_missing_fraction=footprint_missing_fraction,
        partition_by_footprint_gate=partition_by_footprint_gate,
    )
    return inp.compute_all(api)


def _keys(golden, prefix: str) -> list[str]:
    keys = sorted(k for k in golden.files if k.startswith(prefix))
    assert keys, f"no golden arrays with prefix {prefix!r}"
    return keys


def _same(new, golden, key: str, atol: float | None) -> None:
    a, b = new[key], golden[key]
    assert a.shape == b.shape and a.dtype == b.dtype, key
    if atol is None or a.dtype.kind not in "f":
        np.testing.assert_array_equal(a, b, err_msg=key)
    else:
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN pattern differs: {key}"
        np.testing.assert_allclose(a, b, rtol=0, atol=atol, equal_nan=True, err_msg=key)


def test_golden_covers_the_new_case_set(new, golden):
    assert sorted(new) == sorted(golden.files)
    assert (HERE / "data" / "ard_synthetic.npz").stat().st_size < 500_000


def test_landsat_qa_clear_bits_exact(new, golden):
    for key in ("ls_qa", "ls_clear"):
        _same(new, golden, key, None)


def test_landsat_area_mean_target(new, golden):
    """ST in Kelvin (scaled, area mean DN) and the OR-aggregated flag bytes, both dilations."""
    for key in _keys(golden, "lsm_"):
        _same(new, golden, key, KELVIN_ATOL if key.endswith("_st") else None)


def test_s2_reflectance_scaling(new, golden):
    for key in _keys(golden, "s2sc_"):
        _same(new, golden, key, REFLECTANCE_ATOL)


def test_s2_masking_flags_and_reflectance(new, golden):
    """SCL flags and shadow projection are exact; scaled bands match to float32 rounding."""
    for key in _keys(golden, "s2m"):
        _same(new, golden, key, None if key.endswith(("flag", "offset")) else REFLECTANCE_ATOL)


def test_s2_mosaic_compositing(new, golden):
    for key in _keys(golden, "mos_"):
        _same(new, golden, key, REFLECTANCE_ATOL)


def test_ecostress_masking(new, golden):
    _same(new, golden, "eco_lst", KELVIN_ATOL)
    _same(new, golden, "eco_flag", None)


def test_solar_position(new, golden):
    _same(new, golden, "sun", SUN_ATOL)


def test_aoi_coverage_gate_and_metrics(new, golden):
    for key in _keys(golden, "cov"):
        _same(new, golden, key, None)
    for key in ("aoi_keys", "aoi_values"):
        _same(new, golden, key, None)


def test_selection_scoring_and_footprint_gate(new, golden):
    _same(new, golden, "couple", None)
    for key in ("couple_reason", "gate_pass", "gate_drop"):
        _same(new, golden, key, None)
