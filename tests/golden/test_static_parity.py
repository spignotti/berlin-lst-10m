"""The new static-data code computes what the old code computed.

``data/static_synthetic.npz`` comes from the OLD code (``legacy/make_static_golden.py``, run under
the old working repository's environment) on the seeded synthetic cases of ``static_inputs.py``
and on a crop of the real 10 m AOI mask. Here the NEW code runs the same cases through the same
runner. Everything deterministic is compared exactly: LoD2 parse results, rasterised morphology,
DSMs, horizon cube, SVF, imperviousness assignment, canopy cover, contract ranges and config
hashes. Both sides run the same numpy/numba/xarray-spatial/GDAL stack, so the tolerance reached is
0 for every array; the compare keeps a 1e-6 float margin that only absorbs a different BLAS build.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from blst.grid import canon_grid_10m

HERE = Path(__file__).resolve().parent
FLOAT_ATOL = 1e-6

_spec = importlib.util.spec_from_file_location("static_inputs", HERE / "static_inputs.py")
assert _spec is not None and _spec.loader is not None
inp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inp)


@pytest.fixture(scope="module")
def golden():
    return np.load(HERE / "data" / "static_synthetic.npz")


@pytest.fixture(scope="module")
def new(golden, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.delenv("BLST_DATA_ROOT", raising=False)  # placeholder root, as in the golden script
    try:
        import importlib

        import blst.data.static.imperviousness as imp

        importlib.reload(imp)  # BLOCKS_SOURCE_URI is built from the data root at import
        api = inp.make_api("blst.data.static")
        return inp.compute_all(api, real_aoi=golden["real_aoi_crop"])
    finally:
        mp.undo()


def _keys(golden, *prefixes: str) -> list[str]:
    keys = sorted(k for k in golden.files if k.startswith(prefixes))
    assert keys, f"no golden arrays with prefix {prefixes!r}"
    return keys


def _same(new, golden, key: str, atol: float | None = FLOAT_ATOL) -> None:
    a, b = new[key], golden[key]
    assert a.shape == b.shape and a.dtype == b.dtype, key
    if atol is None or a.dtype.kind != "f":
        np.testing.assert_array_equal(a, b, err_msg=key)
    else:
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN pattern differs: {key}"
        np.testing.assert_allclose(a, b, rtol=0, atol=atol, equal_nan=True, err_msg=key)


def _all_same(new, golden, *prefixes: str, exact: bool = False) -> None:
    for key in _keys(golden, *prefixes):
        _same(new, golden, key, None if exact else FLOAT_ATOL)


def test_golden_covers_the_new_case_set(new, golden):
    extra = {"real_aoi_crop", "real_aoi_geometry", "canon_grid"}
    assert sorted(new) == sorted(set(golden.files) - extra)
    assert (HERE / "data" / "static_synthetic.npz").stat().st_size < 500_000


def test_canonical_grid_is_the_old_grid(golden):
    g = canon_grid_10m()
    new = np.array([*g.transform.to_gdal(), g.shape.x, g.shape.y], dtype=np.float64)
    np.testing.assert_array_equal(new, golden["canon_grid"])


def test_citygml_parse_heights_footprints_and_counters(new, golden):
    """Part heights, geometry fallback, dropped height-less building, the 368 m tower."""
    _all_same(new, golden, "gml_", exact=True)


def test_area_exact_morphology_accumulators_and_bands(new, golden):
    """Height mean/std/max and coverage from the footprint cell intersections."""
    _all_same(new, golden, "acc_", "band_")


def test_windowed_vintage_accumulator_matches(new, golden):
    _all_same(new, golden, "vacc_")
    np.testing.assert_allclose(new["vacc_sum"], new["acc_sum_h"], rtol=1e-12)  # same as whole-grid


def test_2017_stock_filter_against_lod1(new, golden):
    _all_same(new, golden, "filter_", exact=True)


def test_contract_value_ranges_admit_the_tower(new, golden):
    _all_same(new, golden, "contract_", exact=True)
    ranges = golden["contract_lod2_ranges"]
    assert ranges[0].tolist() == [0.0, 400.0] and ranges[1].tolist() == [0.0, 200.0]
    assert ranges[3].tolist() == [0.0, 400.0]


def test_config_hashes_per_vintage_and_product(new, golden):
    _all_same(new, golden, "hash_", exact=True)
    assert "svf_r10_d16" in new["hash_keys"]


def test_dsm_composition(new, golden):
    _all_same(new, golden, "dsm_")


def test_horizon_angles_exact(new, golden):
    """uint16 centidegrees: integers, so exact."""
    _all_same(new, golden, "horizon_", exact=True)


def test_sky_view_factor_radius_100_m(new, golden):
    _all_same(new, golden, "svf_")


def test_imperviousness_assignment(new, golden):
    _all_same(new, golden, "imp_", exact=True)


def test_canopy_cover_and_vegetation_thresholds(new, golden):
    _all_same(new, golden, "canopy_", "veg_", exact=True)


def test_real_aoi_crop_horizon_and_svf(new, golden):
    """Real input: a crop of the real AOI mask (Berlin boundary) as building mask."""
    assert 0.0 < golden["real_aoi_crop"].mean() < 1.0
    _same(new, golden, "real_dsm")
    _same(new, golden, "real_horizon", None)
    _same(new, golden, "real_svf")


def test_golden_script_refuses_without_the_repository(monkeypatch):
    monkeypatch.delenv("BLST_LEGACY_REPO", raising=False)
    spec = importlib.util.spec_from_file_location("mk", HERE / "legacy" / "make_static_golden.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    assert mk.main() == 2
