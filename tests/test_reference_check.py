import numpy as np
import pytest
from affine import Affine
from scipy.ndimage import gaussian_filter

from blst.maps import checks
from blst.maps.reference.compare import area_mean, pattern

CRS = "EPSG:25833"
FINE = Affine(10, 0, 390_000, 0, -10, 5_820_000)
COARSE = Affine(30, 0, 390_007, 0, -30, 5_819_987)  # 7 m east, 13 m south of the 10 m grid


def test_area_mean_on_an_offset_30_m_grid_is_exact_for_a_ramp_and_marks_invalid_pixels():
    y, x = np.mgrid[:300, :300]
    ramp = 0.03 * x - 0.02 * y  # per 10 m pixel
    ramp[100, 100] = np.nan
    out = area_mean(ramp, FINE, CRS, COARSE, (99, 99), CRS)
    rows, cols = np.mgrid[:99, :99]
    centre_x, centre_y = (cols * 30 + 7 + 15) / 10 - 0.5, (rows * 30 + 13 + 15) / 10 - 0.5
    exact = 0.03 * centre_x - 0.02 * centre_y
    bad = np.argwhere(np.isnan(out))
    # the NaN pixel (1000..1010 m east and south of the corner) lies in column 33 (997..1027 m)
    # and straddles rows 32 and 33 (973..1003, 1003..1033 m): those two cells, no other
    assert {tuple(b) for b in bad} == {(32, 33), (33, 33)}
    ok = np.isfinite(out)
    assert np.allclose(out[ok], exact[ok], atol=1e-9)


def test_fine_pattern_statistics_respond_to_sub_100_m_structure():
    rng = np.random.default_rng(0)
    smooth = gaussian_filter(rng.standard_normal((900, 900)), 50)  # kilometre scale
    fine = gaussian_filter(rng.standard_normal((900, 900)), 1.5)  # a few 10 m pixels
    smooth, fine = smooth / smooth.std(), fine / fine.std()
    reference = area_mean(300 + smooth + fine, FINE, CRS, COARSE, (297, 297), CRS)
    flat = area_mean(300 + smooth, FINE, CRS, COARSE, (297, 297), CRS)  # no pattern below 100 m
    dev_ref = checks.deviation(reference, 3)
    same = pattern(checks.deviation(reference.copy(), 3), dev_ref)
    assert same["pattern_corr"] == pytest.approx(1)
    assert same["pattern_std_ratio"] == pytest.approx(1)
    assert pattern(checks.deviation(flat, 3), dev_ref)["pattern_std_ratio"] < 0.1
