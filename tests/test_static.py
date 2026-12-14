"""Horizon and shadow share one azimuth convention (0 north, clockwise); the vintage rule."""

import math

import numpy as np
import pytest

from blst.shadows import shadow
from blst.static.horizon import band
from blst.static.vintage import pick

CELL_M = 10.0
WALL_M = 30.0
RADIUS = 10  # cells
DIRECTIONS = 36


def horizon_of_wall() -> np.ndarray:
    """Flat ground with one 30 m east-west wall three rows south of the centre row."""
    dsm = np.zeros((21, 21), dtype=np.float32)
    dsm[13, :] = WALL_M  # row 0 is the northern edge
    return np.stack([band(dsm, i * 360 / DIRECTIONS, RADIUS, CELL_M) for i in range(DIRECTIONS)])


def test_wall_in_the_south_raises_the_southern_band_only():
    centre = horizon_of_wall()[:, 10, 10]
    assert centre[18] == pytest.approx(math.degrees(math.atan2(WALL_M, 3 * CELL_M)))  # 180 deg
    assert centre[0] == centre[9] == centre[27] == 0.0  # north, east, west


def test_shadow_falls_on_the_side_away_from_the_sun():
    horizon = horizon_of_wall()
    south = shadow(horizon, 180.0, 30.0)  # sun in the south at 30 degrees
    assert south[12, 10] == 1 and south[10, 10] == 1  # north of the wall
    assert south[14, 10] == 0 and south[16, 10] == 0  # south of the wall
    north = shadow(horizon, 0.0, 30.0)
    assert north[14, 10] == 1 and north[12, 10] == 0


def test_shadow_interpolates_between_bands_and_keeps_nodata():
    horizon = np.zeros((4, 1, 2), dtype=np.float32)
    horizon[1] = 40.0  # east
    horizon[:, 0, 1] = np.nan
    assert shadow(horizon, 45.0, 19.0)[0, 0] == 1  # halfway north-east: 20 deg > 19
    assert shadow(horizon, 45.0, 21.0)[0, 0] == 0
    assert shadow(horizon, 45.0, 21.0)[0, 1] == 255
    with pytest.raises(ValueError, match="no daylight"):
        shadow(horizon, 45.0, 0.0)


def test_horizon_is_nan_where_the_surface_is():
    dsm = np.zeros((5, 5), dtype=np.float32)
    dsm[2, 2] = np.nan
    out = band(dsm, 90.0, 3, CELL_M)
    assert np.isnan(out[2, 2]) and out[2, 1] == 0.0  # a missing target is skipped


@pytest.mark.parametrize(
    ("year", "vintage"),
    [(2016, 2017), (2017, 2017), (2020, 2017), (2021, 2021), (2023, 2022), (2026, 2024)],
)
def test_vintage_is_the_latest_not_after_the_year(year, vintage):
    assert pick([2017, 2021, 2022, 2024], year) == vintage
