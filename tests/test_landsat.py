import numpy as np
from affine import Affine

from blst import landsat
from blst.settings import load

CRS = "EPSG:25833"
# 100 m cells from (0, 3000); 30 m pixels on the USGS lattice (corners 15 m off multiples of 30).
CELLS = Affine(100, 0, 0, 0, -100, 3000)
PIXELS = Affine(30, 0, -15, 0, -30, 3015)


def overlap(n_cells: int, start_px: float, n_px: int) -> np.ndarray:
    """Overlap in metres between each 100 m cell and each 30 m pixel along one axis."""
    cells, px = np.arange(n_cells)[:, None], np.arange(n_px)[None]
    lo = np.maximum(100 * cells, start_px + 30 * px)
    hi = np.minimum(100 * (cells + 1), start_px + 30 * (px + 1))
    return np.clip(hi - lo, 0, None)


def test_area_mean_partial_overlap():
    rng = np.random.default_rng(0)
    values = rng.uniform(280, 320, (102, 102))
    got = landsat.area_mean_on_grid(values, PIXELS, CELLS, (30, 30), CRS)
    wy, wx = overlap(30, -15, 102), overlap(30, -15, 102)
    exact = (wy @ values @ wx.T) / (wy.sum(1)[:, None] * wx.sum(1)[None])
    assert np.allclose(got, exact, atol=1e-9)
    # A masked pixel overlapping a cell by a 5 m strip only still invalidates it.
    mask = np.zeros((102, 102), bool)
    mask[9, 3] = True  # x 75 to 105, y 2715 to 2745: 25 m into cell (2, 0), 5 m into (2, 1)
    hit = landsat.area_mean_on_grid(mask, PIXELS, CELLS, (30, 30), CRS) > 0
    assert hit[2, 0] and hit[2, 1] and hit.sum() == 2


def test_buffer_distance():
    cloud = np.zeros((102, 102), bool)
    row, col = int((3015 - 1560 - 15) / 30), int((1500 + 15) / 30)
    cloud[row, col] = True  # pixel centred at (1500, 1560)
    dist = landsat.cell_centre_distance(cloud, PIXELS, CELLS, (30, 30))
    # Cell centres (1750, 1550) and (1850, 1550) lie in the pixels centred at (1740, 1560)
    # and (1860, 1560): 240 m and 360 m from the cloud pixel.
    near, far = dist[14, 17], dist[14, 18]
    assert np.isclose(near, 240) and np.isclose(far, 360)
    buffer_m = load(["config/full.yaml"]).landsat.buffer_m
    assert near < buffer_m <= far


def test_merge_two_scenes():
    a = np.array([[300.0, np.nan, 310.0, np.nan]])
    b = np.array([[302.0, 305.0, np.nan, np.nan]])
    got = landsat.merge([a, b])
    assert np.allclose(got[0, :3], [301.0, 305.0, 310.0]) and np.isnan(got[0, 3])
