import numpy as np
import pytest

from blst import grid
from blst.evaluate.fine import excess, km_lines
from blst.maps.checks import border_steps
from blst.maps.infer import mosaic, tiles
from blst.settings import load


@pytest.fixture(params=["config/full.yaml", "config/demo.yaml"])
def cfg(request):
    return load([request.param])  # full Berlin and the demo area, neither a multiple of a tile


@pytest.mark.parametrize("shifted", [False, True])
def test_tiles_stay_on_the_lattice_and_their_mosaic_of_a_constant_is_that_constant(cfg, shifted):
    n = cfg.patches.cells
    origins = tiles(cfg, shifted)
    assert {(r % n, c % n) for r, c in origins} == (
        {(0, 0), (n // 2, n // 2)} if shifted else {(0, 0)}
    )
    constant = np.full((1, 10 * n, 10 * n), 291.5, np.float32)
    image = mosaic(cfg, ((r, c, constant) for r, c in origins), weighted=shifted)
    assert image.shape == (1, *grid.shape(cfg, 10))
    assert np.allclose(image, 291.5, rtol=0, atol=1e-4)  # every pixel covered, borders included


def test_jump_excess_is_zero_for_a_ramp_and_positive_for_1_km_tiles():
    cfg = load(["config/demo.yaml"])
    y, x = np.mgrid[:160, :160].astype(np.float32)
    ramp = 300 + 0.01 * x + 0.02 * y
    blocks = np.random.default_rng(0).normal(0, 1, (2, 2)).astype(np.float32)
    tiled = ramp + np.repeat(np.repeat(blocks, 100, 0), 100, 1)[:160, :160]
    y0 = x0 = 1600  # a patch position: a block edge at pixel 100, a block centre at pixel 50
    assert excess(border_steps(ramp, y0, x0, km_lines(cfg))) == pytest.approx(0, abs=1e-3)
    assert excess(border_steps(tiled, y0, x0, km_lines(cfg))) > 1
