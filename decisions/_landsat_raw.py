"""Raw Landsat scenes for the decision checks that measure how the source is processed.

Raw Landsat Collection 2 Level-2 scenes are read through the pipeline (blst.landsat on the
USGS 30 m lattice, blst.sources caching the windows under raw/); the helpers below bring
30 m planes to the 100 m cells with the pipeline's own area mean. Settings, output and the
check years: _tree.
"""

from typing import TYPE_CHECKING

import _tree
import numpy as np

from blst import grid, landsat
from blst.sources import stac

if TYPE_CHECKING:
    from blst.settings import Settings


def check_years(cfg: "Settings") -> list[int]:
    """The check years within the period of the settings (the years a search may touch)."""
    years = [y for y in cfg.period.years if y in _tree.YEARS]
    if not years:
        raise ValueError(f"no check year in {cfg.period.years}")
    return years


# --- scenes ------------------------------------------------------------------------------------
def paired_scenes(cfg: "Settings") -> list[tuple[str, dict]]:
    """(overpass, STAC item) of every scene of the overpasses of the check years, fetched."""
    overpasses = _tree.overpasses(cfg, check_years(cfg))
    items = landsat.items_by_id(cfg, sorted(overpasses.year.unique()))
    scenes = [(r.overpass, items[i]) for r in overpasses.itertuples() for i in r.landsat_items]
    fetch(cfg, [item for _, item in scenes])
    return scenes


def fetch(cfg: "Settings", items: list[dict]) -> None:
    """Download the temperature and QA windows of some scenes into raw/ (once)."""
    jobs = [(it, asset, landsat.margin_m(cfg)) for it in items for asset in stac.LANDSAT_ASSETS]
    stac.read_many(cfg, jobs)


# --- 30 m to 100 m -----------------------------------------------------------------------------
def to_cells(cfg: "Settings", values: np.ndarray) -> np.ndarray:
    """Area mean of a 30 m plane on the 100 m cells (blst.landsat.area_mean_on_grid)."""
    src, _ = landsat.grid30(cfg)
    cells = grid.geobox(cfg, cfg.grid.cell_m)
    return landsat.area_mean_on_grid(values, src, cells.transform, tuple(cells.shape), cfg.grid.crs)


def any_cells(cfg: "Settings", plane: np.ndarray) -> np.ndarray:
    """Cells overlapped by at least one True 30 m pixel, as the pipeline's mask aggregates."""
    return to_cells(cfg, plane.astype(np.float64)) > 0


def cloud_distance(cfg: "Settings", qa: np.ndarray) -> np.ndarray:
    """Per cell: metres to the nearest 30 m pixel with a buffer bit, as the pipeline buffers."""
    src, _ = landsat.grid30(cfg)
    cells = grid.geobox(cfg, cfg.grid.cell_m)
    source = landsat.has_bits(qa, cfg.landsat.buffer_bits)
    return landsat.cell_centre_distance(source, src, cells.transform, tuple(cells.shape))


def nearest(cfg: "Settings", values: np.ndarray, res_m: int) -> np.ndarray:
    """Value of the 30 m pixel that contains the centre of each pixel of the area at res_m."""
    src, _ = landsat.grid30(cfg)
    box = grid.geobox(cfg, res_m)
    rows, cols = np.mgrid[0 : box.shape[0], 0 : box.shape[1]]
    c, r = ~src * (box.transform * (cols + 0.5, rows + 0.5))
    return values[np.floor(r).astype(int), np.floor(c).astype(int)]


def berlin_cells(cfg: "Settings") -> np.ndarray:
    """100 m cells of which at least half of the 10 m pixels lie inside Berlin."""
    factor = cfg.grid.cell_m // cfg.grid.fine_m
    inside = landsat.berlin_mask(cfg, cfg.grid.fine_m).astype(np.float64)
    return grid.block_mean(inside, factor) >= 0.5
