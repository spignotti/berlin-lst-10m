"""3.6 Compose one window of inputs at read time, the same for training, prediction and maps."""

import os
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window as RasterWindow

from blst import grid
from blst.channels import BANDS, CHANNELS, spectral_indices
from blst.paths import HORIZON_LAYERS, STATIC_LAYERS, WEATHER_COLUMNS
from blst.static.vintage import pick

if TYPE_CHECKING:
    from blst.settings import Settings

# Static layer -> source whose vintages it takes (paths.STATIC_LAYERS, HORIZON_LAYERS).
SOURCE = {
    "building_height": "buildings",
    "building_cover": "buildings",
    "svf": "buildings",
    "horizon_building": "buildings",
    "vegetation_height": "vegetation",
    "canopy_cover": "vegetation",
    "horizon_vegetation": "vegetation",
    "imperviousness": "imperviousness",
}
ALL = [c.name for c in CHANNELS]
S2_NODATA = 65535
SHADOW_NODATA = 255
_OPEN_FILES = 128  # file handles kept open per process


@dataclass(frozen=True)
class Window:
    channels: np.ndarray  # (C, 10n, 10n) float32 at 10 m, untransformed, in the variant's order
    coarse: np.ndarray  # (10n, 10n) float32 at 10 m: the 1 km coarse input (K), block or smooth
    target: np.ndarray  # (n, n) float32 at 100 m: Landsat LST (K), NaN where invalid
    valid: np.ndarray  # (n, n) bool at 100 m: target valid and all 100 input pixels valid


def compose(
    cfg: "Settings",
    overpass: str,
    row: int,
    col: int,
    cells: int | tuple[int, int],
    channels: list[str],
    acquired: datetime | None = None,
    coarse: np.ndarray | None = None,
    smooth: bool = False,
) -> Window:
    """Window of cells x cells 100 m cells whose upper-left cell is (row, col) of the global grid.

    cells may be (rows, cols) for a rectangle. Cells outside the area are padded as invalid
    (NaN inputs, coarse input and target; valid False). smooth: the coarse input as the smooth
    field (training.smooth_coarse) instead of 1 km tiles. acquired and coarse replace the overpass
    time and the Landsat image (reference check): coarse is a 100 m LST image of the whole area (K,
    NaN invalid) from which target and coarse input are taken; the overpass is then a
    pseudo-overpass of a reference scene, its Sentinel-2 image and weather under reference/derived.
    """
    rows, cols = (cells, cells) if isinstance(cells, int) else cells
    top, left, bottom, right = _inside(cfg, row, col, rows, cols)
    if (bottom - top, right - left) != (rows, cols):  # a lattice tile reaching beyond the area
        size = (bottom - top, right - left)
        part = compose(cfg, overpass, top, left, size, channels, acquired, coarse, smooth)
        return _pad(part, top - row, left - col, rows, cols)
    r0, c0 = grid.offset(cfg, 100)
    r, c = row - r0, col - c0
    image = landsat(cfg, overpass) if coarse is None else coarse.astype(np.float32)
    when = acquired or _overpass(cfg, overpass)["datetime_utc"]
    planes = _planes(
        cfg, overpass, when, acquired is not None, r * 10, c * 10, rows * 10, cols * 10
    )
    target = image[r : r + rows, c : c + cols].copy()  # a copy: never a view of the cache
    pixel_ok = np.all([np.isfinite(planes[name]) for name in ALL], axis=0)
    inputs_ok = grid.block_count(pixel_ok, 10) == 100
    means, counts = coarse_blocks(cfg, overpass) if coarse is None else blocks(image)
    at_10m = (r * 10, c * 10, rows * 10, cols * 10)
    field = (smooth_field if smooth else _tiles)(means, counts, *at_10m)
    # C order throughout: torch on MPS misreads strided arrays.
    return Window(
        channels=np.ascontiguousarray(np.stack([planes[name] for name in channels]), np.float32),
        coarse=np.ascontiguousarray(field, np.float32),
        target=target,
        valid=np.isfinite(target) & inputs_ok,
    )


def coarse_blocks(cfg: "Settings", overpass: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean LST and number of valid 100 m cells per 1 km block of the area (cached)."""
    key = ("blocks", overpass)
    if key not in _CACHE:
        _CACHE[key] = blocks(landsat(cfg, overpass))
    return _CACHE[key]


def blocks(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and number of the valid 100 m cells per 1 km block of an image of the area."""
    return grid.block_mean(image, 10, skipna=True), grid.block_count(np.isfinite(image), 10)


def _tiles(means: np.ndarray, counts: np.ndarray, y: int, x: int, h: int, w: int) -> np.ndarray:
    """Each 1 km block's mean repeated over its 10 m pixels (NaN for a block without cells)."""
    rows = (y + np.arange(h)) // 100
    cols = (x + np.arange(w)) // 100
    return means[np.ix_(rows, cols)]


def smooth_field(
    means: np.ndarray, counts: np.ndarray, y: int, x: int, h: int, w: int
) -> np.ndarray:
    """Bilinear between block centres, each block weighted by its number of valid cells.

    Beyond the outermost block centres of the area the nearest centres are held constant.
    """
    weight = counts.astype(np.float64)
    value = np.where(counts > 0, means, 0.0) * weight
    (ly, hy, fy), (lx, hx, fx) = (
        _neighbours(y, h, means.shape[0]),
        _neighbours(x, w, means.shape[1]),
    )

    def lerp(a: np.ndarray) -> np.ndarray:
        rows = a[ly] * (1 - fy)[:, None] + a[hy] * fy[:, None]
        return rows[:, lx] * (1 - fx) + rows[:, hx] * fx

    with np.errstate(invalid="ignore", divide="ignore"):
        return lerp(value) / lerp(weight)


def _neighbours(start: int, size: int, blocks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower and upper block centre of each 10 m pixel, and its fraction towards the upper."""
    u = (start + np.arange(size) + 0.5) / 100 - 0.5  # position in block-centre units
    lower = np.floor(u).astype(int)
    return np.clip(lower, 0, blocks - 1), np.clip(lower + 1, 0, blocks - 1), u - lower


def _planes(
    cfg: "Settings",
    overpass: str,
    when: datetime,
    derived: bool,
    y: int,
    x: int,
    h: int,
    w: int,
) -> dict[str, np.ndarray]:
    """All 22 channels of the window at 10 m, untransformed, NaN where invalid."""
    window = RasterWindow(x, y, w, h)
    image = cfg.paths.reference_sentinel2 if derived else cfg.paths.sentinel2
    s2 = _read(image(overpass), window)
    bands = {
        b: np.where(s2[i] == S2_NODATA, np.nan, s2[i] * cfg.sentinel2.reflectance_scale)
        for i, b in enumerate(BANDS)
    }
    planes = {**bands, **spectral_indices(bands)}
    for layer in STATIC_LAYERS:
        planes[layer] = _static(cfg, layer, when.year)[y : y + h, x : x + w]
    shadow = (
        _shadows_at(cfg, when, window) if derived else _read(cfg.paths.shadows(overpass), window)
    )
    for i, name in enumerate(("shadow_building", "shadow_vegetation")):
        planes[name] = np.where(shadow[i] == SHADOW_NODATA, np.nan, shadow[i]).astype(np.float32)
    weather = _weather(cfg, overpass, derived)
    for name in WEATHER_COLUMNS[1:]:
        planes[name] = np.full((h, w), weather[name], dtype=np.float32)
    return {k: np.asarray(v, dtype=np.float32) for k, v in planes.items()}


def _shadows_at(cfg: "Settings", when: datetime, window: RasterWindow) -> np.ndarray:
    """Building and vegetation shadow at any time (reference check): blst.shadows.shadow."""
    from blst.select import area_centre, sun_position
    from blst.shadows import shadow

    azimuth, elevation = sun_position(when, *area_centre(cfg))
    out = []
    for layer in HORIZON_LAYERS:
        vintage = pick(cfg.static.vintages[SOURCE[layer]], when.year)
        out.append(shadow(_read(cfg.paths.static(layer, vintage), window), azimuth, elevation))
    return np.stack(out)


def _inside(cfg: "Settings", row: int, col: int, rows: int, cols: int) -> tuple[int, ...]:
    """Top, left, bottom, right (global 100 m cells) of the window's part inside the area."""
    r0, c0 = grid.offset(cfg, 100)
    height, width = grid.shape(cfg, 100)
    top, left = max(row, r0), max(col, c0)
    bottom, right = min(row + rows, r0 + height), min(col + cols, c0 + width)
    if top >= bottom or left >= right:
        raise ValueError(f"window ({row}, {col}) + {rows} x {cols} cells lies outside the area")
    return top, left, bottom, right


def _pad(part: Window, dy: int, dx: int, rows: int, cols: int) -> Window:
    """part placed dy, dx cells into a window of rows x cols cells that is invalid elsewhere."""

    def place(a: np.ndarray, res: int, fill: float | bool) -> np.ndarray:
        out = np.full((*a.shape[:-2], rows * res, cols * res), fill, a.dtype)
        out[..., dy * res : dy * res + a.shape[-2], dx * res : dx * res + a.shape[-1]] = a
        return out

    return Window(
        channels=place(part.channels, 10, np.nan),
        coarse=place(part.coarse, 10, np.nan),
        target=place(part.target, 1, np.nan),
        valid=place(part.valid, 1, False),
    )


# Per-process caches: whole images (Landsat, static layers, tables) and open file handles.
_CACHE: dict = {}
_FILES: OrderedDict = OrderedDict()


def _read(path: Path, window: RasterWindow) -> np.ndarray:
    """Window read through a per-process LRU of open files (safe across worker processes)."""
    key = (os.getpid(), path)
    if key in _FILES:
        _FILES.move_to_end(key)
    else:
        if not path.exists():
            raise FileNotFoundError(path)
        _FILES[key] = rasterio.open(path)
        if len(_FILES) > _OPEN_FILES:
            _FILES.popitem(last=False)[1].close()
    return _FILES[key].read(window=window)


def landsat(cfg: "Settings", overpass: str) -> np.ndarray:
    """The measured 100 m LST of the area (K, NaN invalid), kept in memory."""
    key = ("landsat", overpass)
    if key not in _CACHE:
        with rasterio.open(cfg.paths.landsat(overpass)) as src:
            _CACHE[key] = src.read(1).astype(np.float32)
    return _CACHE[key]


def _static(cfg: "Settings", layer: str, year: int) -> np.ndarray:
    """A static layer in the vintage valid for the year, whole area, kept in memory."""
    vintage = pick(cfg.static.vintages[SOURCE[layer]], year)
    key = ("static", layer, vintage)
    if key not in _CACHE:
        with rasterio.open(cfg.paths.static(layer, vintage)) as src:
            _CACHE[key] = src.read(1).astype(np.float32)
    return _CACHE[key]


def preload(cfg: "Settings", years: list[int]) -> None:
    """Read the static layers of the years now. Worker processes forked afterwards share them;
    otherwise each worker reads and holds its own copy (73 MB per layer and vintage)."""
    for layer in STATIC_LAYERS:
        for year in years:
            _static(cfg, layer, year)


def _table(path: Path) -> pd.DataFrame:
    key = ("table", path)
    if key not in _CACHE:
        _CACHE[key] = pd.read_parquet(path).set_index("overpass")
    return _CACHE[key]


def _overpass(cfg: "Settings", overpass: str) -> pd.Series:
    return _table(cfg.paths.overpasses).loc[overpass]


def _weather(cfg: "Settings", overpass: str, derived: bool) -> pd.Series:
    return _table(cfg.paths.reference_weather if derived else cfg.paths.weather).loc[overpass]
