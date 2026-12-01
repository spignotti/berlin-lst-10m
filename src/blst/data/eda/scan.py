"""Per-scene reads of the published Landsat target and the v6 feature stack.

The training release stores cell identity, not LST or channel values. This
module reads those rasters and returns one row per eligible 100 m cell.
It does not write a training artifact. A scene of the closed test split is
refused before its first raster is opened.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import rasterio
from odc.geo.geobox import GeoBox
from rasterio.windows import Window

from blst.contracts import LST_RANGE_K
from blst.data.eda.rules import GAP_CLASSES, KELVIN_OFFSET, require_open_split
from blst.data.features.contracts import FEATURE_SCHEMA_VERSION_V6, feature_schema
from blst.data.features.stack import load_aoi_mask_on_grid
from blst.data.inventory import ResolvedScene
from blst.data.stadtstruktur.sources import BLOCK_CELLS
from blst.data.training.contracts import (
    CANON_GRID_ORIGIN_X,
    CANON_GRID_ORIGIN_Y,
    CELL_SIZE_M,
    cell_id,
)
from blst.data.training.eligibility import (
    EligibilityResult,
    compute_eligibility,
)
from blst.grid import canon_grid_10m, canon_grid_100m, tile_windows, window_offset

_TILE = 2560


@dataclass
class SceneScan:
    """Raster products for one scene."""

    observations: pd.DataFrame
    gap_counts: dict[str, int]
    gap_cells: dict[str, np.ndarray]
    provenance_target_valid: int
    provenance_eligible: int


class GridMismatch(ValueError):
    """A published raster is not on the canonical grid the EDA expects."""


def _origin_shift(grid: GeoBox) -> tuple[int, int]:
    row0 = round((CANON_GRID_ORIGIN_Y - grid.transform.yoff) / CELL_SIZE_M)
    col0 = round((grid.transform.xoff - CANON_GRID_ORIGIN_X) / CELL_SIZE_M)
    return int(row0), int(col0)


def _check_grid(provenance: dict[str, object], grid: GeoBox) -> None:
    recorded = provenance.get("grid")
    if not isinstance(recorded, dict):
        raise ValueError("provenance has no grid")
    shape = recorded.get("shape")
    origin = recorded.get("origin")
    expected = [grid.shape.y, grid.shape.x]
    if shape != expected:
        raise ValueError(f"provenance grid shape {shape} != canonical {expected}")
    if not isinstance(origin, list) or len(origin) != 2:
        raise ValueError("provenance grid origin is missing")
    if abs(float(origin[0]) - grid.transform.xoff) > 1e-6:
        raise ValueError("provenance grid x origin differs from the canonical grid")
    if abs(float(origin[1]) - grid.transform.yoff) > 1e-6:
        raise ValueError("provenance grid y origin differs from the canonical grid")


def _gap_masks(result: EligibilityResult) -> dict[str, np.ndarray]:
    target = result.target_valid
    support = result.support
    present = result.present
    full = present == 100
    return {
        "target_valid_support_100": target & (support == 100) & full,
        "target_valid_support_lt_100": target & (support < 100) & full,
        "target_invalid_support_100": (~target) & (support == 100) & full,
        "edge_lt_100": present < 100,
    }


def _cell_pairs(mask: np.ndarray, row0: int, col0: int) -> np.ndarray:
    local_row, local_col = np.where(mask)
    if local_row.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    pairs = np.empty((local_row.size, 2), dtype=np.int32)
    pairs[:, 0] = local_row + row0
    pairs[:, 1] = local_col + col0
    return pairs


def _feature_means(
    uri: str,
    analysis_10: GeoBox,
    eligible: np.ndarray,
    local_row: np.ndarray,
    local_col: np.ndarray,
) -> np.ndarray:
    """Mean of the 100 valid 10 m pixels in each eligible cell."""
    n_channels = feature_schema(FEATURE_SCHEMA_VERSION_V6).n_channels
    means = np.full((local_row.size, n_channels), np.nan, dtype=np.float64)
    if local_row.size == 0:
        return means
    pairs = zip(local_row, local_col, strict=True)
    index = {(int(row), int(col)): position for position, (row, col) in enumerate(pairs)}
    with rasterio.open(uri) as src:
        if src.count != n_channels:
            raise ValueError(f"{uri} has {src.count} bands, expected {n_channels}")
        column_off, row_off = window_offset(src, analysis_10, 10.0)
        for (r0, c0, r1, c1), _window in tile_windows(analysis_10, _TILE):
            block_row0, block_col0 = r0 // 10, c0 // 10
            block_row1, block_col1 = r1 // 10, c1 // 10
            if block_row1 <= block_row0 or block_col1 <= block_col0:
                continue
            if not np.any(eligible[block_row0:block_row1, block_col0:block_col1]):
                continue
            height = (block_row1 - block_row0) * 10
            width = (block_col1 - block_col0) * 10
            window = Window(c0 + column_off, r0 + row_off, width, height)  # type: ignore[call-arg]
            data = src.read(window=window).astype(np.float64, copy=False)
            if data.shape[1] != height or data.shape[2] != width:
                raise ValueError(f"feature window {data.shape} != {(height, width)}")
            reduced = data.reshape(
                data.shape[0],
                block_row1 - block_row0,
                10,
                block_col1 - block_col0,
                10,
            ).mean(axis=(2, 4))
            hits = np.argwhere(eligible[block_row0:block_row1, block_col0:block_col1])
            for local_y, local_x in hits:
                position = index[(block_row0 + int(local_y), block_col0 + int(local_x))]
                means[position, :] = reduced[:, int(local_y), int(local_x)]
    return means


def _landsat_values(
    uri: str,
    analysis_100: GeoBox,
    local_row: np.ndarray,
    local_col: np.ndarray,
) -> np.ndarray:
    if local_row.size == 0:
        return np.zeros(0, dtype=np.float64)
    with rasterio.open(uri) as src:
        values = src.read(1).astype(np.float64, copy=False)
        column_off, row_off = window_offset(src, analysis_100, 100.0)
    source_row = local_row + row_off
    source_col = local_col + column_off
    if source_row.min() < 0 or source_col.min() < 0:
        raise ValueError("Landsat window does not cover an eligible cell")
    if source_row.max() >= values.shape[0] or source_col.max() >= values.shape[1]:
        raise ValueError("Landsat window does not cover an eligible cell")
    return values[source_row, source_col]


def scan_scene(
    *,
    scene_id: str,
    year: int,
    split: str,
    month: int | None,
    season: str,
    s2_scene_id: str,
    landsat_cog: str,
    landsat_flag: str,
    feature_stack: str,
    feature_valid: str,
    provenance: dict[str, object],
    analysis_10: GeoBox | None = None,
    evaluate_test: bool = False,
) -> SceneScan:
    """Read one scene. Raises when the published grid or a raster does not match.

    Raises:
        ClosedSplitError: ``split`` is ``test`` and ``evaluate_test`` is off. Nothing is read.
    """
    require_open_split(split, evaluate_test)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        return _read_scene(
            scene_id=scene_id,
            year=year,
            split=split,
            month=month,
            season=season,
            s2_scene_id=s2_scene_id,
            landsat_cog=landsat_cog,
            landsat_flag=landsat_flag,
            feature_stack=feature_stack,
            feature_valid=feature_valid,
            provenance=provenance,
            analysis_10=analysis_10,
        )


def _read_scene(
    *,
    scene_id: str,
    year: int,
    split: str,
    month: int | None,
    season: str,
    s2_scene_id: str,
    landsat_cog: str,
    landsat_flag: str,
    feature_stack: str,
    feature_valid: str,
    provenance: dict[str, object],
    analysis_10: GeoBox | None,
) -> SceneScan:
    grid_10 = canon_grid_10m() if analysis_10 is None else analysis_10
    grid_100 = canon_grid_100m() if analysis_10 is None else analysis_10.zoom_out(10)
    _check_grid(provenance, grid_100)
    counts = provenance.get("counts")
    if not isinstance(counts, dict):
        raise ValueError(f"{scene_id}: provenance has no counts")
    resolved = ResolvedScene(
        scene_id=scene_id,
        year=year,
        s2_scene_id=s2_scene_id,
        geometry_id="",
        landsat_cog=landsat_cog,
        landsat_flag=landsat_flag,
        s2_cog="",
        s2_flag="",
        dynamic={},
        static_derived={},
        static_derived_meta={},
        static_sources={},
    )
    result = compute_eligibility(scene=resolved, analysis_10=grid_10, mask_uri=feature_valid)
    if result.errors:
        raise RuntimeError(f"{scene_id}: {result.errors[0]}")
    masks = _gap_masks(result)
    if not np.array_equal(masks["target_valid_support_100"], result.eligible):
        raise RuntimeError(f"{scene_id}: eligibility mask disagrees with the support cross-tab")
    row0, col0 = _origin_shift(grid_100)
    local_row, local_col = np.where(result.eligible)
    lst = _landsat_values(landsat_cog, grid_100, local_row, local_col)
    means = _feature_means(feature_stack, grid_10, result.eligible, local_row, local_col)
    finite = lst[np.isfinite(lst)]
    center = float(finite.mean()) if finite.size else math.nan
    global_row = local_row + row0
    global_col = local_col + col0
    frame = {
        "scene_id": scene_id,
        "year": year,
        "month": -1 if month is None else int(month),
        "season": season,
        "split": split,
        "cell_id": [
            cell_id(int(row), int(col)) for row, col in zip(global_row, global_col, strict=True)
        ],
        "row": global_row.astype(np.int32),
        "col": global_col.astype(np.int32),
        "block_row": (global_row // BLOCK_CELLS).astype(np.int32),
        "block_col": (global_col // BLOCK_CELLS).astype(np.int32),
        "lst_k": lst,
        "lst_c": lst - KELVIN_OFFSET,
        "lst_anomaly_k": lst - center,
    }
    for band, name in enumerate(feature_schema(FEATURE_SCHEMA_VERSION_V6).names):
        frame[name] = means[:, band]
    observations = pd.DataFrame(frame)
    return SceneScan(
        observations=observations,
        gap_counts={name: int(np.count_nonzero(masks[name])) for name in GAP_CLASSES},
        gap_cells={name: _cell_pairs(masks[name], row0, col0) for name in GAP_CLASSES},
        provenance_target_valid=int(counts.get("target_valid_cells", -1)),
        provenance_eligible=int(counts.get("eligible_cells", -1)),
    )


# ── AOI weights and edge records (reporting only) ─────────────────────


def aoi_fraction_on_grid(aoi_mask: str, grid_10: GeoBox) -> np.ndarray:
    """Mean binary AOI support per nested 100 m cell, including partial edges.

    Reuse the feature AOI's nearest-neighbor projection onto the 10 m grid
    before exact 10×10 averaging. Exterior zeroes remain in the denominator
    (including beyond the AOI raster extent); zero is never dropped as nodata
    by an average resampler. Partial bottom/right blocks are padded with
    exterior zeroes, preserving all AOI subpixels with a fixed denominator
    of 100. No feature-valid or training mask is changed.
    """
    mask = load_aoi_mask_on_grid(aoi_mask, grid_10)
    height, width = (mask.shape[0] + 9) // 10, (mask.shape[1] + 9) // 10
    padded = np.zeros((height * 10, width * 10), dtype=bool)
    padded[: mask.shape[0], : mask.shape[1]] = mask
    return padded.reshape(height, 10, width, 10).mean(axis=(1, 3))


def _present_subpixels(height10: int, width10: int) -> np.ndarray:
    """Number of present 10 m subpixels per ceiling-sized 100 m block."""
    rows = np.arange((height10 + 9) // 10)[:, None]
    cols = np.arange((width10 + 9) // 10)[None, :]
    return np.minimum(10, height10 - 10 * rows) * np.minimum(10, width10 - 10 * cols)


def _assert_aligned(feature: GeoBox, landsat: rasterio.DatasetReader) -> None:
    """Require the Landsat grid to be the 100 m parent of the feature grid."""
    left = feature.transform
    right = landsat.transform
    if abs(left.c - right.c) > 1e-3 or abs(left.f - right.f) > 1e-3:
        raise GridMismatch("feature stack and Landsat target origins differ")
    if abs(abs(left.a) * 10 - abs(right.a)) > 1e-2:
        raise GridMismatch("Landsat resolution is not 10x the feature grid")
    if abs(abs(left.e) * 10 - abs(right.e)) > 1e-2:
        raise GridMismatch("Landsat resolution is not 10x the feature grid")


def _target_valid_from_landsat(
    st_path: str,
    flag_path_uri: str,
    *,
    height100: int,
    width100: int,
    feature: GeoBox,
) -> np.ndarray:
    """Read the Landsat target. The 100 m grid is small relative to the 10 m stack."""
    with rasterio.open(st_path) as st_src, rasterio.open(flag_path_uri) as flag_src:
        _assert_aligned(feature, st_src)
        _assert_aligned(feature, flag_src)
        if st_src.height < height100 or st_src.width < width100:
            raise GridMismatch(
                f"Landsat grid {st_src.height}x{st_src.width} is smaller than "
                f"the ceiling feature grid {height100}x{width100}"
            )
        window = Window(0, 0, width100, height100)  # type: ignore[call-arg]
        st = st_src.read(1, window=window).astype(np.float32)
        flag = flag_src.read(1, window=window)
    return (flag == 0) & (st >= LST_RANGE_K[0]) & (st <= LST_RANGE_K[1])


def target_valid_edge_pairs(
    landsat_cog: str,
    landsat_flag: str,
    grid_10: GeoBox,
) -> np.ndarray:
    """Reporting-only (row, col) pairs for target-valid partial boundary cells.

    The edge cross-tab records geometry without target validity. Read the small
    Landsat grid to distinguish valid from invalid edge targets without changing
    training or inventing validity from geometry. Coordinates are relative to
    ``grid_10`` (canonical for the EDA).
    """
    present = _present_subpixels(grid_10.shape.y, grid_10.shape.x)
    if not np.any(present < 100):
        return np.empty((0, 2), dtype=np.int32)
    target = _target_valid_from_landsat(
        landsat_cog,
        landsat_flag,
        height100=present.shape[0],
        width100=present.shape[1],
        feature=grid_10,
    )
    return np.argwhere(target & (present < 100)).astype(np.int32)


__all__ = [
    "GridMismatch",
    "SceneScan",
    "aoi_fraction_on_grid",
    "scan_scene",
    "target_valid_edge_pairs",
]
