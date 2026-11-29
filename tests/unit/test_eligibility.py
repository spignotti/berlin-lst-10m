"""Training eligibility (step 7): strict 100 of 100 support, edge-truncated cells never eligible.

Ported from the old AOI-reporting regressions; the diagnostics and EDA parts were dropped with the
reporting modules they tested (not part of the final process).
"""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from odc.geo.geobox import GeoBox

from blst.data.features.contracts import FEATURE_CHANNELS
from blst.data.inventory import ResolvedScene
from blst.data.training.eligibility import compute_eligibility


def _write_tif(path: Path, data: np.ndarray, transform: Affine) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = data[np.newaxis] if data.ndim == 2 else data
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[1],
        width=array.shape[2],
        count=array.shape[0],
        dtype=array.dtype,
        crs="EPSG:25833",
        transform=transform,
    ) as dst:
        dst.write(array)


def _scene(tmp_path: Path) -> tuple[str, str, str]:
    """Two eligible, one partial-AOI excluded, two exterior excluded, one bad target."""
    transform = Affine(10, 0, 1000, 0, -10, 2000)
    aoi = np.zeros((20, 30), dtype=np.uint8)
    aoi[:, :10] = 1
    aoi[:5, 10:20] = 1
    stack = np.full((len(FEATURE_CHANNELS), 20, 30), np.nan, dtype=np.float32)
    for index, channel in enumerate(FEATURE_CHANNELS):
        assert channel.valid_range is not None
        low, high = channel.valid_range
        stack[index, aoi == 1] = (low + high) / 2
    flag = np.zeros((2, 3), dtype=np.uint8)
    flag[1, 2] = 1
    _write_tif(tmp_path / "data/boundaries/aoi_10m.tif", aoi, transform)
    _write_tif(tmp_path / "features.tif", stack, transform)
    _write_tif(
        tmp_path / "lst.tif", np.full((2, 3), 300, dtype=np.float32), transform * Affine.scale(10)
    )
    _write_tif(tmp_path / "flag.tif", flag, transform * Affine.scale(10))
    return tuple(str(tmp_path / name) for name in ("features.tif", "lst.tif", "flag.tif"))


def _edge_scene(tmp_path: Path, height: int, width: int) -> tuple[str, str, str]:
    transform = Affine(10, 0, 1000, 0, -10, 2000)
    shape100 = ((height + 9) // 10, (width + 9) // 10)
    stack = np.zeros((len(FEATURE_CHANNELS), height, width), dtype=np.float32)
    for index, channel in enumerate(FEATURE_CHANNELS):
        assert channel.valid_range is not None
        low, high = channel.valid_range
        stack[index] = (low + high) / 2
    _write_tif(tmp_path / "features.tif", stack, transform)
    _write_tif(
        tmp_path / "lst.tif", np.full(shape100, 300, np.float32), transform * Affine.scale(10)
    )
    _write_tif(tmp_path / "flag.tif", np.zeros(shape100, np.uint8), transform * Affine.scale(10))
    _write_tif(tmp_path / "aoi.tif", np.ones((height, width), np.uint8), transform)
    return tuple(str(tmp_path / name) for name in ("features.tif", "lst.tif", "flag.tif"))


def _resolved(scene_id: str, paths: tuple[str, str, str]) -> ResolvedScene:
    return ResolvedScene(
        scene_id=scene_id,
        year=2024,
        s2_scene_id="fake",
        geometry_id="",
        landsat_cog=paths[1],
        landsat_flag=paths[2],
        s2_cog="",
        s2_flag="",
        dynamic={},
        static_derived={},
        static_derived_meta={},
        static_sources={},
    )


@pytest.mark.parametrize("height,width", [(10, 15), (15, 10), (15, 15), (3, 7)])
def test_partial_edges_are_never_training_eligible(tmp_path: Path, height: int, width: int) -> None:
    paths = _edge_scene(tmp_path, height, width)
    with rasterio.open(paths[0]) as src:
        grid = GeoBox(src.shape, src.transform, src.crs)
    mask = tmp_path / "feature_valid.tif"
    _write_tif(mask, np.ones((height, width), dtype=np.uint8), grid.transform)
    training = compute_eligibility(
        scene=_resolved("edge", paths), analysis_10=grid, mask_uri=str(mask)
    )
    assert training.errors == []
    assert training.eligible_cells == (height // 10) * (width // 10)
    assert not np.any(training.eligible[training.present < 100])


def test_eligibility_counts_and_support(tmp_path: Path) -> None:
    paths = _scene(tmp_path)
    with rasterio.open(paths[0]) as src:
        grid = GeoBox(src.shape, src.transform, src.crs)
        valid = np.isfinite(src.read()).all(axis=0).astype(np.uint8)
    mask = tmp_path / "feature_valid.tif"
    _write_tif(mask, valid, grid.transform)
    result = compute_eligibility(
        scene=_resolved("local", paths), analysis_10=grid, mask_uri=str(mask)
    )
    assert result.errors == []
    assert result.target_valid_cells == 5
    assert result.eligible_cells == 2
    assert result.support.tolist() == [[100, 50, 0], [100, 0, 0]]
