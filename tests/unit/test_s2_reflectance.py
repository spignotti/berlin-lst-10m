"""Sentinel-2 reflectance harmonization: per-scene BOA offset, scaling and nodata (synthetic)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from affine import Affine
from omegaconf import OmegaConf

from blst.data.ard.contract import contract_for_source
from blst.data.ard.masking import mask_s2
from blst.data.ard.s2_reflectance import (
    resolve_s2_reflectance_scale,
    scale_s2_digital_numbers,
)


def test_s2_scale_pre_and_post_baseline_and_nodata() -> None:
    """Pre-04.00 divides by 10000. Post-04.00 applies -1000 DN. NaN stays NaN."""
    pre = resolve_s2_reflectance_scale({"s2:processing_baseline": "03.01"})
    post = resolve_s2_reflectance_scale(
        {"s2:processing_baseline": "04.00", "s2:boa_add_offset": -1000}
    )
    assert pre.boa_add_offset == 0
    assert post.boa_add_offset == -1000
    pre_scaled = scale_s2_digital_numbers(np.array([5000.0, np.nan], dtype=np.float64), pre)
    post_scaled = scale_s2_digital_numbers(
        np.array([5000.0, 0.0, np.nan, 10500.0], dtype=np.float64),
        post,
    )
    assert pre_scaled[0] == pytest.approx(0.5)
    assert np.isnan(pre_scaled[1])
    assert post_scaled[0] == pytest.approx(0.4)
    assert post_scaled[1] == pytest.approx(0.0)
    assert np.isnan(post_scaled[2])
    assert post_scaled[3] == pytest.approx(0.95)


def test_s2_offset_refuses_a_date_without_metadata() -> None:
    """The acquisition date is not a fallback when baseline and offset are absent."""
    with pytest.raises(ValueError, match="acquisition date"):
        resolve_s2_reflectance_scale({"datetime": "2023-06-01T10:00:00Z"})


def test_s2_schema_versions() -> None:
    """Schema 9 stays the default; the v10 mosaic contract is explicit."""
    assert contract_for_source("sentinel-2-l2a").schema_version == 9
    assert contract_for_source("sentinel-2-l2a", 10).schema_version == 10


def _dataset(data: dict[str, np.ndarray], transform: Affine) -> xr.Dataset:
    ds = xr.Dataset({name: (("y", "x"), values) for name, values in data.items()})
    ds.rio.write_crs("EPSG:25833", inplace=True)
    ds.rio.write_transform(transform, inplace=True)
    return ds


def test_mask_s2_applies_offset_before_clip_and_keeps_fill_nodata() -> None:
    """A clear DN and a fill pixel are scaled with the scene offset inside mask_s2."""
    transform10 = Affine(10, 0, 0, 0, -10, 40)
    transform20 = Affine(20, 0, 0, 0, -20, 40)
    clear = np.full((4, 4), 5000.0, dtype=np.float32)
    scl = np.full((4, 4), 4.0, dtype=np.float32)
    scl[3, 3] = 0
    ds10 = _dataset(
        {"B02": clear, "B03": clear, "B04": clear, "B08": clear, "SCL": scl},
        transform10,
    )
    swir = np.full((2, 2), 5000.0, dtype=np.float32)
    ds20 = _dataset(
        {"B11": swir, "B12": swir, "SCL": np.full((2, 2), 4.0, dtype=np.float32)},
        transform20,
    )
    scale = resolve_s2_reflectance_scale(
        {"s2:processing_baseline": "04.00", "s2:boa_add_offset": -1000}
    )
    masked = mask_s2(ds10, ds20, OmegaConf.create({}), 180.0, 45.0, reflectance=scale)
    assert masked.attrs["s2_reflectance"]["boa_add_offset"] == -1000
    assert float(masked["B02"].values[0, 0]) == pytest.approx(0.4)
    assert np.isnan(masked["B02"].values[3, 3])
