"""The new feature-stack contract holds on an archived real stack and the archived ledgers.

Needs local archive files and skips, naming what is missing, otherwise. Archive root:
``$BLST_ARCHIVE`` (default ``~/vertex-runs``), holding
  inference/val-mirror/v6/<scene>/   feature stack + feature_valid of the 2024 validation scene
  inference/state/                   features_v6_ledger.parquet, dynamic_v6_ledger.parquet

Test year 2025 is never used: ledger rows naming 2025 are dropped before anything is counted.

A golden on a training-year scene would need, once, from the features/v6 release: the scene's
feature stack and ``feature_valid`` COG, its Landsat target and flag COG, and the training
release's ``eligibility`` COG and ``scaler.json`` (one scene of a train year, a few hundred MB).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.windows import Window

from blst.data.features.contracts import (
    ALBEDO_WEIGHTS,
    FEATURE_SCHEMA_VERSION_V6,
    feature_schema,
)

pytestmark = pytest.mark.archive

SCENE = "LC09_L2SP_193023_20240629_02_T1"
_YEAR = re.compile(r"(?<!\d)(20\d{2})(?:\d{4})?(?!\d)")


def _root() -> Path:
    return Path(os.environ.get("BLST_ARCHIVE", Path.home() / "vertex-runs")).expanduser()


def _need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"archive file missing: {path} (set BLST_ARCHIVE)")
    return path


def _non_test_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop every row that names the test year 2025 in any text column."""
    text = frame.astype(str).agg(" ".join, axis=1)
    return frame[~text.str.contains("2025")]


@pytest.fixture(scope="module")
def stack():
    base = _need(_root() / "inference" / "val-mirror" / "v6" / SCENE)
    tif, valid = _need(base / f"{SCENE}.tif"), _need(base / f"{SCENE}.feature_valid.tif")
    with rasterio.open(tif) as src:
        h, w = src.height, src.width
        win = Window(w // 2 - 200, h // 2 - 200, 400, 400)
        desc, data = src.descriptions, src.read(window=win)
    with rasterio.open(valid) as src:
        mask = src.read(1, window=win)
    return desc, data, mask


def test_archived_stack_matches_the_v6_contract(stack):
    desc, data, mask = stack
    schema = feature_schema(FEATURE_SCHEMA_VERSION_V6)
    assert tuple(desc) == schema.names
    assert data.dtype == np.float32 and data.shape[0] == schema.n_channels
    assert set(np.unique(mask)) <= {0, 1}
    # feature_valid = every channel finite and inside its declared range
    ok = np.ones(mask.shape, bool)
    for arr, spec in zip(data, schema.channels, strict=True):
        ok &= np.isfinite(arr)
        if spec.valid_range is not None:
            lo, hi = spec.valid_range
            ok &= (arr >= lo) & (arr <= hi)
    assert not np.any((mask == 1) & ~ok)
    assert mask.sum() > 0


def test_archived_indices_and_albedo_recompute(stack):
    desc, data, mask = stack
    by = {name: data[i].astype(np.float64) for i, name in enumerate(desc)}
    sel = mask == 1
    b = lambda n: by[n][sel]  # noqa: E731
    np.testing.assert_allclose(
        b("ndvi"), (b("B08") - b("B04")) / (b("B08") + b("B04")), rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        b("ndwi_mcfeeters"), (b("B03") - b("B08")) / (b("B03") + b("B08")), rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        b("ndbi"), (b("B11") - b("B08")) / (b("B11") + b("B08")), rtol=0, atol=1e-5
    )
    bands = ("B02", "B03", "B04", "B08", "B11", "B12")
    albedo = sum(w * b(n) for w, n in zip(ALBEDO_WEIGHTS, bands, strict=True))
    np.testing.assert_allclose(b("s2_broadband_albedo"), albedo, rtol=0, atol=1e-5)


def test_archived_era5_is_a_scene_value(stack):
    desc, data, mask = stack
    for i, name in enumerate(desc):
        if name in ("t2m_scene", "ssrd_scene", "wind_speed_10m_scene", "tp_0_72h"):
            vals = np.unique(data[i][mask == 1])
            assert vals.size == 1, name


def test_archived_ledgers_without_the_test_year():
    state = _need(_root() / "inference" / "state")
    for name in ("features_v6_ledger", "dynamic_v6_ledger"):
        rows = _non_test_rows(pd.read_parquet(_need(state / f"{name}.parquet")))
        assert len(rows) > 0, name
        assert {"item_id", "status", "config_hash", "output_uri"} <= set(rows.columns)
        assert rows["config_hash"].str.fullmatch(r"[0-9a-f]{16,64}").all(), name
        assert set(rows["status"]) <= {"done", "failed", "pending", "skipped", "running"}
