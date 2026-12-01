"""The ported urban-structure layer rebuilds the archived release and class review.

Needs the archived bucket copy (``$BLST_ARCHIVE/bucket``: ``evaluation/stadtstruktur/v1``,
``evaluation/stadtstruktur/class-review-v1``, ``boundaries/berlin_landesgrenze.geojson``
and the v3 scene manifest) and skips, naming what is missing, otherwise. No WFS request
is made: the stored source blocks of each vintage stand in for the download.

Checked:
  (a) per vintage 2020-2024: the 100 m share and cell tables, the 1,000 m block shares,
      class prevalence, crosswalk and the written blocks equal the archived files exactly,
      and the vintage section of the QA report equals the archived one;
  (b) the candidate groupings equal the archived ``candidate_groupings.json``;
  (c) the class review: support, crosswalk, mixture and block-sensitivity tables and both
      figures are identical; the two transition tables agree to 1e-12 relative (area sums
      whose summation order is not fixed); the report agrees apart from the two URIs
      (bucket name) and the timestamps.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from blst.data.stadtstruktur import pipeline, review
from blst.data.stadtstruktur.sources import TARGET_CRS, vintage_by_year
from blst.evaluate import archive
from blst.grid import canon_grid_100m

pytestmark = pytest.mark.archive

VINTAGES = (2020, 2021, 2022, 2023, 2024)
MANIFEST = "manifests/v3/2017-2026-cutoff-20260717T235959Z-r2/manifest.parquet"
AOI = "boundaries/berlin_landesgrenze.geojson"
RELEASE = "evaluation/stadtstruktur/v1"
REVIEW = "evaluation/stadtstruktur/class-review-v1"


@pytest.fixture(scope="module")
def bucket() -> Path:
    root = archive.archive_root() / "bucket"
    for rel in (RELEASE, REVIEW, AOI, MANIFEST):
        if not (root / rel).exists():
            pytest.skip(f"archived bucket copy missing: {root / rel} (set BLST_ARCHIVE)")
    return root


def _frames_equal(new: Path, stored: Path, *, rtol: float = 0.0) -> None:
    reader = gpd.read_parquet if new.parent.parent.name == "source" else pd.read_parquet
    a = reader(new).reset_index(drop=True)
    b = reader(stored).reset_index(drop=True)
    if rtol == 0.0:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        return
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=rtol, atol=0.0)


@pytest.mark.parametrize("year", VINTAGES)
def test_vintage_rebuilds_archived_tables(bucket: Path, year: int, tmp_path: Path) -> None:
    release = bucket / RELEASE
    stored_report = json.loads((release / "qa" / "report.json").read_text())
    stored = next(v for v in stored_report["vintages"] if v["vintage"] == year)
    # Parquet stores the CRS as PROJJSON; the WFS frame carried the EPSG code.
    frame = gpd.read_parquet(release / "source" / str(year) / "blocks.parquet").set_crs(
        TARGET_CRS, allow_override=True
    )
    receipt = json.loads((release / "source" / str(year) / "receipt.json").read_text())
    aoi = pipeline._load_aoi(bucket / AOI)
    report = pipeline.build_vintage(
        vintage_by_year(year), frame, receipt, tmp_path, aoi, canon_grid_100m()
    )
    assert report == stored
    for rel in (
        f"grid/100m/{year}/shares.parquet",
        f"grid/100m/{year}/cells.parquet",
        f"grid/1000m/{year}/shares.parquet",
        f"qa/class_prevalence_{year}.parquet",
        f"qa/crosswalk_{year}.parquet",
        f"source/{year}/blocks.parquet",
    ):
        _frames_equal(tmp_path / rel, release / rel)


def test_candidate_groupings_match(bucket: Path) -> None:
    release = bucket / RELEASE
    prevalence = pd.concat(
        [pd.read_parquet(release / "qa" / f"class_prevalence_{y}.parquet") for y in VINTAGES],
        ignore_index=True,
    )
    stored = json.loads((release / "qa" / "candidate_groupings.json").read_text())
    assert json.loads(json.dumps(pipeline._candidate_payload(prevalence))) == stored


def _close(new: object, stored: object, path: str = "") -> None:
    if isinstance(stored, dict):
        assert isinstance(new, dict) and set(new) == set(stored), path
        for key in stored:
            _close(new[key], stored[key], f"{path}/{key}")
    elif isinstance(stored, list):
        assert isinstance(new, list) and len(new) == len(stored), path
        for i, (a, b) in enumerate(zip(new, stored, strict=True)):
            _close(a, b, f"{path}[{i}]")
    elif isinstance(stored, float):
        assert new == pytest.approx(stored, rel=1e-12, abs=0.0), path
    else:
        assert new == stored, path


def test_class_review_rebuilds_archived_review(bucket: Path, tmp_path: Path) -> None:
    out = tmp_path / "review"
    review.build(bucket / RELEASE, bucket / MANIFEST, out, bucket / AOI)
    stored_dir = bucket / REVIEW
    for name in ("support", "crosswalk", "mixture", "block_sensitivity"):
        _frames_equal(out / f"{name}.parquet", stored_dir / f"{name}.parquet")
    for name in ("transitions", "transition_flows"):
        _frames_equal(out / f"{name}.parquet", stored_dir / f"{name}.parquet", rtol=1e-12)
    for svg in ("area_proposal_b_2024.svg", "mixture_by_level_2024.svg"):
        assert (out / "figures" / svg).read_bytes() == (stored_dir / "figures" / svg).read_bytes()
    new = json.loads((out / "report.json").read_text())
    stored = json.loads((stored_dir / "report.json").read_text())
    for key in ("manifest_uri", "source_release_uri"):
        assert new.pop(key).rsplit("/", 3)[-3:] == stored.pop(key).rsplit("/", 3)[-3:]
    _close(new, stored)
    assert np.isfinite(new["reconciliation"][0]["street_gap_m2"])
