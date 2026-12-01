"""The ported EDA agrees with the archived EDA v3 where the archive holds the inputs.

Needs the archived bucket copy under ``$BLST_ARCHIVE/bucket`` (``training/v3``: manifest, cells,
scaler, and per scene ``provenance.json`` and the 100 m eligibility mask; the v4 scene manifest;
``evaluation/stadtstruktur/v1``; ``boundaries/aoi_10m.tif``) and the archived EDA output
``$BLST_ARCHIVE/analysis/methodik-belege/eda-v3``. It skips, naming what is missing, otherwise.
No network, no raster of Landsat or of a feature stack.

The 2025 test year is never read. Every archived table is read through a Parquet filter that
drops ``split == test``, ``year == 2025`` and the pooled ``all`` grain (which sums over the
test year) before any row reaches memory as a frame; only scenes of the open splits are opened;
the archived summary's ``population`` block is dropped unread. The recomputation uses the
closed run (``evaluate_test`` off), so it contains no test row either.

Checked, per scene or per row. Every comparison is exact (bitwise equal floats); no tolerance
was needed:
  (a) inventory, exclusion and coverage tables rebuilt from the archived manifest, cell index,
      v4 acquisition calendar and urban-structure lattice equal the archived rows of the open
      splits and years (pooled ``all`` rows skipped: they include the test year);
  (b) the class support table (areas, labels, roles, sparse flags) rebuilt from the archived
      shares equals the archived rows; the two count columns are compared for the vintages
      2020-2023 only, because vintage 2024 also holds the 2025 scenes;
  (c) per open scene, the 100 m eligibility mask read the way the scan reads it gives the
      archived cell index (row, col, cell id), the manifest count, the provenance counts
      and the archived gap record, and the grid recorded in the provenance matches the
      canonical grid;
  (d) per open scene, the AOI-weighted eligible counts of ``eligibility_summary`` on the AOI
      fraction equal the archived ``eligibility_rates`` scene rows;
  (e) the fixed part of ``summary.json`` (release id, roots, policy hash, proposal B
      fingerprint, rules, data gaps) equals the archived one.

Not checked, because the inputs are not in the archive: the LST, feature, neighbour, block,
hot/cold, correlation and urban-structure LST/feature tables (they need the Landsat COGs and
the feature stacks), the target-valid counts of ``eligibility_rates``, and the patch
acceptance table (no patch index). Those functions are covered by the unit tests only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest
import rasterio

from blst.data.eda import frames, load, pipeline
from blst.data.eda.rules import Roots
from blst.data.eda.scan import _cell_pairs, _check_grid, _origin_shift, aoi_fraction_on_grid
from blst.data.training.contracts import cell_id
from blst.data.training.paths import eligibility_cog, eligibility_provenance
from blst.evaluate import archive
from blst.grid import canon_grid_10m, canon_grid_100m

pytestmark = pytest.mark.archive

MANIFEST_V4 = "manifests/v4/2017-2026-cutoff-20260717T235959Z/manifest.parquet"
EDA = "analysis/methodik-belege/eda-v3"
STADT = "evaluation/stadtstruktur/v1"
NEEDED = (
    "training/v3/manifest.parquet",
    "training/v3/cells.parquet",
    "training/v3/scaler.json",
    MANIFEST_V4,
    f"{STADT}/grid/100m/2024/cells.parquet",
    "boundaries/aoi_10m.tif",
)
TABLES = (
    "inventory_by_split_year_season",
    "exclusions",
    "coverage_cells",
    "stadtstruktur_support",
    "eligibility_rates",
    "eligibility_gap",
)


@pytest.fixture(scope="module")
def bucket() -> Path:
    root = archive.archive_root()
    missing = [str(root / "bucket" / rel) for rel in NEEDED if not (root / "bucket" / rel).exists()]
    missing += [
        str(root / EDA / "tables" / f"{name}.parquet")
        for name in TABLES
        if not (root / EDA / "tables" / f"{name}.parquet").exists()
    ]
    if not (root / EDA / "summary.json").exists():
        missing.append(str(root / EDA / "summary.json"))
    if missing:
        pytest.skip(f"archived EDA inputs missing: {missing[0]} (set BLST_ARCHIVE)")
    return root / "bucket"


@pytest.fixture(scope="module")
def eda_dir(bucket: Path) -> Path:
    return bucket.parent / EDA


def _open_rows(path: Path, *, columns: list[str] | None = None) -> pd.DataFrame:
    """Archived rows that do not involve the test year; the filter runs inside the read.

    A row is dropped if its split is ``test``, its year is 2025 or its grain is the pooled
    ``all`` (which sums over every split). Null identity values stay: they mark pooled rows
    of a coarser grain that do not involve a test split or year.
    """
    dataset = ds.dataset(path)
    names = set(dataset.schema.names)
    expression = None
    for name, value in (("split", "test"), ("year", 2025), ("grain", "all")):
        if name in names:
            part = ds.field(name).is_null() | (ds.field(name) != value)
            expression = part if expression is None else expression & part
    return dataset.to_table(columns=columns, filter=expression).to_pandas()


def _keyed(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for key in keys:
        out[key] = [
            "<NA>"
            if pd.isna(v)
            else str(int(v))
            if isinstance(v, float | int | np.integer)
            else str(v)
            for v in out[key]
        ]
    return out.sort_values(keys).reset_index(drop=True)


def _assert_rows_equal(new: pd.DataFrame, stored: pd.DataFrame, keys: list[str]) -> None:
    columns = [c for c in stored.columns if c in new.columns]
    assert set(columns) == set(stored.columns), set(stored.columns) - set(new.columns)
    a, b = _keyed(new[columns], keys), _keyed(stored[columns], keys)
    assert len(a) == len(b), (len(a), len(b))
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)


@pytest.fixture(scope="module")
def closed_inputs(bucket: Path) -> dict[str, pd.DataFrame]:
    training = str(bucket / "training" / "v3")
    manifest = load.training_manifest(training)
    assert "test" not in set(manifest["split"])
    cells = load.training_cells(training)
    assert "test" not in set(cells["split"])
    calendar = load.acquisition_calendar(str(bucket / MANIFEST_V4), manifest["scene_id"])
    inside = load.inside_cells(str(bucket / STADT))
    return {"manifest": manifest, "cells": cells, "calendar": calendar, "inside": inside}


@pytest.fixture(scope="module")
def rebuilt(closed_inputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    tables = pipeline.manifest_tables(
        closed_inputs["manifest"],
        closed_inputs["cells"],
        closed_inputs["calendar"],
        closed_inputs["inside"],
        pd.DataFrame({"scene_id": pd.Series(dtype=str)}),
    )
    return {name.removesuffix(".parquet"): frame for name, frame in tables.items()}


# ── (a) manifest-derived tables ──────────────────────────────────────


def test_inventory_equals_archived_rows_of_the_open_splits(
    rebuilt: dict[str, pd.DataFrame], eda_dir: Path
) -> None:
    stored = _open_rows(eda_dir / "tables" / "inventory_by_split_year_season.parquet")
    new = rebuilt["inventory_by_split_year_season"]
    new = new[new["grain"] != "all"]
    assert len(stored) > 20 and set(stored["grain"]) >= {"split_year_season", "split_year"}
    _assert_rows_equal(new, stored, ["grain", "split", "year", "season"])


def test_exclusions_equal_archived_rows_of_the_open_splits(
    rebuilt: dict[str, pd.DataFrame], eda_dir: Path
) -> None:
    stored = _open_rows(eda_dir / "tables" / "exclusions.parquet")
    assert len(stored) > 0
    _assert_rows_equal(rebuilt["exclusions"], stored, ["exclusion_reason", "split", "year"])


def test_coverage_equals_archived_per_year_rows(
    rebuilt: dict[str, pd.DataFrame], eda_dir: Path
) -> None:
    stored = _open_rows(eda_dir / "tables" / "coverage_cells.parquet")
    assert set(stored["grain"]) == {"year"}
    new = rebuilt["coverage_cells"]
    _assert_rows_equal(new[new["grain"] == "year"], stored, ["grain", "year"])


# ── (b) class support ────────────────────────────────────────────────


def test_support_table_equals_archived_rows(
    bucket: Path, closed_inputs: dict[str, pd.DataFrame], eda_dir: Path
) -> None:
    shares = load.stadtstruktur_shares(str(bucket / STADT))
    observations = closed_inputs["cells"][["scene_id", "year", "row", "col"]]
    new = frames.support_table(shares, observations)
    path = eda_dir / "tables" / "stadtstruktur_support.parquet"
    keys = ["level", "class_id", "vintage"]
    counts = ["n_unique_eligible_cells", "n_observations"]
    schema = ds.dataset(path).schema.names
    # Vintage 2024 also holds the 2025 scenes: its two count columns are never read.
    stored_areas = ds.dataset(path).to_table(columns=[c for c in schema if c not in counts])
    stored_areas = stored_areas.to_pandas()
    area_columns = [c for c in new.columns if c not in counts]
    _assert_rows_equal(new[area_columns], stored_areas, keys)
    stored_counts = ds.dataset(path).to_table(
        columns=[*keys, *counts], filter=ds.field("vintage") != 2024
    )
    _assert_rows_equal(
        new[new["vintage"] != 2024][[*keys, *counts]], stored_counts.to_pandas(), keys
    )


# ── (c) + (d) per-scene masks ────────────────────────────────────────


@pytest.fixture(scope="module")
def mask_scenes(bucket: Path, closed_inputs: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Eligible 100 m masks of the published open-split scenes (never a test scene)."""
    manifest = closed_inputs["manifest"]
    selected = pipeline.scenes_to_scan(manifest)
    root = str(bucket / "training" / "v3")
    masks = {}
    for scene in selected["scene_id"].astype(str):
        with rasterio.open(eligibility_cog(root, scene)) as src:
            masks[scene] = src.read(1) == 1
    return masks


def test_scan_coordinates_reproduce_the_archived_cell_index(
    bucket: Path, closed_inputs: dict[str, pd.DataFrame], mask_scenes: dict[str, np.ndarray]
) -> None:
    root = str(bucket / "training" / "v3")
    manifest = closed_inputs["manifest"].set_index("scene_id")
    cells = closed_inputs["cells"]
    by_scene = {scene: part for scene, part in cells.groupby("scene_id")}
    grid_100 = canon_grid_100m()
    row0, col0 = _origin_shift(grid_100)
    assert (row0, col0) == (0, 0)
    assert len(mask_scenes) > 200
    for scene, mask in mask_scenes.items():
        assert mask.shape == (grid_100.shape.y, grid_100.shape.x)
        provenance = json.loads(Path(eligibility_provenance(root, scene)).read_text())
        _check_grid(provenance, grid_100)
        pairs = _cell_pairs(mask, row0, col0)
        expected = int(manifest.loc[scene, "eligible_cells"])
        assert len(pairs) == expected == provenance["counts"]["eligible_cells"], scene
        if not expected:
            assert scene not in by_scene
            continue
        stored = by_scene[scene].sort_values(["row", "col"])
        assert pairs[:, 0].tolist() == stored["row"].tolist(), scene
        assert pairs[:, 1].tolist() == stored["col"].tolist(), scene
        ids = [cell_id(int(r), int(c)) for r, c in pairs]
        assert ids == stored["cell_id"].astype(str).tolist(), scene


def test_gap_records_agree_with_masks_and_provenance(
    bucket: Path, eda_dir: Path, mask_scenes: dict[str, np.ndarray]
) -> None:
    root = str(bucket / "training" / "v3")
    stored = _open_rows(eda_dir / "tables" / "eligibility_gap.parquet")
    assert set(stored["scene_id"]) == set(mask_scenes)
    for record in stored.itertuples(index=False):
        provenance = json.loads(Path(eligibility_provenance(root, record.scene_id)).read_text())
        assert record.provenance_eligible == provenance["counts"]["eligible_cells"]
        assert record.provenance_target_valid == provenance["counts"]["target_valid_cells"]
        assert record.target_valid_support_100 == int(mask_scenes[record.scene_id].sum())


def test_aoi_weighted_eligible_counts_equal_archived_scene_rows(
    bucket: Path, eda_dir: Path, mask_scenes: dict[str, np.ndarray]
) -> None:
    fraction = aoi_fraction_on_grid(str(bucket / "boundaries" / "aoi_10m.tif"), canon_grid_10m())
    stored = _open_rows(eda_dir / "tables" / "eligibility_rates.parquet")
    stored = stored[stored["grain"] == "scene"].set_index("scene_id")
    assert set(stored.index) == set(mask_scenes)
    for scene, mask in mask_scenes.items():
        # Target validity needs the Landsat COG; eligible cells are target-valid by definition.
        counted = frames.eligibility_summary(mask, mask, fraction)
        row = stored.loc[scene]
        assert counted["eligible_cells"] == row["eligible_cells"], scene
        assert counted["eligible_aoi_effective_cells"] == row["eligible_aoi_effective_cells"], scene
        rectangle = counted["full_rectangle"]
        assert isinstance(rectangle, dict)
        assert rectangle["eligible_cells"] == row["full_rectangle_eligible_cells"], scene


# ── (e) summary ──────────────────────────────────────────────────────


def test_fixed_summary_fields_equal_the_archived_summary(bucket: Path, eda_dir: Path) -> None:
    stored = json.loads((eda_dir / "summary.json").read_text())
    for unread in ("population", "n_scenes_scanned"):
        stored.pop(unread)  # counts over all splits: dropped unread
    scaler = load.scaler_payload(str(bucket / "training" / "v3"))
    roots = Roots(
        training=stored["training_root"],
        features=stored["features_root"],
        stadtstruktur=stored["stadtstruktur_root"],
        patch_index=stored["patch_index_root"],
        v3_manifest=stored["v3_manifest"],
        aoi_mask="unused",
        output="unused",
    )
    new = pipeline.summary_payload(
        roots=roots,
        release_id="eda-v3",
        evaluate_test=True,  # the archived run described every split
        scaler=scaler,
        population={},
        data_gaps=pipeline.fixed_data_gaps(True),
        n_scenes_scanned=0,
        tables=stored["tables"],
        git_commit=stored["git_commit"],
    )
    assert stored.pop("expected_v3_config_hash") is None  # v2 relic, not written any more
    for key in ("population", "n_scenes_scanned", "data_gaps"):
        new.pop(key)
    new.pop("evaluate_test")  # new field: the archived run had no opt-in
    assert new == {k: v for k, v in stored.items() if k != "data_gaps"}
    archived_gaps = json.loads((eda_dir / "summary.json").read_text())["data_gaps"]
    assert archived_gaps[: len(pipeline.fixed_data_gaps(True))] == pipeline.fixed_data_gaps(True)
