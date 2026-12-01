"""The EDA never opens the 2025 test split unless ``evaluate_test`` is set.

A synthetic release (two train scenes, one validation, one test, one empty, one 2026 reserve)
is run end to end with the raster scan replaced by a recorder. The closed run must not select,
read, scan, count or write anything of the test scene, even when stale test files of an earlier
opt-in run sit in the output directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from blst.data.ard import publish_guard
from blst.data.eda import cli, load, pipeline
from blst.data.eda.rules import (
    ClosedSplitError,
    Roots,
    eval_splits,
    evaluate_test_from_options,
    require_open_split,
    without_closed_splits,
)
from blst.data.eda.scan import SceneScan, scan_scene
from blst.data.eda.validate import closed_run_failures, validate
from blst.data.features.contracts import FEATURE_SCHEMA_VERSION_V6, feature_schema
from blst.data.stadtstruktur.class_review import PROPOSAL_B
from blst.data.training.contracts import cell_id, v6_training_policy_hash
from blst.model.guards import evaluate_test_from_config

CHANNELS = list(feature_schema(FEATURE_SCHEMA_VERSION_V6).names)
SIDE = 8
V6_HASH = "synthetic-v6-hash"
#            scene, year, split, status, eligible, reason
SCENES = [
    ("A", 2022, "train", "published", 40, ""),
    ("B", 2023, "train", "published", 36, ""),
    ("V", 2024, "validation", "published", 36, ""),
    ("T", 2025, "test", "published", 30, ""),
    ("N", 2021, "train", "excluded", 0, "no_eligible_cells"),
    ("I", 2026, "inference", "excluded", 0, "inference_deferred"),
]


def _typ_of(group: str) -> int:
    return next(typ for typ, value in PROPOSAL_B.items() if value == group)


def _observations(scene: str, year: int, split: str, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = np.arange(n)
    row, col = index // SIDE, index % SIDE
    frame = pd.DataFrame(
        {
            "scene_id": scene,
            "year": year,
            "month": 7,
            "season": "JJA",
            "split": split,
            "cell_id": [cell_id(int(r), int(c)) for r, c in zip(row, col, strict=True)],
            "row": row.astype(np.int32),
            "col": col.astype(np.int32),
            "block_row": 0,
            "block_col": 0,
            "lst_k": 300.0 + rng.normal(size=n),
        }
    )
    frame["lst_c"] = frame["lst_k"] - 273.15
    frame["lst_anomaly_k"] = frame["lst_k"] - frame["lst_k"].mean()
    for channel in CHANNELS:
        frame[channel] = rng.normal(size=n)
    return frame


@pytest.fixture
def release(tmp_path: Path) -> Roots:
    base = tmp_path / "data"
    training = base / "training" / "v3"
    stadt = base / "evaluation" / "stadtstruktur" / "v1"
    index = base / "training" / "patch-index" / "v3"
    training.mkdir(parents=True)
    index.mkdir(parents=True)
    manifest = pd.DataFrame(
        [
            {
                "scene_id": scene,
                "year": year,
                "sensor": "LC08",
                "s2_scene_id": f"s2-{scene}",
                "split": split,
                "status": status,
                "eligible_cells": eligible,
                "exclusion_reason": reason,
                "feature_stack": f"stack-{scene}",
                "feature_valid": f"valid-{scene}",
                "eligibility_mask": f"mask-{scene}",
            }
            for scene, year, split, status, eligible, reason in SCENES
        ]
    )
    manifest.to_parquet(training / "manifest.parquet", index=False)
    cells = pd.concat(
        [
            _observations(scene, year, split, eligible, 1)[
                ["scene_id", "year", "split", "cell_id", "row", "col"]
            ]
            for scene, year, split, _status, eligible, _reason in SCENES
            if eligible
        ],
        ignore_index=True,
    )
    cells.to_parquet(training / "cells.parquet", index=False)
    policy = v6_training_policy_hash(V6_HASH)
    (training / "scaler.json").write_text(
        json.dumps({"policy_hash": policy, "v3_config_hash": V6_HASH, "transform_policy": "z"})
    )
    for scene, *_ in SCENES:
        (training / scene).mkdir()
        provenance = {"inputs": {"landsat_cog": "x", "landsat_flag": "x", "feature_valid": "x"}}
        (training / scene / "provenance.json").write_text(json.dumps(provenance))
    pd.DataFrame({"scene_id": ["A", "A", "V", "T"], "patch": [0, 1, 0, 0]}).to_parquet(
        index / "patch_index.parquet", index=False
    )
    lattice = [(r, c) for r in range(SIDE) for c in range(SIDE)]
    for year in (2020, 2021, 2022, 2023, 2024):
        grid = stadt / "grid" / "100m" / str(year)
        grid.mkdir(parents=True)
        ids = [cell_id(r, c) for r, c in lattice]
        pd.DataFrame(
            {"cell_id": ids, "row": [r for r, _ in lattice], "col": [c for _, c in lattice]}
        ).assign(inside_aoi=True).to_parquet(grid / "cells.parquet", index=False)
        shares = []
        for (r, c), ident in zip(lattice, ids, strict=True):
            for group, area in (("forest", 4000.0), ("water", 2000.0), ("construction", 4000.0)):
                shares.append(
                    {
                        "cell_id": ident,
                        "row": r,
                        "col": c,
                        "typ": _typ_of(group),
                        "ststrnr": 1,
                        "ststrname": "street",
                        "area_m2": area,
                    }
                )
        pd.DataFrame(shares).to_parquet(grid / "shares.parquet", index=False)
    calendar = base / "v4.parquet"
    pd.DataFrame(
        {
            "scene_id": [scene for scene, *_ in SCENES],
            "role": "anchor",
            "acquisition_datetime": "2022-07-01T10:00:00Z",
        }
    ).to_parquet(calendar, index=False)
    return Roots(
        training=str(training),
        features="unused-features-root",
        stadtstruktur=str(stadt),
        patch_index=str(index),
        v3_manifest=str(calendar),
        aoi_mask="unused-aoi",
        output=str(tmp_path / "published"),
    )


class Recorder:
    """Stands in for the raster scan and records what the run asked for."""

    def __init__(self) -> None:
        self.scanned: list[str] = []
        self.splits: list[str] = []
        self.read: list[str] = []


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    rec = Recorder()
    by_scene = {scene: (year, split, n) for scene, year, split, _s, n, _r in SCENES}

    def fake_scan(**kwargs: object) -> SceneScan:
        scene, split = str(kwargs["scene_id"]), str(kwargs["split"])
        # The real scan_scene refuses the closed split first; keep that behaviour.
        require_open_split(split, bool(kwargs["evaluate_test"]))
        rec.scanned.append(scene)
        rec.splits.append(split)
        year, _split, n = by_scene[scene]
        frame = _observations(scene, year, split, n, 7)
        pairs = frame[["row", "col"]].to_numpy(dtype=np.int32)
        empty = np.zeros((0, 2), dtype=np.int32)
        cells = {
            "target_valid_support_100": pairs,
            "target_valid_support_lt_100": empty,
            "target_invalid_support_100": empty,
            "edge_lt_100": empty,
        }
        return SceneScan(
            observations=frame,
            gap_counts={name: len(value) for name, value in cells.items()},
            gap_cells=cells,
            provenance_target_valid=n,
            provenance_eligible=n,
        )

    real_read_json = pipeline.read_json

    def spy_read_json(uri: str) -> dict[str, object]:
        rec.read.append(uri)
        return real_read_json(uri)

    monkeypatch.setattr(pipeline, "scan_scene", fake_scan)
    monkeypatch.setattr(pipeline, "read_json", spy_read_json)
    monkeypatch.setattr(pipeline, "aoi_fraction_on_grid", lambda *_: np.ones((SIDE, SIDE)))
    monkeypatch.setattr(
        pipeline, "target_valid_edge_pairs", lambda *_: np.zeros((0, 2), dtype=np.int32)
    )
    return rec


def _run(release: Roots, out: Path, **options: object) -> None:
    pipeline.run(pipeline.RunOptions(output_dir=out, roots=release, **options))  # type: ignore[arg-type]


def _tables(out: Path) -> dict[str, pd.DataFrame]:
    return {p.name: pd.read_parquet(p) for p in sorted((out / "tables").glob("*.parquet"))}


# ── the closed run ───────────────────────────────────────────────────


def test_closed_run_never_touches_the_test_scene(
    release: Roots, recorder: Recorder, tmp_path: Path
) -> None:
    out = tmp_path / "eda"
    # Stale files of an earlier opt-in run: reading them would crash on the garbage.
    (out / "observations").mkdir(parents=True)
    (out / "gaps").mkdir()
    (out / "observations" / "T.parquet").write_bytes(b"not parquet")
    (out / "gaps" / "T.json").write_text("not json")
    (out / "gaps" / "T.npz").write_bytes(b"not npz")

    _run(release, out)

    assert sorted(recorder.scanned) == ["A", "B", "N", "V"]
    assert set(recorder.splits) == {"train", "validation"}
    assert recorder.read
    assert all(Path(uri).parent.name != "T" for uri in recorder.read)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["evaluate_test"] is False
    assert summary["population"]["n_observations"] == 40 + 36 + 36
    for name, table in _tables(out).items():
        if "split" in table.columns:
            assert "test" not in set(table["split"].astype(str)), name
        if "year" in table.columns:
            assert 2025 not in set(pd.to_numeric(table["year"], errors="coerce").dropna()), name
    audit = pd.read_parquet(out / "audit" / "manifest.parquet")
    assert "T" not in set(audit["scene_id"])
    inventory = _tables(out)["inventory_by_split_year_season.parquet"]
    pooled = inventory[inventory["grain"] == "all"].iloc[0]
    assert pooled["n_scenes"] == 5  # the test scene is not counted
    patches = _tables(out)["patch_acceptance.parquet"]
    assert patches[patches["grain"] == "all"].iloc[0]["n_patches"] == 3
    assert closed_run_failures(out) == []
    assert validate(out, f"{release.training}/manifest.parquet", release.training) == []


def test_opt_in_run_scans_and_reports_the_test_scene(
    release: Roots, recorder: Recorder, tmp_path: Path
) -> None:
    out = tmp_path / "eda-open"
    _run(release, out, evaluate_test=True)
    assert "T" in recorder.scanned and "test" in recorder.splits
    summary = json.loads((out / "summary.json").read_text())
    assert summary["evaluate_test"] is True
    assert summary["population"]["n_observations"] == 40 + 36 + 36 + 30
    gap = _tables(out)["eligibility_gap.parquet"]
    assert "test" in set(gap["split"])
    assert validate(out, f"{release.training}/manifest.parquet", release.training) == []
    # The validator trusts the summary only in one direction: a closed claim is checked.
    summary["evaluate_test"] = False
    (out / "summary.json").write_text(json.dumps(summary))
    failures = validate(out, f"{release.training}/manifest.parquet", release.training)
    assert any("test-split rows but the run was closed" in item for item in failures)
    assert any("test-year rows but the run was closed" in item for item in failures)


def test_tables_only_run_is_closed_too(release: Roots, recorder: Recorder, tmp_path: Path) -> None:
    out = tmp_path / "eda-tables"
    _run(release, out, tables_only=True)
    assert recorder.scanned == []
    assert closed_run_failures(out) == []
    assert not (out / "observations").exists()


def test_a_summary_without_the_key_counts_as_closed(release: Roots, tmp_path: Path) -> None:
    """An archived summary has no ``evaluate_test``: it is checked as closed (missing = false)."""
    out = tmp_path / "old"
    (out / "tables").mkdir(parents=True)
    pd.DataFrame({"split": ["train", "test"], "year": [2020, 2025]}).to_parquet(
        out / "tables" / "x.parquet"
    )
    (out / "summary.json").write_text("{}")
    failures = validate(out, "unused", release.training)
    assert any("x.parquet has test-split rows" in item for item in failures)


def test_closed_upload_refuses_a_directory_built_with_the_opt_in(
    release: Roots, recorder: Recorder, tmp_path: Path
) -> None:
    out = tmp_path / "eda-open"
    _run(release, out, evaluate_test=True)
    target = tmp_path / "published"
    with pytest.raises(ClosedSplitError):
        _run(release, out, upload_only=True, upload_uri=str(target))
    _run(release, out, upload_only=True, upload_uri=str(target), evaluate_test=True)
    assert (target / "summary.json").exists()


# ── the guards on their own ──────────────────────────────────────────


@pytest.mark.parametrize("options", [{}, {"evaluate_test": True}, {"evaluate_test": False}])
def test_evaluate_test_reads_like_the_training_guard(options: dict[str, object]) -> None:
    assert evaluate_test_from_options(options) == evaluate_test_from_config(
        OmegaConf.create(options)
    )
    assert evaluate_test_from_options(None) is False


@pytest.mark.parametrize("bad", ["true", 1, None])
def test_evaluate_test_must_be_a_bool(bad: object) -> None:
    with pytest.raises(ValueError, match="must be a bool"):
        evaluate_test_from_options({"evaluate_test": bad})
    with pytest.raises(ValueError, match="must be a bool"):
        evaluate_test_from_config(OmegaConf.create({"evaluate_test": bad}))


def test_split_helpers() -> None:
    assert eval_splits() == frozenset({"train", "validation"})
    assert eval_splits(True) == frozenset({"train", "validation", "test"})
    require_open_split("validation")
    require_open_split("test", True)
    with pytest.raises(ClosedSplitError):
        require_open_split("test")
    frame = pd.DataFrame({"split": ["train", "test", "validation"], "v": [1, 2, 3]})
    assert without_closed_splits(frame)["v"].tolist() == [1, 3]
    assert without_closed_splits(frame, True)["v"].tolist() == [1, 2, 3]
    assert without_closed_splits(pd.DataFrame({"v": [1]})).equals(pd.DataFrame({"v": [1]}))


def test_scan_scene_refuses_the_test_split_before_opening_a_raster() -> None:
    with pytest.raises(ClosedSplitError):
        scan_scene(
            scene_id="T",
            year=2025,
            split="test",
            month=7,
            season="JJA",
            s2_scene_id="s2",
            landsat_cog="does-not-exist.tif",
            landsat_flag="does-not-exist.tif",
            feature_stack="does-not-exist.tif",
            feature_valid="does-not-exist.tif",
            provenance={},
        )


def test_scan_one_refuses_a_test_row_without_touching_disk(tmp_path: Path) -> None:
    row = pd.Series({"scene_id": "T", "year": 2025, "split": "test"})
    with pytest.raises(ClosedSplitError):
        pipeline._scan_one(tmp_path / "eda", row, pd.DataFrame(), "unused-root")
    assert not (tmp_path / "eda").exists()


def test_scene_selection_keeps_only_open_splits(release: Roots) -> None:
    full = pd.read_parquet(f"{release.training}/manifest.parquet")
    assert list(pipeline.scenes_to_scan(full)["scene_id"]) == ["A", "B", "N", "V"]
    assert list(pipeline.scenes_to_scan(full, True)["scene_id"]) == ["A", "B", "N", "T", "V"]


def test_loaders_filter_before_the_frame_is_returned(release: Roots) -> None:
    closed = load.training_manifest(release.training)
    assert "test" not in set(closed["split"])
    assert "test" in set(load.training_manifest(release.training, True)["split"])
    assert "test" not in set(load.training_cells(release.training)["split"])
    assert "test" in set(load.training_cells(release.training, True)["split"])
    scenes = list(closed["scene_id"])
    patches = load.patch_index(release.patch_index, scenes)
    assert set(patches["scene_id"]) == {"A", "V"}
    calendar = load.acquisition_calendar(release.v3_manifest, ["A", "V"])
    assert sorted(calendar["scene_id"]) == ["A", "V"]
    assert set(calendar["season"]) == {"JJA"}


# ── command line ─────────────────────────────────────────────────────


def test_cli_run_defaults_to_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[pipeline.RunOptions] = []
    monkeypatch.setattr(pipeline, "run", seen.append)
    assert cli.main(["run", "--output-dir", str(tmp_path)]) == 0
    assert cli.main(["run", "--output-dir", str(tmp_path), "--evaluate-test"]) == 0
    assert [options.evaluate_test for options in seen] == [False, True]


def test_cli_root_overrides_replace_only_the_given_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[pipeline.RunOptions] = []
    monkeypatch.setattr(pipeline, "run", seen.append)
    argv = ["run", "--output-dir", str(tmp_path), "--training-root", "T", "--aoi-mask", "M"]
    cli.main(argv)
    roots = seen[0].roots
    assert (roots.training, roots.aoi_mask) == ("T", "M")
    assert roots.stadtstruktur == Roots.default().stadtstruktur


def test_cli_validate_self_check(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["validate", "--self-check"]) == 0
    assert "GO eda self-check" in capsys.readouterr().out


def test_default_roots_follow_the_published_release_roots() -> None:
    roots = Roots.default()
    assert roots.training == publish_guard.TRAINING_V3_ROOT
    assert roots.features == publish_guard.FEATURES_V6_ROOT
    assert roots.patch_index == publish_guard.PATCH_INDEX_V3_ROOT
    assert roots.v3_manifest == f"{publish_guard.MANIFESTS_V4_ROOT}/manifest.parquet"
    assert roots.output == publish_guard.EDA_V3_ROOT


def test_default_roots_move_with_the_data_root() -> None:
    roots = Roots.default("gs://YOUR-BUCKET/")
    assert roots.training == "gs://YOUR-BUCKET/training/v3"
    assert roots.aoi_mask == "gs://YOUR-BUCKET/boundaries/aoi_10m.tif"
