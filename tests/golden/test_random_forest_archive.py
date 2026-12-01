"""The ported random forest reproduces the archived validation-only RF run.

Reads the archived run ``random-forest-v6-val-full-*`` (validation 2024 only; its
probe patch is a validation patch) under ``$BLST_ARCHIVE/exports/spatial-analysis-runs``
and skips, naming the directory, when it is missing. The full run that also scored
the 2025 test year is never read here.

Checked:
  (a) the composed ``random_forest_v6`` config equals the archived resolved config
      (bucket names normalised; keys that only the archived base carried are listed);
  (b) the train-row file: its selection digest and, rewritten by the port, its bytes;
  (c) each archived stage forest (skops) loads through the port's audited loader and,
      on the archived probe patch, predicts the stored 10 m residual bit for bit;
  (d) scoring that probe patch through the port gives the per-patch record stored in
      the archived validation export (MAE sums exactly, SSIM within float rounding).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml
from omegaconf import OmegaConf

from blst.config import compose_config
from blst.evaluate import archive
from blst.model import random_forest as rf
from blst.model.ssim_range import SsimDataRange

pytestmark = pytest.mark.archive

STAGES = (1, 2, 3, 4)
# Keys the archived resolved config carries that the port does not compare:
# ``output_root`` names the run folder; ``evaluate_test`` came from the archived base,
# where it defaulted to true and this runner ignored it (``splits`` decided); the
# run was tracked offline in a hosted experiment tracker (``wandb``).
SKIP_KEYS = frozenset({"output_root", "evaluate_test", "wandb"})
_BUCKET = re.compile(r"gs://[^/]+")


@pytest.fixture(scope="module")
def run_dir() -> Path:
    parent = archive.exports_dir() / "spatial-analysis-runs" / "random-forest-v6-notest"
    found = sorted(parent.glob("random-forest-v6-val-full-*[0-9]"))
    if len(found) != 1 or not (found[0] / "random_forest_report.json").is_file():
        pytest.skip(f"archived validation-only RF run missing under {parent} (set BLST_ARCHIVE)")
    return found[0]


@pytest.fixture(scope="module")
def report(run_dir: Path) -> dict:
    payload = json.loads((run_dir / "random_forest_report.json").read_text())
    assert payload["scope"]["test_split"] == "skipped"
    assert set(payload["scope"]["eval_splits"]) == {"validation"}
    return payload


@pytest.fixture(scope="module")
def probe(run_dir: Path) -> dict[str, np.ndarray]:
    with np.load(run_dir / rf.PROBE_FILE) as data:
        arrays = {key: data[key] for key in data.files}
    assert set(arrays["split"].tolist()) == {"validation"}
    return arrays


def _normalise(value: object) -> object:
    if isinstance(value, dict):
        return {k: _normalise(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalise(v) for v in value]
    if isinstance(value, str):
        return _BUCKET.sub("gs://BUCKET", value)
    return value


def test_config_matches_archived_resolved_config(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BLST_DATA_ROOT", "gs://BUCKET")
    stored = yaml.safe_load((run_dir / rf.CONFIG_FILE).read_text())
    new = OmegaConf.to_container(compose_config("modeling", "random_forest_v6"), resolve=True)
    assert isinstance(new, dict)
    new.pop("hydra", None)
    stored = {k: v for k, v in _normalise(stored).items() if k not in SKIP_KEYS}
    new = {k: v for k, v in _normalise(new).items() if k not in SKIP_KEYS}
    assert new == stored


def test_train_rows_digest_and_bytes(run_dir: Path, report: dict, tmp_path: Path) -> None:
    table = pq.read_table(run_dir / rf.TRAIN_ROWS_FILE)
    keys = list(
        zip(
            table["scene_id"].to_pylist(),
            table["year"].to_pylist(),
            table["row"].to_pylist(),
            table["col"].to_pylist(),
            strict=True,
        )
    )
    assert len(keys) == report["train_pool"]["selected_cells"] == 500_000
    assert rf.train_rows_digest(keys) == report["train_pool"]["selection_sha256"]
    assert (
        rf.write_train_rows(keys, str(tmp_path / "rows.parquet"))
        == (report["train_pool"]["rows_sha256"])
    )


@pytest.mark.parametrize("stage", STAGES)
def test_archived_forest_replays_probe_residual(
    run_dir: Path, report: dict, probe: dict[str, np.ndarray], stage: int
) -> None:
    selection = rf.resolve_stage_selection(stage)
    assert list(selection.names) == report["stages"][str(stage)]["channels"]
    assert selection.feature_order == report["stages"][str(stage)]["feature_order"]
    model = rf.load_model(str(run_dir / rf.model_file_name(stage)))
    for i in range(len(probe["patch_id"])):
        residual = rf.predict_10m(model, probe["features"][i], probe["prior_100m"][i], selection)
        np.testing.assert_array_equal(residual, probe[f"residual_stage{stage}"][i])


@pytest.mark.parametrize("stage", STAGES)
def test_probe_patch_scores_like_archived_export(
    run_dir: Path, report: dict, probe: dict[str, np.ndarray], stage: int, tmp_path: Path
) -> None:
    stored_range = report["ssim_data_range"]
    ssim_range = SsimDataRange(
        data_range_k=stored_range["data_range_k"],
        low_k=stored_range["low_k"],
        high_k=stored_range["high_k"],
        source="artifact",
        version=stored_range["version"],
        artifact_path=None,
        artifact_sha256=stored_range["artifact_sha256"],
        index_policy_hash=stored_range["index_policy_hash"],
        source_policy_hash=stored_range["source_policy_hash"],
    )
    n = len(probe["patch_id"])
    files = []
    for i in range(n):
        path = tmp_path / f"{i:06d}.npy"
        np.save(path, probe["features"][i], allow_pickle=False)
        files.append(str(path))
    export = pq.read_table(run_dir / f"eval_stage{stage}_validation_patches.parquet").to_pylist()
    by_id = {row["patch_id"]: row for row in export}
    cache = rf.EvalSplit(
        split="validation",
        requested_patches=n,
        patch_ids=[str(p) for p in probe["patch_id"]],
        feature_files=files,
        prior_100m=probe["prior_100m"],
        target_100m=probe["target_100m"],
        mask_100m=probe["mask_100m"],
        filled_feature_pixels=[int(x) for x in probe["filled_feature_pixels"]],
        exclusions={},
        seconds=0.0,
        scene_ids=[by_id[str(p)]["scene_id"] for p in probe["patch_id"]],
        scene_dates=[by_id[str(p)]["scene_date"] for p in probe["patch_id"]],
    )
    model = rf.load_model(str(run_dir / rf.model_file_name(stage)))
    records = rf.score_stage(cache, model, rf.resolve_stage_selection(stage), ssim_range=ssim_range)
    for record in records:
        stored = by_id[record.patch_id]
        assert record.valid_cells == stored["valid_cells"]
        assert record.ssim_windows == stored["ssim_windows"]
        assert record.ssim_windows_Lpatch == stored["ssim_windows_Lpatch"]
        assert record.abs_error_sum == stored["abs_error_sum"]
        for key in ("ssim_sum", "ssim_100m_L250", "ssim_100m_Lpatch"):
            assert getattr(record, key) == pytest.approx(stored[key], rel=1e-6, abs=1e-6), key


def test_naive_baseline_scores_probe_patch_like_archived_export(
    report: dict, probe: dict[str, np.ndarray]
) -> None:
    """(e) The naive baseline on the same validation patch matches its archived export.

    The 10 m prior is block-constant per 100 m cell, so expanding the probe's 100 m
    prior rebuilds the reader's 10 m prior exactly.
    """
    from blst.model.baseline import _score_patch
    from blst.model.patches import RealSample, RealSampleMeta

    path = archive.naive_export()
    if not path.is_file():
        pytest.skip(f"archived naive export missing: {path}")
    by_id = {row["patch_id"]: row for row in pq.read_table(path).to_pylist()}
    for i, patch_id in enumerate(str(p) for p in probe["patch_id"]):
        stored = by_id[patch_id]
        prior_10m = np.repeat(np.repeat(probe["prior_100m"][i], 10, axis=0), 10, axis=1)
        sample = RealSample(
            RealSampleMeta(
                patch_id=patch_id,
                scene_id=stored["scene_id"],
                split="validation",
                year=2024,
                row=0,
                col=0,
                filled_feature_pixels=int(probe["filled_feature_pixels"][i]),
            ),
            probe["features"][i],
            prior_10m[None],
            probe["target_100m"][i][None],
            probe["mask_100m"][i][None],
        )
        record = _score_patch(
            sample, aggregation="arithmetic", data_range_k=report["ssim_data_range"]["data_range_k"]
        )
        assert record.valid_cells == stored["valid_cells"]
        assert record.ssim_windows == stored["ssim_windows"]
        assert record.abs_error_sum == stored["abs_error_sum"]
        assert record.ssim_sum == pytest.approx(stored["ssim_sum"], rel=1e-6)
