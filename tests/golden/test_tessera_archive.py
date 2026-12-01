"""The ported TESSERA arm reproduces what the six archived validation-only runs recorded.

Reads ``$BLST_ARCHIVE/exports/tessera/v6cv-*-tessera*-notest.{evidence.json,epoch_metrics.json,
parquet}`` (validation 2024 only; the test year was never scored) and skips, naming the
directory, when they are missing. Two modes were archived, three seeds each:
``tessera-spatial-holdout`` (labels ``...-tessera-seed<N>-...``) and ``tessera``, the
temporal arm (labels ``...-tessera-temporal-seed<N>-...``).

Everything below runs offline and on the CPU. Checked, per archived run:
  (a) ``cloud/launch.py`` rebuilds the archived label, output root and Hydra overrides, and
      the composed config equals the stored ``resolved_config`` key for key (the bucket is
      read from the stored config, so no bucket name appears here);
  (b) the ported guards admit that stored config, and refuse it once ``evaluate_test`` is on;
  (c) the task built from it is the adapter task and the export arm label is the archived one;
  (d) the adapter layout (128 -> width, 14 kept channels) equals the stored feature remap;
  (e) the per-patch export: its arm, seed, split and row count, and the validation report
      recomputed from it (cell-weighted MAE, SSIM, cells, windows; for the holdout run the
      seen and held-out patches are told apart through the committed assignment);
  (f) the epoch curve: best epoch, best metric and the checkpoint name agree.
Not checkable offline: the checkpoint weights and hashes, the prebuilt-cache key and the
training itself (they need the archived bucket and a GPU).
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from blst.config import compose_config, resolved
from blst.data.training.contracts import cell_id
from blst.evaluate import archive
from blst.model.guards import guard_modeling_config
from blst.model.spatial_holdout import (
    TESSERA_CONFIG,
    TESSERA_SPATIAL_HOLDOUT_CONFIG,
    load_assignment,
    resolve_assignment_path,
)
from blst.model.ssim_range import SsimDataRange
from blst.model.tessera_adapter import TesseraRealLSTTask, tessera_kept_channel_names
from blst.train import _export_arm, task_from_config

pytestmark = pytest.mark.archive

REPO = Path(__file__).resolve().parents[2]
# archived label part -> (launcher mode, Hydra config)
RUNS = {
    "tessera": ("tessera-spatial-holdout", TESSERA_SPATIAL_HOLDOUT_CONFIG),
    "tessera-temporal": ("tessera", TESSERA_CONFIG),
}
SEEDS = (0, 1, 2)
_BUCKET = re.compile(r"^gs://[^/]+")


def _tessera_dir() -> Path:
    path = archive.exports_dir() / "tessera"
    if not path.is_dir():
        pytest.skip(f"archived TESSERA exports missing under {path} (set BLST_ARCHIVE)")
    return path


class Run:
    """One archived run: its evidence, epoch curve and per-patch export."""

    def __init__(self, part: str, seed: int) -> None:
        stem = _tessera_dir() / f"v6cv-dd6805d-{part}-seed{seed}-ep40-cos-notest"
        for suffix in (".evidence.json", ".epoch_metrics.json", ".parquet"):
            if not stem.with_suffix(suffix).is_file():
                pytest.skip(f"archived TESSERA file missing: {stem.with_suffix(suffix)}")
        self.part, self.seed = part, seed
        self.mode, self.config = RUNS[part]
        self.evidence = json.loads(stem.with_suffix(".evidence.json").read_text())
        self.epochs = json.loads(stem.with_suffix(".epoch_metrics.json").read_text())
        self.rows = pq.read_table(stem.with_suffix(".parquet")).to_pydict()
        self.label = self.evidence["run_label"]
        self.summary = self.evidence["full"]["summary"]
        self.config_stored = self.summary["resolved_config"]
        assert self.label == stem.name


@pytest.fixture(params=[(p, s) for p in RUNS for s in SEEDS], ids=lambda ps: f"{ps[0]}-seed{ps[1]}")
def run(request) -> Run:
    return Run(*request.param)


@pytest.fixture
def archived_bucket(run: Run, monkeypatch) -> str:
    """Point ``$BLST_DATA_ROOT`` at the bucket the archived config names."""
    match = _BUCKET.match(run.config_stored["features_root"])
    assert match, run.config_stored["features_root"]
    monkeypatch.setenv("BLST_DATA_ROOT", match.group(0))
    return match.group(0)


@pytest.fixture(scope="module")
def launch():
    spec = importlib.util.spec_from_file_location("blst_cloud_launch", REPO / "cloud" / "launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spec(launch, run: Run) -> dict:
    sha = run.evidence["source_sha"]
    args = launch.parser().parse_args([run.mode, "--source-sha", sha])
    specs = {s["display_name"]: s for s in launch.plan(args, launch.load_matrix())}
    assert run.label in specs, sorted(specs)
    return specs[run.label]


def _composed(spec: dict):
    config, *overrides = spec["job_spec"]["worker_pool_specs"][0]["container_spec"]["args"][1:]
    return config, compose_config("modeling", config, overrides)


def test_launcher_and_config_reproduce_the_archived_run(run, archived_bucket, launch) -> None:
    spec = _spec(launch, run)
    config, cfg = _composed(spec)
    assert config == run.config
    assert resolved(cfg) == run.config_stored
    assert cfg.output_root == run.config_stored["output_root"]
    assert spec["job_spec"]["scheduling"]["timeout"] == "20400s"
    assert run.summary["evaluate_test"] is False and run.summary["profile"] == "full"
    assert run.summary["max_epochs"] == 40 and run.summary["selection_metric"] == (
        "validation/mae_100m"
    )


def test_guards_admit_the_archived_config_and_refuse_the_test_year(run, archived_bucket) -> None:
    stored = OmegaConf.create(run.config_stored)
    guard_modeling_config(stored, run.config)
    opened = OmegaConf.create({**run.config_stored, "evaluate_test": True})
    with pytest.raises(ValueError, match="evaluate_test"):
        guard_modeling_config(opened, run.config)


def test_task_and_adapter_layout_match_the_archive(run, archived_bucket) -> None:
    cfg = OmegaConf.create(run.config_stored)
    stored_range = run.summary["ssim_data_range"]
    ssim_range = SsimDataRange(
        data_range_k=stored_range["data_range_k"],
        low_k=stored_range["low_k"],
        high_k=stored_range["high_k"],
        source=stored_range["source"],
        version=stored_range["version"],
        artifact_path=None,
        artifact_sha256=stored_range["artifact_sha256"],
        index_policy_hash=stored_range["index_policy_hash"],
        source_policy_hash=stored_range["source_policy_hash"],
        derived_at=stored_range["derived_at"],
    )
    task = task_from_config(cfg, ssim_range)
    assert isinstance(task, TesseraRealLSTTask)
    assert task.n_kept_channels == 14 and task.tessera_adapter_width == 8
    assert tuple(task.adapter.proj.weight.shape) == (8, 128, 1, 1)
    assert task.model.in_channels == 14 + 8 + 1  # kept + adapted + the prior
    assert task.residual_prior is run.summary["residual_prior"] is True
    assert set(run.rows["arm"]) == {_export_arm(cfg)} == {run.config}
    remap = run.summary.get("spatial_holdout", {}).get("feature_remap")
    if remap is not None:  # the holdout run records the channels it re-scaled
        assert remap["kept_channels"] == list(tessera_kept_channel_names())


def _held_out_mask(run: Run) -> np.ndarray | None:
    """True where the patch's anchor is held out by the committed assignment (holdout run)."""
    if "spatial_holdout" not in run.summary:
        return None
    assignment = load_assignment(resolve_assignment_path("v1"))
    anchor_of = {cell_id(*anchor): anchor for anchor in assignment.anchors}
    anchors = [anchor_of[pid.rsplit(":", 1)[1]] for pid in run.rows["patch_id"]]
    return np.array([a in assignment.holdout_anchors for a in anchors])


def _report(rows: dict[str, list], keep: np.ndarray) -> dict[str, float]:
    abs_sum = np.array(rows["abs_error_sum"], dtype=np.float64)[keep].sum()
    cells = np.array(rows["valid_cells"], dtype=np.float64)[keep].sum()
    windows = np.array(rows["ssim_windows"], dtype=np.float64)[keep].sum()
    ssim = np.array(rows["ssim_sum"], dtype=np.float64)[keep].sum()
    return {
        "abs_error_sum": abs_sum,
        "valid_cells": cells,
        "mae_100m": abs_sum / cells,
        "ssim_windows": windows,
        "ssim_100m": ssim / windows,
    }


def test_export_and_validation_report_recompute(run) -> None:
    rows = run.rows
    assert set(rows["split"]) == {"validation"} and set(rows["seed"]) == {run.seed}
    assert len(rows["patch_id"]) == len(set(rows["patch_id"]))
    assert len(rows["patch_id"]) == run.evidence["data_scope"]["patches_per_split"]["validation"]
    held_out = _held_out_mask(run)
    keep_seen = np.ones(len(rows["patch_id"]), dtype=bool) if held_out is None else ~held_out
    for key, value in _report(rows, keep_seen).items():
        assert value == pytest.approx(run.summary["validation_report"][key], rel=1e-9), key
    assert run.summary["best_metric"] == pytest.approx(
        run.summary["validation_report"]["mae_100m"], abs=1e-5
    )
    if held_out is None:
        assert "spatial_holdout" not in run.summary
        return
    sh = run.summary["spatial_holdout"]
    assert int(keep_seen.sum()) == sh["validation_seen"]
    assert int(held_out.sum()) == sh["validation_held_out"]
    for key, value in _report(rows, held_out).items():
        assert value == pytest.approx(sh["validation_report_held_out"][key], rel=1e-9), key


def test_holdout_counts_equal_the_committed_assignment(run) -> None:
    sh = run.summary.get("spatial_holdout")
    if sh is None:
        pytest.skip("temporal run: no holdout")
    assignment = load_assignment(resolve_assignment_path("v1"))
    in_holdout = [c for a, c in assignment.anchors.items() if a in assignment.holdout_anchors]
    assert sh["assignment"] == "v1" and sh["seed"] == assignment.seed
    assert sh["anchors_total"] == len(assignment.anchors)
    assert sh["holdout_anchors"] == len(assignment.holdout_anchors)
    assert sh["train_removed"] == sum(c.train for c in in_holdout)
    assert sh["validation_held_out"] == sum(c.validation for c in in_holdout)
    assert sh["blocks"] == [list(block) for block in assignment.blocks]
    scope = run.evidence["data_scope"]
    assert scope["requested_per_split"]["train"] + sh["train_removed"] == sum(
        c.train for c in assignment.anchors.values()
    )
    remap = sh["feature_remap"]
    assert remap["patches_refit"] == scope["patches_per_split"]["train"]
    assert remap["patches_checked"] == sum(scope["patches_per_split"].values())
    assert scope["patch_cache_source"] == "prebuilt"


def test_epoch_curve_checkpoint_and_best_epoch_agree(run) -> None:
    assert run.evidence["full"]["epoch_metrics"] == run.epochs
    assert [e["epoch"] for e in run.epochs] == list(range(1, 41))
    curve = np.array([e["validation_mae_100m"] for e in run.epochs])
    best = int(curve.argmin()) + 1
    assert best == run.summary["best_epoch"] and run.summary["epochs_completed"] == 40
    assert curve.min() == pytest.approx(run.summary["best_metric"], abs=1e-6)
    (checkpoint,) = set(run.rows["checkpoint"])
    match = re.fullmatch(r"checkpoints/best-(\d+)-([0-9.]+)\.ckpt", checkpoint)
    assert match and int(match.group(1)) == best - 1
    assert float(match.group(2)) == pytest.approx(run.summary["best_metric"], abs=5e-5)
    assert run.summary["early_stopping"]["enabled"] is False
    assert run.evidence["full"]["test_skipped"]
