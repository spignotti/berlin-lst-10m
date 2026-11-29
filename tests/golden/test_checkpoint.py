"""The new model class loads the archived final checkpoints and computes what the old code did.

The golden outputs in ``tests/golden/data`` come from the OLD class (``legacy/make_model_golden.py``,
run under the old working repository's environment) on a deterministic input. Here the NEW class,
built from ``configs/modeling/v6_*_locked.yaml``, loads the checkpoint with a strict state-dict
load and must reproduce those outputs.

Tolerance: the test asserts a max absolute difference of at most ``TOLERANCE_K`` (1e-5 K). Both
sides are float32 CPU forward passes of identical code, so the difference is 0 on the machine that
wrote the fixture; the margin only absorbs a different BLAS build.

Environment:
  BLST_ARCHIVE  local copy of the run archive (default ``~/vertex-runs``); the tests skip with a
                message when the checkpoint is not there.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from blst.config import compose_config, launcher_overrides
from blst.model.contracts import RealBatch, RealSampleMeta
from blst.train import task_from_config

REPO = Path(__file__).resolve().parents[2]
TOLERANCE_K = 1e-5
PATCH_PX = 160
PATCH_CELLS = 16
BATCH = 2

# label -> (config, golden fixture, seed); every run used 40 epochs with the cosine schedule.
CASES = {
    "v6m-070b33c-l4-seed2-ep40-cos": ("v6_l4_locked", "model_l4_seed2", 2),
    "v6m-070b33c-l1-seed0-ep40-cos": ("v6_l1_locked", "model_l1_seed0", 0),
}


def make_inputs(seed: int, channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled features and the normalized prior channel (same code as the legacy script)."""
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(BATCH, channels, PATCH_PX, PATCH_PX, generator=generator)
    prior = 0.3 * torch.randn(BATCH, 1, PATCH_PX, PATCH_PX, generator=generator)
    return features, prior


def _archive() -> Path:
    return Path(os.environ.get("BLST_ARCHIVE", Path.home() / "vertex-runs")).expanduser()


def _checkpoint(label: str) -> Path:
    path = _archive() / "final" / "checkpoints" / label / "best.ckpt"
    if not path.is_file():
        pytest.skip(f"archived checkpoint not found: {path} (set BLST_ARCHIVE)")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.mark.archive
@pytest.mark.parametrize("label", sorted(CASES))
def test_checkpoint_loads_and_matches_old_code(label: str) -> None:
    config_name, golden_name, seed = CASES[label]
    path = _checkpoint(label)

    recorded = json.loads((REPO / "provenance" / "final_model.json").read_text())["checkpoints"]
    assert _sha256(path) == recorded[label]["sha256_measured"]

    golden = np.load(REPO / "tests" / "golden" / "data" / f"{golden_name}.npz")
    assert str(golden["checkpoint_sha256"]) == recorded[label]["sha256_measured"]

    overrides = launcher_overrides(seed=seed, max_epochs=40, output_root=f"data/runs/{label}")
    cfg = compose_config("modeling", config_name, overrides)
    task = task_from_config(cfg)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    # Every hyper-parameter the archived run saved is what the config builds.
    saved = ckpt["hyper_parameters"]
    for key in (
        "n_active_channels", "base_width", "depth", "learning_rate", "weight_decay",
        "record_probe_metrics", "residual_prior", "loss_name", "aggregation",
        "ssim_data_range_k", "lr_schedule",
    ):  # fmt: skip
        assert task.hparams[key] == saved[key], key
    task.load_state_dict(ckpt["state_dict"], strict=True)
    task.eval()

    features, prior = make_inputs(int(golden["input_seed"]), task.n_active_channels)
    assert tuple(features.shape) == tuple(golden["features_shape"])
    assert tuple(prior.shape) == tuple(golden["prior_shape"])
    meta = RealSampleMeta(
        patch_id="p:0", scene_id="s", split="validation", year=2024, row=0, col=0,
        filled_feature_pixels=0,
    )  # fmt: skip
    batch = RealBatch(
        features=features,
        lst_prior=prior,
        target_100m=torch.zeros(BATCH, 1, PATCH_CELLS, PATCH_CELLS),
        mask_100m=torch.ones(BATCH, 1, PATCH_CELLS, PATCH_CELLS, dtype=torch.bool),
        metadata=[meta] * BATCH,
    )
    with torch.inference_mode():
        output = task(batch).float().numpy()

    expected = golden["output"]
    assert output.shape == expected.shape
    assert np.isfinite(output).all()
    assert float(np.abs(output - expected).max()) <= TOLERANCE_K
