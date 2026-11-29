"""One training step of the new task equals one step of the code that trained the final models.

``data/train_step_l4.npz`` (masked L1) and ``data/train_step_l5.npz`` (thermal-aware loss) come
from the OLD code at commit 070b33c (``legacy/make_training_step_golden.py``, run under the old
working repository's environment). Both sides run the deterministic batch of
``training_step_inputs.py`` (22 channels, 160 x 160 patches, a block-expanded prior, 16 x 16
target cells with a partial mask) through one Lightning optimizer step of the locked profile:
base width 32, depth 4, residual prior, arithmetic pooling, AdamW at 1e-3 (0.5e-3 in the first
warmup epoch of the cosine schedule), fp32 on one CPU thread. AMP 16-mixed is GPU only and is
not covered here.

The new task is built exactly as a run builds it (``task_from_config`` on the composed locked
config), from the same seed as the old one. The test first checks that the initial weights and
the batch are identical, then compares the loss, the per-layer gradient norms, the updated
weights (per-tensor sums, a leading subset of every tensor) and the checksum of the whole
updated state. On the machine that wrote the fixtures every difference is exactly 0; the
tolerances only absorb a different BLAS build.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from blst.config import compose_config
from blst.model.contracts import (
    PRIOR_AFFINE_OFFSET_K,
    PRIOR_AFFINE_SCALE_K,
    RealBatch,
    RealSampleMeta,
)
from blst.model.guards import guard_modeling_config
from blst.model.lr_schedule import lr_schedule_from_config
from blst.model.ssim_range import test_override_ssim_data_range as override_ssim_data_range
from blst.train import task_from_config

HERE = Path(__file__).resolve().parent

_spec = importlib.util.spec_from_file_location(
    "training_step_inputs", HERE / "training_step_inputs.py"
)
assert _spec is not None and _spec.loader is not None
inp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inp)

# (fixture, locked config, loss)
CASES = [
    ("train_step_l4", "v6_l4_locked", "masked_l1"),
    ("train_step_l5", "v6_l5_locked", "thermal_aware"),
]
LOSS_TOL = 1e-5  # K
GRAD_RTOL = 1e-5
WEIGHT_TOL = 1e-6


def _locked_config(config_name: str):
    cfg = compose_config(
        "modeling",
        config_name,
        ["seed=0", "trainer.max_epochs=40", "trainer.lr_schedule.name=cosine"],
    )
    guard_modeling_config(cfg, config_name)
    return cfg


def _new_batch(tensors: dict[str, torch.Tensor]) -> RealBatch:
    meta = RealSampleMeta(
        patch_id="p:0", scene_id="s", split="train", year=2018, row=0, col=0,
        filled_feature_pixels=0,
    )  # fmt: skip
    return RealBatch(
        features=tensors["features"].clone(),
        lst_prior=tensors["lst_prior"].clone(),
        target_100m=tensors["target_100m"].clone(),
        mask_100m=tensors["mask_100m"].clone(),
        metadata=[meta] * inp.BATCH,
    )


def test_input_constants_follow_the_contract() -> None:
    assert inp.PRIOR_OFFSET_K == PRIOR_AFFINE_OFFSET_K
    assert inp.PRIOR_SCALE_K == PRIOR_AFFINE_SCALE_K


@pytest.mark.parametrize(("fixture", "config_name", "loss_name"), CASES)
@pytest.mark.parametrize("variant", ["zero", "warm"])
def test_one_training_step_matches_old_code(
    fixture: str, config_name: str, loss_name: str, variant: str, capsys: pytest.CaptureFixture
) -> None:
    golden = np.load(HERE / "data" / f"{fixture}.npz")
    assert str(golden["legacy_commit"]) == "070b33c"
    assert str(golden["loss_name"]) == loss_name
    cfg = _locked_config(config_name)
    assert cfg.contract.loss == loss_name
    # The locked profile is what the fixture was made with.
    assert int(cfg.model.base_width) == inp.HYPERPARAMETERS["base_width"]
    assert int(cfg.model.depth) == inp.HYPERPARAMETERS["depth"]
    assert float(cfg.trainer.learning_rate) == inp.HYPERPARAMETERS["learning_rate"]
    assert float(cfg.trainer.weight_decay) == inp.HYPERPARAMETERS["weight_decay"]
    assert bool(cfg.stage1_residual_prior) is inp.HYPERPARAMETERS["residual_prior"]
    assert lr_schedule_from_config(cfg).payload() == inp.LR_SCHEDULE
    ssim_range = override_ssim_data_range(inp.SSIM_DATA_RANGE_K)

    tensors = inp.make_tensors()
    assert inp.tensors_sha256(tensors) == str(golden["batch_sha256"]), "input batch drifted"
    task = inp.build_start(lambda: task_from_config(cfg, ssim_range), variant)
    assert task.n_active_channels == inp.HYPERPARAMETERS["n_active_channels"]
    assert task.loss_name == loss_name and task.residual_prior is True
    got = inp.run_one_step(task, _new_batch(tensors))

    def want(key: str) -> np.ndarray:
        return golden[f"{variant}__{key}"]

    # Same start state, same step count and learning rate.
    assert str(got["init_sha256"]) == str(want("init_sha256")), "initial weights differ"
    assert float(got["lr"]) == float(want("lr"))
    assert list(got["grad_names"]) == list(want("grad_names"))
    assert list(got["state_names"]) == list(want("state_names"))

    loss_diff = abs(float(got["loss"]) - float(want("loss")))
    grad_diff = float(np.max(np.abs(got["grad_norms"] - want("grad_norms"))))
    grad_rel = float(
        np.max(
            np.abs(got["grad_norms"] - want("grad_norms")) / np.maximum(want("grad_norms"), 1e-30)
        )
    )
    sum_diff = float(np.max(np.abs(got["state_sum"] - want("state_sum"))))
    abs_sum_diff = float(np.max(np.abs(got["state_abs_sum"] - want("state_abs_sum"))))
    subset_diff = float(np.max(np.abs(got["state_subset"] - want("state_subset"))))
    exact = str(got["final_sha256"]) == str(want("final_sha256"))
    with capsys.disabled():
        print(
            f"\n[{fixture}/{variant}] loss {float(got['loss']):.6f} "
            f"max|dloss| {loss_diff:.3e}  max|dgrad_norm| {grad_diff:.3e}  "
            f"max|dweight subset| {subset_diff:.3e}  max|dsum| {max(sum_diff, abs_sum_diff):.3e}  "
            f"state sha256 equal: {exact}"
        )

    assert np.isfinite(got["loss"]) and float(got["loss"]) > 0.0
    assert loss_diff <= LOSS_TOL
    assert grad_rel <= GRAD_RTOL
    assert subset_diff <= WEIGHT_TOL
    assert sum_diff <= 1e-4 and abs_sum_diff <= 1e-4  # float64 sums of up to ~1e5 float32 values
    # The step must have moved the weights, and every layer in the warm case.
    nonzero = int((want("grad_norms") > 0).sum())
    assert nonzero == (59 if variant == "warm" else 2)
    assert np.all(got["grad_norms"][want("grad_norms") > 0] > 0)
