"""Write the training-step golden fixtures with the OLD code (run under the old venv).

The new ``RealLSTTask`` must take the same optimizer step as the class that trained the final
models. The final models were trained at commit 070b33c, so the old side is that commit's
``src`` tree (export it; the old repository is never checked out or edited):

    git -C <old repo> archive 070b33c src | tar -x -C <empty dir>

This script builds the L4 task (masked L1) and the L5 task (thermal-aware loss) with the locked
hyper-parameters (22 channels, base width 32, depth 4, residual prior, AdamW 1e-3, cosine with
warmup), runs one optimizer step on the deterministic batch of
``tests/golden/training_step_inputs.py`` and stores the loss, the per-layer gradient norms and
the updated weights (per-tensor sums, a leading subset and the SHA-256 of the whole state) in
``tests/golden/data/train_step_l4.npz`` and ``train_step_l5.npz``.

Usage:

    BLST_LEGACY_REPO=<dir that holds src/> PYTHONPATH=<dir>/src \\
        <old repo>/.venv/bin/python tests/golden/legacy/make_training_step_golden.py

Environment:
  BLST_LEGACY_REPO    directory whose ``src`` holds ``berlin_lst_downscaling`` at the training
                      commit (required; nothing runs without it).
  BLST_LEGACY_COMMIT  commit the tree was exported from (default ``070b33c``), recorded only.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

CASES = {"train_step_l4": "masked_l1", "train_step_l5": "thermal_aware"}


def _load_inputs():
    spec = importlib.util.spec_from_file_location(
        "training_step_inputs", HERE.parent / "training_step_inputs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    legacy = os.environ.get("BLST_LEGACY_REPO")
    if not legacy:
        print("BLST_LEGACY_REPO is not set; refusing to run (it names the old repository).")
        return 2
    src = Path(legacy).expanduser() / "src"
    sys.path.insert(0, str(src))
    from berlin_lst_downscaling.modeling import real_task
    from berlin_lst_downscaling.modeling.contracts import RealBatch, RealSampleMeta
    from berlin_lst_downscaling.modeling.real_task import RealLSTTask

    if src.resolve() not in Path(real_task.__file__).resolve().parents:
        print(f"the old code was imported from {real_task.__file__}, not from {src}; stopping.")
        return 2
    inp = _load_inputs()
    tensors = inp.make_tensors()
    meta = RealSampleMeta(
        patch_id="p:0", scene_id="s", split="train", year=2018, row=0, col=0,
        filled_feature_pixels=0,
    )  # fmt: skip
    out_dir = HERE.parent / "data"
    out_dir.mkdir(exist_ok=True)
    for name, loss_name in CASES.items():
        payload: dict[str, np.ndarray] = {
            "legacy_commit": np.asarray(os.environ.get("BLST_LEGACY_COMMIT", "070b33c")),
            "torch_version": np.asarray(torch.__version__),
            "loss_name": np.asarray(loss_name),
            "batch_sha256": np.asarray(inp.tensors_sha256(tensors)),
        }
        for variant in ("zero", "warm"):

            def make_task(loss_name=loss_name) -> RealLSTTask:
                return RealLSTTask(
                    **inp.HYPERPARAMETERS,
                    loss_name=loss_name,
                    ssim_data_range_k=inp.SSIM_DATA_RANGE_K,
                    lr_schedule=dict(inp.LR_SCHEDULE),
                )

            task = inp.build_start(make_task, variant)
            batch = RealBatch(
                features=tensors["features"].clone(),
                lst_prior=tensors["lst_prior"].clone(),
                target_100m=tensors["target_100m"].clone(),
                mask_100m=tensors["mask_100m"].clone(),
                metadata=[meta] * inp.BATCH,
            )
            result = inp.run_one_step(task, batch)
            for key, value in result.items():
                payload[f"{variant}__{key}"] = value
            print(
                f"{name}/{variant}: loss {float(result['loss']):.6f} "
                f"lr {float(result['lr']):.2e} "
                f"grad layers {len(result['grad_names'])} "
                f"nonzero {int((result['grad_norms'] > 0).sum())}"
            )
        target = out_dir / f"{name}.npz"
        np.savez_compressed(target, **payload)
        print(f"{name} -> {target.name} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
