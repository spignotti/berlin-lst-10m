"""Write the model golden fixtures with the OLD code (run under the old working repository's venv).

The new model class must reproduce the forward pass of the class that trained the archived
checkpoints. This script loads a checkpoint with the old ``RealLSTTask``, feeds it a
deterministic input and stores the outputs, so ``tests/golden/test_checkpoint.py`` can compare
the new class against them without the old code.

Usage (needs the old repository, read only, and the checkpoint archive):

    BLST_LEGACY_REPO=<old repo> <old repo>/.venv/bin/python tests/golden/legacy/make_model_golden.py

Environment:
  BLST_LEGACY_REPO  checkout of the old working repository (required; nothing runs without it).
  BLST_ARCHIVE      local copy of the run archive (default ``~/vertex-runs``).
  BLST_DATA_ROOT    optional ``gs://<bucket>`` of the archived data; only read by the old code
                    when it resolves its configs, never used to reach the network.

The input is regenerated, not stored: ``make_inputs`` below is repeated verbatim in the test.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

CHECKPOINTS = {
    "model_l4_seed2": ("v6m-070b33c-l4-seed2-ep40-cos", 22),
    "model_l1_seed0": ("v6m-070b33c-l1-seed0-ep40-cos", 10),
}
INPUT_SEED = 20261129
BATCH = 2
PATCH_PX = 160
PATCH_CELLS = 16


def make_inputs(seed: int, channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled features and the normalized prior channel, from one seeded generator."""
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(BATCH, channels, PATCH_PX, PATCH_PX, generator=generator)
    prior = 0.3 * torch.randn(BATCH, 1, PATCH_PX, PATCH_PX, generator=generator)
    return features, prior


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    legacy = os.environ.get("BLST_LEGACY_REPO")
    if not legacy:
        print("BLST_LEGACY_REPO is not set; refusing to run (it names the old repository).")
        return 2
    sys.path.insert(0, str(Path(legacy).expanduser() / "src"))
    from berlin_lst_downscaling.modeling.contracts import RealBatch, RealSampleMeta
    from berlin_lst_downscaling.modeling.real_task import RealLSTTask

    archive = Path(os.environ.get("BLST_ARCHIVE", Path.home() / "vertex-runs")).expanduser()
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(exist_ok=True)
    for name, (label, channels) in CHECKPOINTS.items():
        path = archive / "final" / "checkpoints" / label / "best.ckpt"
        task = RealLSTTask.load_from_checkpoint(str(path), map_location="cpu").eval()
        features, prior = make_inputs(INPUT_SEED, channels)
        meta = RealSampleMeta(
            patch_id="p:0",
            scene_id="s",
            split="validation",
            year=2024,
            row=0,
            col=0,
            filled_feature_pixels=0,
        )
        batch = RealBatch(
            features=features,
            lst_prior=prior,
            target_100m=torch.zeros(BATCH, 1, PATCH_CELLS, PATCH_CELLS),
            mask_100m=torch.ones(BATCH, 1, PATCH_CELLS, PATCH_CELLS, dtype=torch.bool),
            metadata=[meta] * BATCH,
        )
        with torch.inference_mode():
            output = task(batch).float().numpy().astype(np.float32)
        target = out_dir / f"{name}.npz"
        np.savez_compressed(
            target,
            input_seed=np.int64(INPUT_SEED),
            features_shape=np.asarray(features.shape, dtype=np.int64),
            prior_shape=np.asarray(prior.shape, dtype=np.int64),
            checkpoint_sha256=np.asarray(_sha256(path)),
            output=output,
        )
        print(f"{name}: output {output.shape} mean {output.mean():.4f} K -> {target.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
