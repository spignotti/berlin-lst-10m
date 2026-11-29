"""Deterministic inputs and the one-step runner of the training-step golden test.

Shared by ``legacy/make_training_step_golden.py`` (old code) and ``test_training_step_parity.py``
(new code), so both sides run the same batch through the same Lightning loop. Only numpy, torch
and lightning are used here: the module must not import either code base, which is why the
batch class and the task are passed in.

Batch (the real tensor layout the L4/L5 task consumes): ``features`` (2, 22, 160, 160) scaled,
``lst_prior`` (2, 1, 160, 160) the block-expanded normalized prior, ``target_100m`` (2, 1, 16, 16)
in Kelvin with NaN on invalid cells, ``mask_100m`` (2, 1, 16, 16) bool with a ring and a few
holes invalid (so masked L1 and the masked SSIM windows both see partial support).

Two start states per loss, both from a fixed seed:

- ``zero``: the locked start. The residual head is zero-initialized, so the first step moves the
  head only (every other gradient is exactly zero);
- ``warm``: the same network with the head re-drawn from a seeded normal, so the step moves every
  layer.

AMP 16-mixed is GPU only; the step here is fp32 on CPU with one thread.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from lightning.pytorch import Callback, Trainer
from torch.utils.data import DataLoader, Dataset

BATCH = 2
CHANNELS = 22
PATCH_PX = 160
PATCH_CELLS = 16
BATCH_SEED = 20261129
INIT_SEED = 7
WARM_SEED = 11
HEAD_STD = 0.05
SUBSET = 32  # first values of every state tensor kept in the fixture
PRIOR_OFFSET_K = 275.0  # the contract affine of the prior channel (offset, scale)
PRIOR_SCALE_K = 125.0
SSIM_DATA_RANGE_K = 40.0
LR_SCHEDULE = {
    "name": "cosine",
    "warmup_epochs": 2,
    "eta_min": 0.0,
    "interval": "epoch",
    "t_max": 40,
}
HYPERPARAMETERS = {
    "n_active_channels": CHANNELS,
    "base_width": 32,
    "depth": 4,
    "learning_rate": 1.0e-3,
    "weight_decay": 0.0,
    "residual_prior": True,
    "aggregation": "arithmetic",
}


def make_tensors() -> dict[str, torch.Tensor]:
    """The batch tensors, from one seeded generator."""
    generator = torch.Generator().manual_seed(BATCH_SEED)
    features = torch.randn(BATCH, CHANNELS, PATCH_PX, PATCH_PX, generator=generator)
    cell_noise = torch.randn(BATCH, 1, PATCH_CELLS, PATCH_CELLS, generator=generator)
    prior_cells = 0.2 * torch.tanh(cell_noise)
    prior = prior_cells.repeat_interleave(10, dim=2).repeat_interleave(10, dim=3)
    target = (
        PRIOR_OFFSET_K
        + PRIOR_SCALE_K * prior_cells
        + 2.0 * torch.randn(BATCH, 1, PATCH_CELLS, PATCH_CELLS, generator=generator)
    )
    mask = torch.ones(BATCH, 1, PATCH_CELLS, PATCH_CELLS, dtype=torch.bool)
    mask[:, :, 0, :] = False
    mask[:, :, :, 0] = False
    holes = torch.rand(BATCH, 1, PATCH_CELLS, PATCH_CELLS, generator=generator) < 0.04
    mask &= ~holes
    target = target.masked_fill(~mask, float("nan"))
    return {"features": features, "lst_prior": prior, "target_100m": target, "mask_100m": mask}


def tensors_sha256(tensors: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(tensors):
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(tensors[name].numpy()).tobytes())
    return digest.hexdigest()


def warm_head(task: Any) -> None:
    """Re-draw the (zero-initialized) residual head from a seeded normal."""
    generator = torch.Generator().manual_seed(WARM_SEED)
    for param in task.model.head.parameters():
        with torch.no_grad():
            param.copy_(HEAD_STD * torch.randn(param.shape, generator=generator))


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(state[name].detach().cpu().float().numpy()).tobytes())
    return digest.hexdigest()


class _OneBatch(Dataset):
    def __init__(self, batch: Any) -> None:
        self.batch = batch

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Any:
        return self.batch


class _Probe(Callback):
    """Record the loss, the gradients before the optimizer step and the learning rate used."""

    def __init__(self) -> None:
        self.loss: float | None = None
        self.lr: float | None = None
        self.grad_norms: dict[str, float] = {}
        self.steps = 0

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:  # noqa: ANN001
        self.steps += 1
        self.lr = float(optimizer.param_groups[0]["lr"])
        for name, param in pl_module.model.named_parameters():
            grad = param.grad
            self.grad_norms[name] = 0.0 if grad is None else float(grad.double().norm())

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: ANN001
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        self.loss = float(loss)


def run_one_step(task: Any, batch: Any) -> dict[str, np.ndarray]:
    """One optimizer step through the Lightning loop; returns the arrays the fixture stores."""
    torch.set_num_threads(1)
    before = {k: v.detach().clone() for k, v in task.model.state_dict().items()}
    probe = _Probe()
    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        precision="32-true",
        deterministic=True,
        benchmark=False,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[probe],
    )
    loader = DataLoader(_OneBatch(batch), batch_size=None, shuffle=False)
    trainer.fit(task, train_dataloaders=loader)
    if probe.steps != 1 or probe.loss is None or probe.lr is None:
        raise RuntimeError(f"expected exactly one optimizer step, saw {probe.steps}")
    after = task.model.state_dict()
    names = sorted(after)
    grad_names = sorted(probe.grad_norms)
    subset = np.zeros((len(names), SUBSET), dtype=np.float32)
    for i, name in enumerate(names):
        flat = after[name].detach().cpu().float().reshape(-1)[:SUBSET].numpy()
        subset[i, : flat.size] = flat
    return {
        "loss": np.asarray(probe.loss, dtype=np.float64),
        "lr": np.asarray(probe.lr, dtype=np.float64),
        "grad_names": np.asarray(grad_names),
        "grad_norms": np.asarray([probe.grad_norms[n] for n in grad_names], dtype=np.float64),
        "state_names": np.asarray(names),
        "state_sum": np.asarray(
            [after[n].detach().double().sum().item() for n in names], dtype=np.float64
        ),
        "state_abs_sum": np.asarray(
            [after[n].detach().double().abs().sum().item() for n in names], dtype=np.float64
        ),
        "state_subset": subset,
        "init_sha256": np.asarray(state_sha256(before)),
        "final_sha256": np.asarray(state_sha256(after)),
    }


def build_start(
    make_task: Callable[[], Any], variant: str, seed: int = INIT_SEED
) -> Any:  # pragma: no cover - thin wrapper
    """Construct the task from a fixed seed; ``warm`` additionally re-draws the head."""
    torch.manual_seed(seed)
    task = make_task()
    if variant == "warm":
        warm_head(task)
    elif variant != "zero":
        raise ValueError(variant)
    return task
