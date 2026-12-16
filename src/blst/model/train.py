"""3.9 Train one run: patches/ and inputs -> runs/<run>/."""

import logging
import math
import os
import time
import warnings
from typing import TYPE_CHECKING

import lightning as L
import pandas as pd
import torch
import yaml
from lightning.pytorch.callbacks import WeightAveraging
from torch.optim.swa_utils import get_ema_avg_fn
from torch.utils.data import DataLoader

from blst import inputs, report
from blst.channels import channels
from blst.model import build, save
from blst.model.task import Task
from blst.narrate import step
from blst.patches import dataset, scaler
from blst.paths import CURVE_COLUMNS

if TYPE_CHECKING:
    from blst.settings import Settings


class EMA(WeightAveraging):
    """Moving average of the weights (PyTorch's default EMA); keeps the final weights too."""

    def __init__(self):
        super().__init__(avg_fn=get_ema_avg_fn())
        self.final: dict | None = None

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.final = {k: v.detach().cpu().clone() for k, v in pl_module.net.state_dict().items()}
        super().on_train_end(trainer, pl_module)  # copies the average into the module

    # The check after each epoch runs on the training weights, so curve.csv describes the
    # final state; the averaged weights are judged from their own predictions (pred_ema).
    def on_validation_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        pass

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        pass


def run(cfg: "Settings", run_name: str, force: bool = False) -> None:
    """Train the run for its fixed number of epochs; the state after the last one is the result."""
    spec = cfg.runs[run_name]
    t = spec.training
    folder = cfg.paths.run(run_name)
    if cfg.paths.model(run_name).exists() and not force:
        step(f"train: {run_name} exists, skipped")
        return
    warnings.filterwarnings("ignore", ".*does not have many workers.*")  # see `workers` below
    warnings.filterwarnings("ignore", ".*no `val_dataloader`.*")  # map runs have no check
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)  # the device is in the report
    L.seed_everything(spec.seed, workers=True, verbose=False)
    norm = scaler.fit(cfg, spec)
    train_table, check_table = dataset.training(cfg, spec), dataset.checking(cfg, spec)
    if train_table.empty:
        raise ValueError(f"{run_name}: no training patch")
    workers = min(8, os.cpu_count() or 1) if torch.cuda.is_available() else 0
    if workers:
        inputs.preload(cfg, sorted({*train_table.year, *check_table.year}))

    def loader(table: pd.DataFrame, shift: bool, shuffle: bool) -> DataLoader:
        data = dataset.Windows(cfg, spec, table, norm, shift)
        return DataLoader(
            data,
            batch_size=t.batch_size,
            shuffle=shuffle,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    checks = [k for k in ("known", "unseen") if (check_table.known == (k == "known")).any()]
    check_loaders = [
        loader(check_table[check_table.known == (k == "known")], shift=False, shuffle=False)
        for k in checks
    ]
    net = build(cfg, len(channels(spec.variant)))
    task = Task(net, t.lr, t.weight_decay, t.epochs, t.warmup_epochs, checks)
    ema = EMA() if t.ema else None
    trainer = L.Trainer(
        max_epochs=t.epochs,
        accelerator="auto",
        devices=1,
        precision=t.precision,
        callbacks=[ema] if ema else [],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    step(f"{len(train_table)} training and {len(check_table)} check patches")
    start = time.time()
    trainer.fit(task, loader(train_table, t.shifted_windows, shuffle=True), check_loaders or None)
    seconds = time.time() - start

    folder.mkdir(parents=True, exist_ok=True)
    resolved = cfg.model_dump(mode="json") | {"runs": {run_name: spec.model_dump(mode="json")}}
    resolved["scaler"] = {k: list(v) for k, v in norm.items()}
    (folder / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    pd.DataFrame(task.curve, columns=list(CURVE_COLUMNS)).to_csv(folder / "curve.csv", index=False)
    if ema:
        save(cfg.paths.model(run_name), net, ema.final)
        save(folder / "model_ema.ckpt", net, net.state_dict())
    else:
        save(cfg.paths.model(run_name), net, net.state_dict())
    last = task.curve[-1]
    report.write(
        cfg,
        f"train-{run_name}",
        {
            "training_patches": len(train_table),
            "check_patches_known": int(check_table.known.sum()),
            "check_patches_unseen": int((~check_table.known).sum()),
            "epochs": t.epochs,
            "seconds_per_epoch": round(seconds / t.epochs, 1),
            "device": str(trainer.strategy.root_device),
            # None: the run has no check patches of this kind (map runs train on all years).
            **{
                k: None if math.isnan(last[k]) else last[k]
                for k in ("train_mae", "check_mae_known", "check_mae_unseen")
            },
        },
    )
