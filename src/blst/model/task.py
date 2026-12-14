"""Lightning module: MAE on 100 m after exact 10 x 10 averaging, valid cells only."""

import math

import lightning as L
import torch
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR

from blst.model.unet import ResidualUNet
from blst.narrate import step


def pool(prediction: Tensor) -> Tensor:
    """Exact mean over 10 x 10 pixels: (B, 10n, 10n) at 10 m -> (B, n, n) at 100 m."""
    b, h, w = prediction.shape
    if h % 10 or w % 10:
        raise ValueError(f"extent {(h, w)} is not a multiple of 10")
    return prediction.reshape(b, h // 10, 10, w // 10, 10).mean(dim=(2, 4))


def abs_error(prediction: Tensor, target: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Sum of |prediction - target| over valid 100 m cells, and their number."""
    mask = valid.bool()
    if not mask.any():
        raise ValueError("no valid 100 m cell in the batch")
    return (prediction[mask] - target[mask]).abs().sum(), mask.sum()


def lr_at_epoch(epoch: int, lr: float, epochs: int, warmup: int) -> float:
    """Linear warmup over `warmup` epochs, then cosine to zero at the end (old lr_schedule)."""
    if epochs <= warmup:
        raise ValueError(f"epochs={epochs} must exceed warmup_epochs={warmup}")
    if epoch < warmup:
        return lr * (epoch + 1) / warmup
    return lr * 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / (epochs - warmup)))


class Task(L.LightningModule):
    """Training and per-epoch check of one run; check loaders are named by `checks`."""

    def __init__(
        self,
        net: ResidualUNet,
        lr: float,
        weight_decay: float,
        epochs: int,
        warmup: int,
        checks: list[str],
    ):
        super().__init__()
        self.net = net
        self.lr, self.weight_decay, self.epochs, self.warmup = lr, weight_decay, epochs, warmup
        self.checks = checks
        self.curve: list[dict] = []
        self._sums: dict[str, list] = {}

    def step(self, batch: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        x, coarse, target, valid = batch
        return abs_error(pool(self.net(x, coarse)), target, valid)

    def training_step(self, batch: tuple[Tensor, ...], batch_idx: int) -> Tensor:
        total, count = self.step(batch)
        self._add("train", total, count)
        return total / count

    def validation_step(
        self, batch: tuple[Tensor, ...], batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        self._add(self.checks[dataloader_idx], *self.step(batch))

    def on_train_epoch_start(self) -> None:
        self._sums = {}
        self._lr = self.trainer.optimizers[0].param_groups[0]["lr"]

    def on_train_epoch_end(self) -> None:
        mae = {k: float(total / count) for k, (total, count) in self._sums.items()}
        row = {"epoch": self.current_epoch + 1, "lr": self._lr, "train_mae": mae["train"]}
        row |= {f"check_mae_{k}": mae.get(k, float("nan")) for k in ("known", "unseen")}
        self.curve.append(row)
        checks = "".join(f", check {k} {mae[k]:.3f}" for k in self.checks if k in mae)
        step(f"epoch {row['epoch']} of {self.epochs}: train {row['train_mae']:.3f}{checks} K")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        schedule = LambdaLR(
            optimizer, lambda e: lr_at_epoch(e, self.lr, self.epochs, self.warmup) / self.lr
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": schedule, "interval": "epoch"},
        }

    def _add(self, key: str, total: Tensor, count: Tensor) -> None:
        # Summed on the device; read once per epoch, so the steps never wait for it.
        sums = self._sums.setdefault(key, [0.0, 0.0])
        sums[0] = sums[0] + total.detach().float()
        sums[1] = sums[1] + count.detach().float()
