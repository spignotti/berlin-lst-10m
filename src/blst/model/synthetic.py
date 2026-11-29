"""Deterministic contract-shaped synthetic data: the CPU lifecycle fixture.

Seeded batches in the real batch contract (features, prior, 16x16 target and
a partially valid mask) so the masked L1 loss, the masked-MAE checkpoint
selection and the reload check run on a CPU without any data bucket. The
data is a toy and says nothing about LST; a finite loss proves wiring only.

The generator is seeded once per module from ``seed``, so a configured seed
reproduces identical tensors, batches and splits across runs.
"""

from __future__ import annotations

import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from blst.data.training.contracts import cell_id
from blst.model.contracts import (
    POOL_FACTOR,
    PRIOR_AFFINE_OFFSET_K,
    PRIOR_AFFINE_SCALE_K,
    REAL_PATCH_CELLS,
    REAL_PATCH_PX,
    RealBatch,
    RealSampleMeta,
)
from blst.model.metrics import pool_10m_to_100m

# Synthetic identifiers follow the published cell-ID convention
# (data/training/contracts.py) so metadata stays contract-shaped.
_CELL_TEMPLATE = "E{0}N{1}"
_SCENE_TEMPLATE = "SYNTH_SCENE_{0}"
_CONTRACT_SCENE_TEMPLATE = "SYNTH_CONTRACT_SCENE_{0}"

# The contract lifecycle trains on train/validation/test; the test split is
# read for parity with the real reader but never selected on.
_CONTRACT_SPLITS = ("train", "validation", "test")
_CONTRACT_SPLIT_YEARS = {"train": 2021, "validation": 2024, "test": 2025}


class _ContractSyntheticDataset(Dataset[RealBatch]):
    """Pre-collated contract-shaped batches for one split (deterministic order)."""

    def __init__(self, batches: list[RealBatch]) -> None:
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int) -> RealBatch:
        return self.batches[idx]


class ContractSyntheticDataModule(LightningDataModule):
    """Deterministic contract-shaped synthetic batches — the GCS-free gate.

    Same tensor contract as the published real path: ``(B, 28, 160, 160)``
    features, a prior channel normalized by the fixed contract affine, and
    ``(B, 1, 16, 16)`` target/mask. It exercises the masked L1 loss, the
    masked-MAE selection metric, and the checkpoint/reload lifecycle without
    reading GCS.

    Unlike :class:`SyntheticDataModule` (the all-valid MSE fixture), the mask
    here is partially valid by construction: the first row and column are
    ineligible, so the invalid cells must be selected out rather than counted.
    Invalid target cells carry ``NaN`` so a masking regression cannot hide.

    This is still a wiring fixture, not a model of LST. Nothing here claims
    training quality; the geometry and loss are the only contract claims.
    """

    def __init__(
        self,
        n_active_channels: int = 28,
        batch_size: int = 4,
        n_train: int = 8,
        n_val: int = 4,
        n_test: int = 4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.n_active_channels = n_active_channels
        self.batch_size = batch_size
        self.n_train = n_train
        self.n_val = n_val
        self.n_test = n_test
        self.seed = seed
        self._datasets: dict[str, _ContractSyntheticDataset] = {}

    def setup(self, stage: str | None = None) -> None:
        counts = {"train": self.n_train, "validation": self.n_val, "test": self.n_test}
        generator = torch.Generator().manual_seed(self.seed)
        self._datasets = {
            split: self._generate(split, counts[split], generator) for split in _CONTRACT_SPLITS
        }

    def _generate(
        self, split: str, n: int, generator: torch.Generator
    ) -> _ContractSyntheticDataset:
        patch = REAL_PATCH_PX
        cells = REAL_PATCH_CELLS
        channels = self.n_active_channels

        features = torch.randn(n, channels, patch, patch, generator=generator)

        # Prior: a smooth low-frequency field at 100 m resolution, block-expanded
        # to 10 m and normalized by the same fixed affine the real reader uses,
        # so the model input channel is in the contract's [-1, 1] range.
        cell_noise = torch.randn(n, 1, cells, cells, generator=generator)
        prior_norm = 0.2 * torch.tanh(cell_noise)
        prior = prior_norm.repeat_interleave(POOL_FACTOR, dim=2).repeat_interleave(
            POOL_FACTOR, dim=3
        )

        # Target: a learnable function of the pooled features plus the prior,
        # placed inside the physical LST range so SSIM's data_range is honest.
        pooled = pool_10m_to_100m(features)
        weights = torch.linspace(0.1, 1.0, channels).view(1, channels, 1, 1)
        signal = (pooled * weights).mean(dim=1, keepdim=True)
        target = PRIOR_AFFINE_OFFSET_K + PRIOR_AFFINE_SCALE_K * (
            0.25 * torch.tanh(2.0 * signal) + 0.1 * prior_norm
        )

        # Partial mask: first row and column ineligible (a solid 15x15 valid
        # block, so masked SSIM still has supported windows). The invalid
        # cells carry NaN targets to prove the loss selects them out.
        mask = torch.ones(n, 1, cells, cells, dtype=torch.bool)
        mask[:, :, 0, :] = False
        mask[:, :, :, 0] = False
        target = target.masked_fill(~mask, float("nan"))

        year = _CONTRACT_SPLIT_YEARS[split]
        metadata = []
        for i in range(n):
            row = 5800 + i
            col = 3690 + i
            scene_id = _CONTRACT_SCENE_TEMPLATE.format(i)
            metadata.append(
                RealSampleMeta(
                    patch_id=f"{scene_id}:{cell_id(row, col)}",
                    scene_id=scene_id,
                    split=split,
                    year=year,
                    row=row,
                    col=col,
                    filled_feature_pixels=0,
                )
            )
        # Collate once, in deterministic order, so the Dataset mirrors the real
        # module's pre-collated shape and ``stats`` can read the batch list.
        batches = [
            RealBatch(
                features=features[start : start + self.batch_size],
                lst_prior=prior[start : start + self.batch_size],
                target_100m=target[start : start + self.batch_size],
                mask_100m=mask[start : start + self.batch_size],
                metadata=metadata[start : start + self.batch_size],
            )
            for start in range(0, n, self.batch_size)
        ]
        return _ContractSyntheticDataset(batches)

    def stats(self) -> dict[str, object]:
        """Describe the synthetic read in the same shape as the real module.

        Keeps the shared lifecycle's ``data_scope.json`` uniform across both
        contract-shaped paths; the synthetic path has no exclusions.
        """
        patch_ids = {
            split: [meta.patch_id for batch in dataset.batches for meta in batch.metadata]
            for split, dataset in self._datasets.items()
        }
        return {
            "batches_per_split": {s: len(d) for s, d in self._datasets.items()},
            "patches_per_split": {s: len(ids) for s, ids in patch_ids.items()},
            "patch_ids": patch_ids,
            "exclusions": {},
        }

    # Lightning hooks — default samplers are deterministic under a fixed
    # generator and shuffle=False.

    def train_dataloader(self) -> DataLoader[RealBatch]:
        return DataLoader(self._datasets["train"], batch_size=None, shuffle=False)

    def val_dataloader(self) -> DataLoader[RealBatch]:
        return DataLoader(self._datasets["validation"], batch_size=None, shuffle=False)

    def test_dataloader(self) -> DataLoader[RealBatch]:
        return DataLoader(self._datasets["test"], batch_size=None, shuffle=False)


__all__ = ["ContractSyntheticDataModule"]
