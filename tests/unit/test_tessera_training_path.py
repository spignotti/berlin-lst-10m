"""TESSERA training path: loader replaces morphology/shadows; task uses the adapter."""

from __future__ import annotations

import numpy as np
import torch

from blst.config import compose_config
from blst.model.contracts import RealBatch, RealSampleMeta
from blst.model.patches import RealSample, collate_real_batch
from blst.model.tessera_adapter import (
    TesseraRealLSTTask,
    tessera_kept_channel_indices,
)


def _patch_meta(year: int = 2024) -> RealSampleMeta:
    return RealSampleMeta(
        patch_id=f"scene:{year}",
        scene_id="LC09_L2SP_000000",
        split="train",
        year=year,
        row=0,
        col=0,
        filled_feature_pixels=0,
    )


def test_tessera_task_forward_cpu() -> None:
    torch.manual_seed(0)
    assert len(tessera_kept_channel_indices()) == 14
    task = TesseraRealLSTTask(n_kept_channels=14, tessera_adapter_width=8, base_width=8, depth=2)
    task.eval()
    kept = torch.randn(2, 14, 160, 160)
    embedding = torch.randn(2, 128, 160, 160)
    batch = RealBatch(
        features=kept,
        lst_prior=torch.zeros(2, 1, 160, 160),
        target_100m=torch.full((2, 1, 16, 16), 290.0),
        mask_100m=torch.ones(2, 1, 16, 16, dtype=torch.bool),
        metadata=[_patch_meta(), _patch_meta()],
        tessera_embedding=embedding,
    )
    with torch.inference_mode():
        out = task(batch)
    # Tessera arm predicts at 10 m like the main arm (160x160 contract patch).
    assert tuple(out.shape) == (2, 1, 160, 160)


def test_collate_attaches_embedding_and_keeps_14(monkeypatch) -> None:
    features = np.arange(22 * 8 * 8, dtype=np.float32).reshape(22, 8, 8)
    sample = RealSample(
        meta=_patch_meta(),
        features=features,
        lst_prior_k=np.zeros((1, 8, 8), dtype=np.float32),
        target_100m=np.full((1, 2, 2), 290.0, dtype=np.float32),
        mask_100m=np.ones((1, 2, 2), dtype=bool),
    )

    def _fake_window(root: str, year: int, *, row_100m: int, col_100m: int) -> tuple:
        assert root == "gs://example/tessera"
        assert year == 2024
        return np.ones((8, 8, 128), dtype=np.float32), np.ones((8, 8), dtype=bool)

    monkeypatch.setattr(
        "blst.data.embeddings.loader.load_patch_embedding",
        _fake_window,
    )
    batch = collate_real_batch(
        [sample], n_active_channels=22, embeddings_root="gs://example/tessera"
    )
    assert batch.features.shape == (1, 14, 8, 8)
    assert batch.tessera_embedding is not None
    assert batch.tessera_embedding.shape == (1, 128, 8, 8)
    plain = collate_real_batch([sample], n_active_channels=22)
    assert plain.tessera_embedding is None
    assert plain.features.shape == (1, 22, 8, 8)


def test_modeling_run_reads_tessera_enabled() -> None:
    cfg = compose_config("modeling", "tessera_arm")
    assert bool(cfg.data.tessera_enabled) is True
    assert int(cfg.model.tessera_adapter_width) == 8


def test_adapter_in_optimizer_and_nan_zero_filled() -> None:
    task = TesseraRealLSTTask(n_kept_channels=14, tessera_adapter_width=8, base_width=8, depth=2)
    opt = task.configure_optimizers()
    n_adapter = sum(p.numel() for p in task.adapter.parameters())
    n_opt = sum(p.numel() for group in opt.param_groups for p in group["params"])
    n_model = sum(p.numel() for p in task.model.parameters())
    assert n_adapter > 0
    assert n_opt == n_model + n_adapter
    # NaN gaps are zero-filled at the model boundary (finite prediction).
    task.eval()
    kept = torch.randn(1, 14, 160, 160)
    embedding = torch.randn(1, 128, 160, 160)
    embedding[0, :, 0, 0] = float("nan")
    batch = RealBatch(
        features=kept,
        lst_prior=torch.zeros(1, 1, 160, 160),
        target_100m=torch.full((1, 1, 16, 16), 290.0),
        mask_100m=torch.ones(1, 1, 16, 16, dtype=torch.bool),
        metadata=[_patch_meta()],
        tessera_embedding=embedding,
    )
    with torch.inference_mode():
        out = task(batch)
    assert bool(torch.isfinite(out).all())


def test_load_patch_embedding_reads_window(tmp_path) -> None:
    from affine import Affine

    from blst.data.embeddings.loader import load_patch_embedding
    from blst.data.embeddings.product import write_tessera_year_product

    rng = np.random.default_rng(3)
    quantized = rng.integers(-20, 20, size=(320, 320, 128)).astype(np.int8)
    scale = np.full((320, 320), 0.5, dtype=np.float32)
    transform = Affine(10.0, 0.0, 0.0, 0.0, -10.0, 3200.0)
    write_tessera_year_product(
        quantized=quantized,
        scale=scale,
        valid=np.isfinite(scale),
        transform=transform,
        crs="EPSG:25833",
        output_dir=str(tmp_path / "2024"),
        year=2024,
        provenance={"dataset_version": "v1.1-dclimate", "year": 2024},
    )
    embedding, valid = load_patch_embedding(str(tmp_path), 2024, row_100m=1, col_100m=2)
    assert embedding.shape == (160, 160, 128)
    assert valid.shape == (160, 160)
    assert bool(np.all(valid))


def test_tessera_task_checkpoint_roundtrip(tmp_path) -> None:
    task = TesseraRealLSTTask(n_kept_channels=14, tessera_adapter_width=8, base_width=8, depth=2)
    ckpt = str(tmp_path / "tessera.ckpt")
    from lightning.pytorch import Trainer

    trainer = Trainer(max_epochs=0, logger=False, enable_checkpointing=False)
    trainer.strategy.connect(task)
    trainer.save_checkpoint(ckpt)
    loaded = TesseraRealLSTTask.load_from_checkpoint(ckpt, map_location="cpu")
    assert loaded.n_kept_channels == 14
    assert loaded.tessera_adapter_width == 8
    assert loaded.adapter.proj.in_channels == 128


def test_collate_reads_windows_from_the_product(tmp_path) -> None:
    """Collate serves every sample from a COG window of the written product."""
    from affine import Affine

    from blst.data.embeddings.product import write_tessera_year_product

    rng = np.random.default_rng(11)
    quantized = rng.integers(-20, 20, size=(160, 320, 128)).astype(np.int8)
    scale = np.full((160, 320), 0.5, dtype=np.float32)
    transform = Affine(10.0, 0.0, 0.0, 0.0, -10.0, 1600.0)
    write_tessera_year_product(
        quantized=quantized,
        scale=scale,
        valid=np.isfinite(scale),
        transform=transform,
        crs="EPSG:25833",
        output_dir=str(tmp_path / "2024"),
        year=2024,
        provenance={"dataset_version": "v1.1-dclimate", "year": 2024},
    )
    samples = [
        RealSample(
            meta=RealSampleMeta(
                patch_id=f"scene:2024:{col}",
                scene_id="LC09_L2SP_000000",
                split="train",
                year=2024,
                row=0,
                col=col,
                filled_feature_pixels=0,
            ),
            features=rng.standard_normal((22, 160, 160)).astype(np.float32),
            lst_prior_k=np.zeros((1, 160, 160), dtype=np.float32),
            target_100m=np.full((1, 16, 16), 290.0, dtype=np.float32),
            mask_100m=np.ones((1, 16, 16), dtype=bool),
        )
        for col in (0, 16)
    ]
    batch = collate_real_batch(samples, n_active_channels=22, embeddings_root=str(tmp_path))
    assert tuple(batch.features.shape) == (2, 14, 160, 160)
    assert batch.tessera_embedding is not None
    assert tuple(batch.tessera_embedding.shape) == (2, 128, 160, 160)
    assert bool(torch.isfinite(batch.tessera_embedding).all())
    kept = list(tessera_kept_channel_indices())
    assert np.array_equal(batch.features[1].numpy(), samples[1].features[kept])
