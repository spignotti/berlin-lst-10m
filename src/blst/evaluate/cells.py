"""Validation-only per-cell export for selected frozen v6 matrix checkpoints.

For a list of matrix run labels this scores the retained ``best.ckpt`` of each run on the
2024 validation split and writes one row per valid 100 m cell (``blst.model.cell_exports``).
It is the input the spatial error analysis (``blst-evaluate spatial-error``) needs and the
per-patch rescore export does not carry: signed errors on the grid.

No training step runs and no checkpoint is written. No test (2025) ref, metric or export is
loaded: every run is composed with ``evaluate_test=false`` and the shared cache is built for
the validation split only, both through the rescore's own functions. Checkpoint identity,
strict loading, the hyper-parameter comparison and the best-score recheck are the rescore's.

Outputs are local and create-only (an existing output stops the job before any work)::

    <output_root>/<run-label>/eval_validation_cells.parquet
    <output_root>/cell_export_manifest.json
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch import seed_everything
from torch.utils.data import DataLoader

from blst.evaluate import rescore
from blst.io import log_event
from blst.model.aggregation import AggregationMethod, resolve_aggregation_method
from blst.model.cell_exports import (
    CELL_EXPORT_FILENAME,
    CELL_EXPORT_SCHEMA_VERSION,
    CELL_EXPORT_SPLIT,
    cell_columns_from_batch,
    concat_cell_columns,
    write_cell_export,
)
from blst.model.contracts import RealBatch, validate_real_batch
from blst.model.evaluation_exports import EvaluationIdentity
from blst.model.metrics import MaskedMAE, pool_10m_to_100m
from blst.model.patches import patch_index_fingerprints
from blst.model.task import RealLSTTask
from blst.product.runtime import load_rescore_task, resolve_checkpoint, ssim_range_for_checkpoint
from blst.train import real_source_config, resolve_run_ssim_data_range
from blst.util import sha256_file

_logger = logging.getLogger(__name__)

MANIFEST_NAME = "cell_export_manifest.json"
MANIFEST_SCHEMA_VERSION = 1


def select_runs(
    run_labels: Sequence[str], *, checkpoint_root: str, output_root: Path
) -> tuple[rescore.RescoreRun, ...]:
    """Return the matrix runs named by ``run_labels``, in the given order.

    The inventory's per-patch export URIs are not used here; they point below ``output_root``.
    """
    if not run_labels:
        raise ValueError("no run labels given")
    if len(set(run_labels)) != len(run_labels):
        raise ValueError("duplicate run label")
    inventory = rescore.rescore_inventory(
        checkpoint_root=checkpoint_root, export_root=str(output_root)
    )
    by_label = {run.run_label: run for run in inventory}
    unknown = [label for label in run_labels if label not in by_label]
    if unknown:
        raise ValueError(f"run labels outside the frozen v6 matrix: {unknown}")
    return tuple(by_label[label] for label in run_labels)


def score_validation_cells(
    task: RealLSTTask,
    loader: DataLoader[RealBatch],
    *,
    aggregation: AggregationMethod,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], float]:
    """Score every validation batch; return the cell columns and the unclamped MAE recheck."""
    recheck = MaskedMAE()
    parts: list[dict[str, np.ndarray]] = []
    with torch.inference_mode():
        for batch in loader:
            validate_real_batch(batch, n_active_channels=task.n_active_channels)
            dev_batch = dataclasses.replace(
                batch,
                features=batch.features.to(device),
                lst_prior=batch.lst_prior.to(device),
                target_100m=batch.target_100m.to(device),
                mask_100m=batch.mask_100m.to(device),
            )
            prediction = task(dev_batch).float().cpu()
            if not torch.isfinite(prediction).all():
                raise RuntimeError("checkpoint produced non-finite predictions")
            pooled = pool_10m_to_100m(prediction, aggregation, batch.mask_100m)
            recheck.update(pooled, batch.target_100m, batch.mask_100m)
            try:
                parts.append(
                    cell_columns_from_batch(
                        pooled, batch.target_100m, batch.mask_100m, batch.metadata
                    )
                )
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
    if not parts:
        raise RuntimeError("validation scoring produced no cells")
    return concat_cell_columns(parts), float(recheck.compute())


def run_cell_export(
    *, run_labels: Sequence[str], checkpoint_root: str, output_root: Path, device: str
) -> dict[str, object]:
    """Write one validation cell export per run label and a local manifest."""
    runs = select_runs(run_labels, checkpoint_root=checkpoint_root, output_root=output_root)
    export_paths = {
        run.run_label: output_root / run.run_label / CELL_EXPORT_FILENAME for run in runs
    }
    manifest_path = output_root / MANIFEST_NAME
    for path in (manifest_path, *export_paths.values()):
        if path.exists():
            raise FileExistsError(f"create-only output already exists: {path}")
    cfgs = {
        run.run_label: rescore.compose_run_config(
            run, output_root=str(output_root / "runs" / run.run_label)
        )
        for run in runs
    }
    rescore.assert_shared_data_identity(list(cfgs.values()))
    ref_cfg = max(cfgs.values(), key=lambda c: int(c.data.cache_max_bytes))
    source = real_source_config(ref_cfg)
    fingerprints = patch_index_fingerprints(source.patch_index_root)
    ssim_range = resolve_run_ssim_data_range(ref_cfg, expected_fingerprints=fingerprints)
    output_root.mkdir(parents=True, exist_ok=True)

    log_event(_logger, logging.INFO, "cell_export_cache_build_start", runs=len(runs))
    cache = rescore.build_validation_cache(ref_cfg, output_root / "cache")

    entries: list[dict[str, object]] = []
    for run in runs:
        cfg = cfgs[run.run_label]
        seed_everything(run.seed)
        aggregation = resolve_aggregation_method(cfg.get("aggregation"))
        ckpt_path, ckpt_sha256 = resolve_checkpoint(
            run.checkpoint_uri, output_root / "checkpoints" / run.run_label
        )
        try:
            selection = rescore.checkpoint_selection_state(ckpt_path)
            task = load_rescore_task(
                ckpt_path, cfg, ssim_range_for_checkpoint(ckpt_path, ssim_range)
            ).to(device)
            columns, recomputed = score_validation_cells(
                task,
                rescore.validation_loader(cache, cfg),
                aggregation=aggregation,
                device=torch.device(device),
            )
        finally:
            # Only the copy fetched from a remote prefix is removed, never a local source.
            if not Path(run.checkpoint_uri).is_file():
                ckpt_path.unlink(missing_ok=True)
        best_score = selection["best_model_score"]
        if not isinstance(best_score, float):
            raise RuntimeError(f"{run.run_label}: checkpoint carries no best_model_score")
        rescore.assert_recomputed_best_score(run.run_label, recomputed, best_score)
        patches = len(set(columns["patch_id"].tolist()))
        if patches != len(cache.patch_ids):
            raise RuntimeError(
                f"{run.run_label}: cells cover {patches} patches, cache holds "
                f"{len(cache.patch_ids)}"
            )
        export_path = write_cell_export(
            columns,
            export_paths[run.run_label],
            identity=EvaluationIdentity(
                arm=run.arm_id, seed=run.seed, run_id=run.run_label, checkpoint=run.checkpoint_uri
            ),
            split=CELL_EXPORT_SPLIT,
            aggregation=str(aggregation),
        )
        error = columns["prediction_k"].astype(np.float64) - columns["target_k"].astype(np.float64)
        entries.append(
            {
                "arm": run.arm_id,
                "seed": run.seed,
                "config_name": run.config_name,
                "run_label": run.run_label,
                "hydra_overrides": list(run.hydra_overrides),
                "checkpoint": {
                    "uri": run.checkpoint_uri,
                    "sha256": ckpt_sha256,
                    "best_model_score": best_score,
                },
                "recomputed_validation_mae_100m": recomputed,
                "clamped_validation_mae_100m": float(np.abs(error).mean()),
                "cells": int(error.size),
                "patches": patches,
                "scenes": len(set(columns["scene_id"].tolist())),
                "export": {
                    "path": export_path.relative_to(output_root).as_posix(),
                    "sha256": sha256_file(str(export_path)),
                    "bytes": export_path.stat().st_size,
                    "schema_version": CELL_EXPORT_SCHEMA_VERSION,
                },
                "split": CELL_EXPORT_SPLIT,
                "evaluate_test": False,
            }
        )
        log_event(_logger, logging.INFO, "cell_export_run_done", run_label=run.run_label)

    manifest: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "kind": "v6_validation_cell_export",
        "evaluate_test": False,
        "split": CELL_EXPORT_SPLIT,
        "splits_read": list(rescore.RESCORE_SPLITS),
        "test_split": "not_read",
        "matrix_source_sha": rescore.MATRIX_SOURCE_SHA,
        "device": device,
        "uploaded": False,
        "patch_cache": {
            "patches": len(cache.patch_ids),
            "provenance_sha256": cache.provenance_sha256,
            "build_seconds": cache.build_seconds,
        },
        "source_roots": cache.provenance.get("source_roots"),
        "patch_index_fingerprints": fingerprints,
        "runs": entries,
        "created_at": datetime.now(UTC).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest
