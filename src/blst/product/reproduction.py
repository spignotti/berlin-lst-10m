"""Reproduction check: block1000 scene inference on validation patches against an export.

The new path runs on each patch's exact 160 px window. The score is the export
score: clamp the prediction, pool 10×10 with an arithmetic mean, then sum the
absolute error on the patch's 100 m eligibility mask and native target. SSIM
is not computed. Any split other than validation is refused before the
checkpoint is opened and before a feature window is read.

A patch fails when valid_cells differ or the relative difference of
abs_error_sum exceeds 1e-4.
"""

from __future__ import annotations

import io
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq
import rasterio
import torch
from torch import Tensor

from blst.data.training.paths import patch_index_parquet
from blst.io import RunLogSession, ensure_gdal_gcs_auth, log_event, read_bytes
from blst.model.aggregation import AGGREGATION_ARITHMETIC
from blst.model.contracts import REAL_PATCH_PX
from blst.model.metrics import (
    clamp_eval_prediction,
    masked_abs_error_sums,
    pool_10m_to_100m,
)
from blst.model.channels import selection_from_config
from blst.model.patches import (
    PatchRef,
    RealPatchReader,
    assert_scaler_matches_config,
    load_patch_refs,
    load_scaler,
    patch_index_fingerprints,
)
from blst.model.prebuilt_cache import running_code_commit
from blst.product.inference import (
    LATTICE_PX,
    PRIOR_BLOCK1000,
    InferenceProvenance,
    feature_uris,
    require_file,
    resolve_scene_landsat,
    run_scene,
    scaler_sha256,
    scene_product_paths,
    seed_from_checkpoint_name,
)
from blst.product.runtime import (
    compose_inference_config,
    load_rescore_task,
    require_device,
    resolve_checkpoint,
    ssim_range_for_checkpoint,
)
from blst.train import real_source_config, resolve_run_ssim_data_range

REPRODUCTION_RELATIVE_TOLERANCE = 1e-4


def assert_validation_split(split: str, *, patch_id: str) -> None:
    """Refuse every split other than validation. The test split stays unread."""
    if split != "validation":
        raise ValueError(
            f"{patch_id}: split {split!r} is not validation; "
            "inference reproduction refuses every other split"
        )


def require_validation_patches(patch_index_root: str, patch_ids: Sequence[str]) -> dict[str, str]:
    """Read the requested splits and refuse anything other than validation.

    Call this before a checkpoint is opened and before any feature window is
    read. A test-split id stops the reproduction gate here.
    """
    if not patch_ids:
        raise ValueError("at least one validation patch id is required")
    splits = read_patch_splits(patch_index_root, patch_ids)
    for patch_id in patch_ids:
        assert_validation_split(splits[str(patch_id)], patch_id=str(patch_id))
    return splits


def read_patch_splits(patch_index_root: str, patch_ids: Sequence[str]) -> dict[str, str]:
    """Return ``patch_id -> split`` for the requested ids. Missing ids raise."""
    uri = patch_index_parquet(patch_index_root)
    require_file(uri)
    table = pq.read_table(io.BytesIO(read_bytes(uri)), columns=["patch_id", "split"])
    wanted = {str(patch_id) for patch_id in patch_ids}
    if len(wanted) != len(tuple(patch_ids)):
        raise ValueError("patch ids must be unique")
    found: dict[str, str] = {}
    ids = table.column("patch_id").to_pylist()
    splits = table.column("split").to_pylist()
    for patch_id, split in zip(ids, splits, strict=True):
        key = str(patch_id)
        if key in wanted:
            found[key] = str(split)
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(f"patch ids not in the index: {sorted(missing)}")
    return found


def score_patch_like_export(
    prediction_10m: np.ndarray,
    target_100m: np.ndarray,
    mask_100m: np.ndarray,
) -> tuple[float, int]:
    """Return ``(abs_error_sum, valid_cells)`` the way ``score_batch_patches`` does.

    The 10 m prediction is pooled with arithmetic 10×10 means, clamped once
    with :func:`clamp_eval_prediction`, then reduced with
    :func:`masked_abs_error_sums` on the patch eligibility mask and the native
    target. SSIM is not part of the reproduction comparison.
    """
    pred = np.asarray(prediction_10m, dtype=np.float32)
    target = np.asarray(target_100m, dtype=np.float32)
    mask = np.asarray(mask_100m, dtype=bool)
    if pred.ndim == 2:
        pred_t = torch.from_numpy(pred)[None, None]
    elif pred.ndim == 3:
        pred_t = torch.from_numpy(pred)[None]
    else:
        raise ValueError(f"prediction must be (H, W) or (1, H, W), got {pred.shape}")
    if target.ndim == 2:
        target_t = torch.from_numpy(target)[None, None]
    elif target.ndim == 3:
        target_t = torch.from_numpy(target)[None]
    else:
        raise ValueError(f"target must be (H, W) or (1, H, W), got {target.shape}")
    if mask.ndim == 2:
        mask_t: Tensor = torch.from_numpy(mask)[None, None]
    elif mask.ndim == 3:
        mask_t = torch.from_numpy(mask)[None]
    else:
        raise ValueError(f"mask must be (H, W) or (1, H, W), got {mask.shape}")
    pooled = pool_10m_to_100m(pred_t, AGGREGATION_ARITHMETIC)
    pooled = clamp_eval_prediction(pooled)
    error_sum, count = masked_abs_error_sums(pooled, target_t, mask_t)
    return float(error_sum), int(count)


def relative_difference(got: float, reference: float) -> float:
    """Return ``|got - reference| / |reference|``. A zero reference matches only a zero."""
    if not math.isfinite(got) or not math.isfinite(reference):
        return math.inf
    scale = abs(reference)
    if scale == 0.0:
        return 0.0 if got == 0.0 else math.inf
    return abs(got - reference) / scale


def reproduction_mismatch(
    *,
    got_sum: float,
    got_cells: int,
    reference_sum: float,
    reference_cells: int,
    tolerance: float = REPRODUCTION_RELATIVE_TOLERANCE,
) -> str | None:
    """Return a failure reason, or None when the patch matches the export."""
    if got_cells != reference_cells:
        return f"valid_cells {got_cells} != {reference_cells}"
    difference = relative_difference(got_sum, reference_sum)
    if difference > tolerance:
        return f"relative abs_error_sum difference {difference} > {tolerance}"
    return None


def patch_bbox_10m(ref: PatchRef, *, col0_10: int, row0_10: int) -> tuple[int, int, int, int]:
    """Return the feature-COG window of one patch, the same one the reader uses."""
    col = ref.col * LATTICE_PX - col0_10
    row = ref.row * LATTICE_PX - row0_10
    return col, row, REAL_PATCH_PX, REAL_PATCH_PX


_logger = logging.getLogger(__name__)


def _export_rows(uri: str) -> dict[str, tuple[float, int]]:
    table = pq.read_table(
        io.BytesIO(read_bytes(uri)),
        columns=["patch_id", "abs_error_sum", "valid_cells"],
    )
    rows: dict[str, tuple[float, int]] = {}
    for patch_id, error_sum, cells in zip(
        table.column("patch_id").to_pylist(),
        table.column("abs_error_sum").to_pylist(),
        table.column("valid_cells").to_pylist(),
        strict=True,
    ):
        key = str(patch_id)
        if key in rows:
            raise RuntimeError(f"export has a duplicate patch_id {key!r}")
        rows[key] = (float(error_sum), int(cells))
    return rows


def _read_prediction(path: str) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def run_reproduction(
    *,
    checkpoint: str,
    config_name: str,
    patch_ids: Sequence[str],
    export: str,
    out: str,
    device: str = "cpu",
) -> int:
    """Run the check. Return 0 when every patch matches the export, else 1."""
    device_t = require_device(device)
    seed = seed_from_checkpoint_name(checkpoint)
    cfg = compose_inference_config(config_name, seed=seed)
    # Refuse a non-validation id before the checkpoint and before any feature read.
    require_validation_patches(str(cfg.patch_index_root), patch_ids)
    ensure_gdal_gcs_auth()
    source = real_source_config(cfg)
    scaler = load_scaler(source.training_root)
    assert_scaler_matches_config(cfg, scaler)
    selection = selection_from_config(cfg)
    checkpoint_path, checkpoint_sha = resolve_checkpoint(checkpoint, Path(out) / "_checkpoints")
    fingerprints = patch_index_fingerprints(source.patch_index_root)
    ssim_range = resolve_run_ssim_data_range(cfg, expected_fingerprints=fingerprints)
    ssim_range = ssim_range_for_checkpoint(checkpoint_path, ssim_range)
    task = load_rescore_task(checkpoint_path, cfg, ssim_range)
    provenance = InferenceProvenance(
        checkpoint_uri=checkpoint,
        checkpoint_sha256=checkpoint_sha,
        config_name=config_name,
        arm=str(cfg.ablation_arm),
        seed=seed,
        code_commit=running_code_commit() or "unknown",
        scaler_sha256=scaler_sha256(source.training_root),
    )
    refs = {ref.patch_id: ref for ref in load_patch_refs(source, splits=("validation",))}
    missing = [patch_id for patch_id in patch_ids if patch_id not in refs]
    if missing:
        raise RuntimeError(f"validation patch ids missing after the index filter: {missing}")
    export_rows = _export_rows(export)
    absent = [patch_id for patch_id in patch_ids if patch_id not in export_rows]
    if absent:
        raise RuntimeError(f"export is missing patch ids: {absent}")
    reader = RealPatchReader(source)
    col0_10, row0_10, _col100, _row100 = reader.analysis_offsets
    scored: list[tuple[str, float, int, float, int]] = []
    with RunLogSession(out, pipeline="inference-reproduction", run_id=uuid4().hex[:8]):
        log_event(
            _logger,
            logging.INFO,
            "inference_reproduction_start",
            patches=list(patch_ids),
            prior_mode=PRIOR_BLOCK1000,
            config_name=config_name,
        )
        for patch_id in patch_ids:
            ref = refs[patch_id]
            features_uri, feature_valid_uri = feature_uris(source.features_root, ref.scene_id)
            landsat_cog, landsat_flag = resolve_scene_landsat(source.ard_root, ref.scene_id)
            # Not masked (mask_native_invalid stays False): the export scored the plain
            # block1000 prediction. The window is one 160 px tile, so stride is moot.
            run_scene(
                task,
                scene_id=ref.scene_id,
                features_uri=features_uri,
                feature_valid_uri=feature_valid_uri,
                landsat_cog=landsat_cog,
                landsat_flag=landsat_flag,
                scaler=scaler,
                selection=selection,
                out_dir=out,
                provenance=provenance,
                prior_mode=PRIOR_BLOCK1000,
                bbox=patch_bbox_10m(ref, col0_10=col0_10, row0_10=row0_10),
                device=device_t,
                batch_size=int(cfg.data.batch_size),
            )
            tif_path, _json_path = scene_product_paths(out, ref.scene_id)
            prediction = _read_prediction(tif_path)
            target_mask = reader.read_target_and_mask(ref)
            if target_mask is None:
                raise RuntimeError(
                    f"{ref.patch_id}: target and eligibility mask are unreadable "
                    f"({dict(reader.exclusions)})"
                )
            got_sum, got_cells = score_patch_like_export(prediction, target_mask[0], target_mask[1])
            reference_sum, reference_cells = export_rows[patch_id]
            scored.append((patch_id, got_sum, got_cells, reference_sum, reference_cells))
        log_event(_logger, logging.INFO, "inference_reproduction_scored", patches=len(scored))
    print(
        "patch_id\tabs_error_sum\treference_abs_error_sum\trel_diff\t"
        "valid_cells\treference_valid_cells\tstatus"
    )
    failed = False
    for patch_id, got_sum, got_cells, reference_sum, reference_cells in scored:
        reason = reproduction_mismatch(
            got_sum=got_sum,
            got_cells=got_cells,
            reference_sum=reference_sum,
            reference_cells=reference_cells,
        )
        if reason is not None:
            failed = True
        difference = relative_difference(got_sum, reference_sum)
        rel = "inf" if difference == float("inf") else f"{difference:.6g}"
        status = "ok" if reason is None else reason
        print(
            f"{patch_id}\t{got_sum:.8g}\t{reference_sum:.8g}\t{rel}\t"
            f"{got_cells}\t{reference_cells}\t{status}"
        )
    return 1 if failed else 0
