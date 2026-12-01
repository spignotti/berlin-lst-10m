# reads the 2025 test year; reported once, never used for a decision
# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Shared helpers for the context-by-Stadtstruktur analysis (exploratory, no training).

Local forward passes of the frozen v6 checkpoints over the local shared caches. Nothing in the
repo is changed; this module only imports from it.
"""

from __future__ import annotations

import json
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import DataLoader

from berlin_lst_downscaling.modeling import v6_val_rescore as rescore
from berlin_lst_downscaling.modeling.channels import selection_from_config
from berlin_lst_downscaling.modeling.patches import collate_real_batch
from berlin_lst_downscaling.modeling.real_task import CachedRealPatchDataset

ROOT = Path.home() / "vertex-runs"
OUT = ROOT / "analysis" / "kontext-stadtstruktur"
CACHE_BASE = ROOT / "test2025" / "matrix-test"
PRED_DIR = OUT / "predictions"
HOLDOUT_EXPORTS = ROOT / "exports" / "holdout"
MATRIX_VAL_EXPORTS = ROOT / "exports" / "matrix"
GCS_PREFIX = "gs://<data-bucket>/qa/modeling/vertex-smoke"

ARM_SLUG = {
    "L1": "l1", "L2": "l2", "L3": "l3", "L4": "l4", "L5": "l5",
    "LOO-M": "loo-m", "LOO-S": "loo-s",
    "NO-NDVI-NDWI": "no-ndvi-ndwi", "NO-RED-NIR-IDX": "no-red-nir-idx",
}  # fmt: skip


def holdout_label(arm: str, seed: int) -> str:
    sha = "99a71cf" if arm in ("L1", "L4") and seed == 0 else "3dd308c"
    return f"v6sh-{sha}-{ARM_SLUG[arm]}-seed{seed}-ep40-cos-notest"


def open_cache(name: str) -> rescore.ValidationCache:
    """Reopen a local shared cache (built earlier with the published scaler); read-only."""
    root = CACHE_BASE / name
    manifest = json.loads((root / "manifest.json").read_text())
    return rescore.ValidationCache(
        root=root,
        provenance=manifest["provenance"],
        patch_ids=tuple(manifest["patch_ids"]),
        scope={},
        build_seconds=0.0,
        source_channels=int(manifest["active_channels"]),
    )


def make_loader(cache, cfg, indices=None, remap=None):
    sel = selection_from_config(cfg)
    idx = range(len(cache.patch_ids)) if indices is None else indices
    dataset = CachedRealPatchDataset(cache.root, cache.provenance, idx, remap)
    return DataLoader(
        dataset,
        batch_size=int(cfg.data.batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=partial(
            collate_real_batch, n_active_channels=sel.n_active, channel_indices=sel.indices
        ),
    )


def download_checkpoint(label: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    uri = f"{GCS_PREFIX}/{label}/best.ckpt"
    subprocess.run(["gsutil", "-q", "cp", uri, str(dest)], check=True)
    return dest.stat().st_size


def patch_abs_sums(columns: dict[str, np.ndarray]) -> dict[str, tuple[float, int]]:
    """Per patch: (sum of |prediction - target| in K, valid cells) from cell columns."""
    err = np.abs(columns["prediction_k"].astype(np.float64) - columns["target_k"].astype(np.float64))
    out: dict[str, list[float]] = {}
    for pid, e in zip(columns["patch_id"].tolist(), err.tolist(), strict=True):
        acc = out.setdefault(pid, [0.0, 0])
        acc[0] += e
        acc[1] += 1
    return {k: (v[0], int(v[1])) for k, v in out.items()}


def reference_patch_sums(path: Path) -> dict[str, tuple[float, int]]:
    t = pq.read_table(path, columns=["patch_id", "abs_error_sum", "valid_cells"]).to_pandas()
    return {
        r.patch_id: (float(r.abs_error_sum), int(r.valid_cells))
        for r in t.itertuples(index=False)
    }


def max_patch_deviation(
    got: dict[str, tuple[float, int]], ref: dict[str, tuple[float, int]], only: set[str] | None = None
) -> tuple[float, int]:
    """Largest relative gap of per-patch abs-error sums and number of valid-cell mismatches."""
    worst, bad = 0.0, 0
    for pid, (s, n) in got.items():
        if only is not None and pid not in only:
            continue
        rs, rn = ref[pid]
        bad += int(rn != n)
        worst = max(worst, abs(s - rs) / max(abs(rs), 1e-9))
    return worst, bad
