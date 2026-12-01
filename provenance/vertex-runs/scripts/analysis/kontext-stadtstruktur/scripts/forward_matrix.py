# reads the 2025 test year; reported once, never used for a decision
# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Local forward pass of the 27 v6 matrix checkpoints over the local validation 2024 and test 2025
caches (CPU). Saves one prediction vector per run and split; gates against the retained
per-patch exports. Test 2025 is read here descriptively only (never for selection)."""
from __future__ import annotations

import json
import sys
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightning.pytorch import seed_everything

from berlin_lst_downscaling.modeling import cell_exports
from berlin_lst_downscaling.modeling import v6_val_rescore as rescore
from berlin_lst_downscaling.modeling.aggregation import resolve_aggregation_method
from berlin_lst_downscaling.modeling.v6_val_cell_export import (
    score_validation_cells,
    select_runs,
    ssim_range_for_checkpoint,
)

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

TMP = Path(os.environ.get("BLST_CKPT_TMP", "<tmp-dir>")) / "kontext-ckpt"


def main(labels: list[str]) -> None:
    torch.set_num_threads(6)
    runs = select_runs(labels)
    caches = {"validation": C.open_cache("cache-validation"), "test": C.open_cache("cache-test")}
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    fingerprints = caches["validation"].provenance["patch_index_fingerprints"]
    for run in runs:
        outs = {s: C.PRED_DIR / f"matrix_{s}_{run.run_label}.npy" for s in caches}
        if all(p.exists() for p in outs.values()):
            continue
        cfg = rescore.compose_run_config(run, output_root=str(TMP / "runs" / run.run_label))
        ssim = None
        from berlin_lst_downscaling.modeling.run import resolve_run_ssim_data_range

        ssim = resolve_run_ssim_data_range(cfg, expected_fingerprints=fingerprints)
        seed_everything(run.seed)
        dest = TMP / f"{run.run_label}.ckpt"
        t0 = time.time()
        size = C.download_checkpoint(run.run_label, dest)
        try:
            task = rescore.load_rescore_task(dest, cfg, ssim_range_for_checkpoint(dest, ssim))
            agg = resolve_aggregation_method(cfg.get("aggregation"))
            sel = rescore.checkpoint_selection_state(dest)
        finally:
            dest.unlink(missing_ok=True)
        info = {"run": run.run_label, "ckpt_bytes": size, "best_model_score": sel["best_model_score"]}
        for split, cache in caches.items():
            # in-process only: the repo's cell-export guard is validation-only; test is read
            # descriptively here (no selection).
            cell_exports.CELL_EXPORT_SPLIT = split
            cols, recheck = score_validation_cells(
                task, C.make_loader(cache, cfg), aggregation=agg, device=torch.device("cpu")
            )
            ref = (
                C.reference_patch_sums(C.MATRIX_VAL_EXPORTS / f"{run.run_label}.parquet")
                if split == "validation"
                else C.reference_patch_sums(
                    C.CACHE_BASE / run.run_label / "eval_test_patches.parquet"
                )
            )
            dev, bad = C.max_patch_deviation(C.patch_abs_sums(cols), ref)
            info[f"{split}_max_rel_patch_dev"] = dev
            info[f"{split}_cell_count_mismatch_patches"] = bad
            info[f"{split}_unclamped_mae"] = recheck
            if bad or dev > 1e-3:
                raise SystemExit(f"GATE FAILED {run.run_label} {split}: dev={dev} bad={bad}")
            cells_path = C.PRED_DIR / f"cells_{split}.parquet"
            frame = pd.DataFrame({k: cols[k] for k in ("scene_id", "patch_id", "row", "col", "target_k")})
            if not cells_path.exists():
                frame.to_parquet(cells_path)
            else:
                old = pd.read_parquet(cells_path)
                assert old.equals(frame), "cell order differs between runs"
            np.save(outs[split], cols["prediction_k"].astype(np.float32))
        if abs(info["validation_unclamped_mae"] - sel["best_model_score"]) > 1e-3:
            raise SystemExit(f"GATE FAILED best score {run.run_label}")
        info["seconds"] = time.time() - t0
        print(json.dumps(info), flush=True)
        with (C.OUT / "forward_matrix_log.jsonl").open("a") as fh:
            fh.write(json.dumps(info) + "\n")


if __name__ == "__main__":
    labels = sys.argv[1:] or [r.run_label for r in rescore.rescore_inventory()]
    main(labels)
