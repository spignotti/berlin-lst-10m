# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Local forward pass of the spatial-holdout checkpoints (assignment v1) over the 199 validation
2024 patches on the unseen anchors (CPU). The local validation cache carries the published scaler;
the holdout models were trained with a scaler refit on the remaining train anchors (moments in
the run evidence), so the features are re-scaled with the repo's FeatureRemap. Gates: unseen
abs-error sum and valid cells must reproduce the run evidence; per-patch sums must reproduce
the retained holdout export."""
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

from berlin_lst_downscaling.modeling import v6_val_rescore as rescore
from berlin_lst_downscaling.modeling.aggregation import resolve_aggregation_method
from berlin_lst_downscaling.modeling.patch_cache import PatchCache
from berlin_lst_downscaling.modeling.patches import load_scaler
from berlin_lst_downscaling.modeling.published_cache_remap import (
    FeatureRemap,
    assert_zero_means_filled,
    scan_patch,
)
from berlin_lst_downscaling.modeling.run import resolve_run_ssim_data_range
from berlin_lst_downscaling.modeling.spatial_holdout import load_assignment, resolve_assignment_path
from berlin_lst_downscaling.modeling.v6_val_cell_export import (
    score_validation_cells,
    ssim_range_for_checkpoint,
)

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

TMP = Path(os.environ.get("BLST_CKPT_TMP", "<tmp-dir>")) / "kontext-ckpt"
ARMS = ["L1", "L3", "L4", "LOO-M", "LOO-S", "L2", "L5", "NO-NDVI-NDWI", "NO-RED-NIR-IDX"]


def build_remap(cache, evidence_path: Path):
    published = load_scaler("gs://<data-bucket>/training/v3")
    ev = json.loads(evidence_path.read_text())["full"]["summary"]["spatial_holdout"]["scaler"]
    refit = {c["name"]: c for c in ev["channels"]}
    assert tuple(published.channel_order) == tuple(cache.provenance["channel_order"])
    assert tuple(ev["channel_order"]) == tuple(published.channel_order)
    cols = [i for i, ch in enumerate(published.channels) if ch.transform != "identity"]
    for i in cols:
        assert refit[published.channels[i].name]["transform"] == published.channels[i].transform
    assert_zero_means_filled(published, tuple(range(len(published.channels))), cols)
    remap = FeatureRemap(
        columns=tuple(cols),
        published_mean=tuple(float(published.channels[i].mean) for i in cols),
        published_std=tuple(float(published.channels[i].std) for i in cols),
        refit_mean=tuple(float(refit[published.channels[i].name]["mean"]) for i in cols),
        refit_std=tuple(float(refit[published.channels[i].name]["std"]) for i in cols),
    )
    return remap, cols


def main(arms: list[str], seeds: list[int]) -> None:
    torch.set_num_threads(3)
    cache = C.open_cache("cache-validation")
    manifest = json.loads((C.CACHE_BASE / "cache-validation" / "manifest.json").read_text())
    anchors = load_assignment(resolve_assignment_path("v1")).holdout_anchors
    unseen = [
        i for i, m in enumerate(manifest["metadata"]) if (int(m["row"]), int(m["col"])) in anchors
    ]
    unseen_ids = {cache.patch_ids[i] for i in unseen}
    assert len(unseen) == 199, len(unseen)
    scenes = {manifest["metadata"][i]["scene_id"] for i in unseen}
    print("unseen patches", len(unseen), "scenes", len(scenes), flush=True)
    ev0 = C.HOLDOUT_EXPORTS / "v6sh-3dd308c-l3-seed0-ep40-cos-notest.evidence.json"
    remap, cols = build_remap(cache, ev0)
    pc = PatchCache(cache.root, cache.provenance)
    for i in unseen:
        scan_patch(pc[i], cols)
    fingerprints = cache.provenance["patch_index_fingerprints"]
    by_key = {(r.arm_id, r.seed): r for r in rescore.rescore_inventory()}
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        for seed in seeds:
            run = by_key[(arm, seed)]
            label = C.holdout_label(arm, seed)
            out = C.PRED_DIR / f"holdout_{label}.npy"
            if out.exists():
                continue
            ev = json.loads((C.HOLDOUT_EXPORTS / f"{label}.evidence.json").read_text())["full"][
                "summary"
            ]["spatial_holdout"]
            # the refit scaler must be the one used for the remap
            assert ev["scaler"]["channels"] == json.loads(ev0.read_text())["full"]["summary"][
                "spatial_holdout"
            ]["scaler"]["channels"], f"scaler differs for {label}"
            cfg = rescore.compose_run_config(run, output_root=str(TMP / "runs" / label))
            ssim = resolve_run_ssim_data_range(cfg, expected_fingerprints=fingerprints)
            seed_everything(seed)
            dest = TMP / f"{label}.ckpt"
            t0 = time.time()
            size = C.download_checkpoint(label, dest)
            try:
                task = rescore.load_rescore_task(dest, cfg, ssim_range_for_checkpoint(dest, ssim))
                agg = resolve_aggregation_method(cfg.get("aggregation"))
            finally:
                dest.unlink(missing_ok=True)
            cols_out, recheck = score_validation_cells(
                task,
                C.make_loader(cache, cfg, indices=unseen, remap=remap),
                aggregation=agg,
                device=torch.device("cpu"),
            )
            sums = C.patch_abs_sums(cols_out)
            total = sum(v[0] for v in sums.values())
            n = sum(v[1] for v in sums.values())
            rep = ev["validation_report_held_out"]
            rel = abs(total - rep["abs_error_sum"]) / rep["abs_error_sum"]
            ref = C.reference_patch_sums(C.HOLDOUT_EXPORTS / f"{label}.parquet")
            dev, bad = C.max_patch_deviation(sums, ref, only=unseen_ids)
            info = {
                "run": label, "ckpt_bytes": size, "unseen_cells": n,
                "evidence_cells": rep["valid_cells"], "abs_sum": total,
                "evidence_abs_sum": rep["abs_error_sum"], "rel_gap_abs_sum": rel,
                "unseen_mae": total / n, "evidence_mae": rep["mae_100m"],
                "max_rel_patch_dev": dev, "cell_count_mismatch_patches": bad,
                "seconds": time.time() - t0,
            }  # fmt: skip
            print(json.dumps(info), flush=True)
            if n != rep["valid_cells"] or rel > 5e-3 or bad or dev > 5e-3:
                raise SystemExit(f"GATE FAILED {label}: {info}")
            frame = pd.DataFrame(
                {k: cols_out[k] for k in ("scene_id", "patch_id", "row", "col", "target_k")}
            )
            cells_path = C.PRED_DIR / "cells_holdout.parquet"
            if not cells_path.exists():
                frame.to_parquet(cells_path)
            else:
                assert pd.read_parquet(cells_path).equals(frame), "cell order differs"
            np.save(out, cols_out["prediction_k"].astype(np.float32))
            with (C.OUT / "forward_holdout_log.jsonl").open("a") as fh:
                fh.write(json.dumps(info) + "\n")


if __name__ == "__main__":
    arms = sys.argv[1].split(",") if len(sys.argv) > 1 else ARMS
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
    main(arms, seeds)
