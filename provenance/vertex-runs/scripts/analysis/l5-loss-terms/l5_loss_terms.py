# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Per-patch size of the L5 loss terms on validation 2024 (no training, read-only GCS).

Run from $BLST_OLD_REPO: .venv/bin/python <this file>
Code: repo main 4b9bbbe (modeling/metrics.py, the loss, is identical to 070b33c).
Loss terms are computed with thermal_objective_batch, one patch at a time.
"""
from __future__ import annotations
import dataclasses, json
from pathlib import Path
import torch
from berlin_lst_downscaling.modeling import v6_val_rescore as R
from berlin_lst_downscaling.modeling.metrics import (
    THERMAL_AWARE_GRAD_WEIGHT, THERMAL_AWARE_SSIM_WEIGHT, thermal_objective_batch)

OUT = Path.home() / "vertex-runs/analysis/l5-loss-terms"
runs = {r.run_label: r for r in R.rescore_inventory()}
def run_of(arm, seed): return runs[f"v6m-070b33c-{arm}-seed{seed}-ep40-cos"]

ref = run_of("l5", 0)
cfgs = {l: R.compose_run_config(r, output_root=str(OUT / "runs" / l)) for l, r in runs.items()
        if r.arm_id in ("L4", "L5")}
ref_cfg = cfgs[ref.run_label]
source = R.real_source_config(ref_cfg)
ssim_range = R.resolve_run_ssim_data_range(
    ref_cfg, expected_fingerprints=R.patch_index_fingerprints(source.patch_index_root))
L = ssim_range.data_range_k
print("L =", L, flush=True)
cache_dir = OUT / "cache"
if (cache_dir / "provenance.json").exists() or cache_dir.exists() and any(cache_dir.iterdir()):
    raise SystemExit("cache dir not empty; remove it first")
cache = R.build_validation_cache(ref_cfg, cache_dir)
print("patches", len(cache.patch_ids), flush=True)

def terms(pred, tgt, mask):
    """pred: (1,1,H,W) pooled 100 m. Returns dict of loss values and gradient norms."""
    pred = pred.clone().requires_grad_(True)
    o = thermal_objective_batch(pred, tgt, mask, data_range_k=L)
    t = {"l1": o.l1_unweighted,
         "ssim": THERMAL_AWARE_SSIM_WEIGHT * o.ssim_penalty_unweighted,
         "grad": THERMAL_AWARE_GRAD_WEIGHT * o.gradient_unweighted}
    out = {k: float(v) for k, v in t.items()}
    out["total"] = float(o.loss)
    out["ssim_supported"] = float(o.ssim_supported)
    out["ssim_pen_raw"] = float(o.ssim_penalty_unweighted)
    out["grad_raw"] = float(o.gradient_unweighted)
    for k, v in t.items():
        if v.requires_grad and float(v) != 0.0:
            (g,) = torch.autograd.grad(v, pred, retain_graph=True, allow_unused=True)
            out["gn_" + k] = 0.0 if g is None else float(g.norm())
        else:
            out["gn_" + k] = 0.0
    return out

def score(ckpt, cfg, label):
    task = R.RealLSTTask.load_from_checkpoint(str(ckpt), map_location="cpu", strict=True).eval()
    agg = R.resolve_aggregation_method(cfg.get("aggregation"))
    rows = []
    with torch.inference_mode():
        for b in R.validation_loader(cache, cfg):
            R.validate_real_batch(b, n_active_channels=task.n_active_channels)
            pred = task(b).float()
            pooled = R.pool_10m_to_100m(pred, agg, b.mask_100m)
            for i in range(pooled.shape[0]):
                with torch.enable_grad():
                    r = terms(pooled[i:i+1].clone(), b.target_100m[i:i+1], b.mask_100m[i:i+1])
                rows.append(r)
    print(label, len(rows), flush=True)
    return rows

res = {}
jobs = [(f"l5-seed{s}", OUT / f"ckpt/seed{s}/best.ckpt", run_of("l5", s)) for s in (0, 1, 2)]
jobs.append(("l4-seed2", Path.home() / "vertex-runs/final/checkpoints/v6m-070b33c-l4-seed2-ep40-cos/best.ckpt", run_of("l4", 2)))
for label, ck, run in jobs:
    res[label] = score(ck, cfgs[run.run_label], label)
(OUT / "per_patch.json").write_text(json.dumps(res))
