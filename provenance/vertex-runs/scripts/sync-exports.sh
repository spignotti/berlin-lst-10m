#!/usr/bin/env bash
# Fetch validation-only per-patch exports (never anything under sealed/).
set -euo pipefail
cd ~/code/berlin-lst-downscaling
W=scripts/operators/with-gcp-operator.sh; E=~/vertex-runs/exports; B=gs://berlin-lst-training-data/qa/modeling/vertex-smoke
for arm in l1 l2 l3 l4 l5 loo-m loo-s no-ndvi-ndwi no-red-nir-idx; do for s in 0 1 2; do
  m=v6m-070b33c-$arm-seed$s-ep40-cos; [ -f $E/matrix/$m.parquet ] || $W -- gcloud storage cp -q $B/v6m-070b33c-val-rescore-notest-r2/$m/eval_validation_patches.parquet $E/matrix/$m.parquet 2>/dev/null || echo "missing matrix $m"
  for p in v6sh-3dd308c v6sh-99a71cf; do h=$p-$arm-seed$s-ep40-cos-notest
    [ -f $E/holdout/$h.parquet ] && continue
    $W -- gcloud storage cp -q $B/$h/eval_validation_patches.parquet $E/holdout/$h.parquet 2>/dev/null || continue
    $W -- gcloud storage cp -q $B/$h/evidence.json $E/holdout/$h.evidence.json 2>/dev/null || true
    $W -- gcloud storage cp -q $B/$h/epoch_metrics.json $E/holdout/$h.epoch_metrics.json 2>/dev/null || true
  done
done; done
ls $E/matrix | wc -l; ls $E/holdout/*.parquet | wc -l
