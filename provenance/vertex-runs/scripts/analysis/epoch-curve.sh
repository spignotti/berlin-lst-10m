#!/usr/bin/env bash
set -euo pipefail
cd "${BLST_OLD_REPO:?set BLST_OLD_REPO to the archived working repository checked out at dd6805d}"
M=~/vertex-runs/exports/epoch-metrics; H=~/vertex-runs/exports/holdout; T=~/vertex-runs/exports/tessera
for a in l1 l2 l3 l4 l5 loo-m loo-s no-ndvi-ndwi no-red-nir-idx; do
  A=$(echo $a | tr a-z A-Z)
  uv run python scripts/operators/read_epoch_curve.py --arm $A $M/matrix-$a-seed*.json \
    --holdout-arm $A-holdout $H/v6sh-*-$a-seed*-ep40-cos-notest.epoch_metrics.json
done
uv run python scripts/operators/read_epoch_curve.py --arm TESSERA $T/*temporal*.epoch_metrics.json \
  --holdout-arm TESSERA-holdout $T/v6cv-dd6805d-tessera-seed*.epoch_metrics.json
