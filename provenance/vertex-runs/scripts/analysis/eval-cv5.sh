#!/usr/bin/env bash
# CV evaluation L1/L4 seed 0, cv5 folds. Usage: eval-cv5.sh <output-prefix>
set -euo pipefail
E=~/vertex-runs/exports/cv; M=~/vertex-runs/exports/matrix
args=()
for k in 0 1 2 3 4; do
  fs=( $(ls $E/v6cv-dd6805d-l[14]-cv5-fold$k-*.parquet 2>/dev/null || true) )
  (( ${#fs[@]} )) && args+=(--fold-export cv5-fold$k "${fs[@]}")
done
cd "${BLST_OLD_REPO:?set BLST_OLD_REPO to the archived working repository checked out at dd6805d}"
uv run python scripts/analyze_spatial_holdout.py \
  --matrix-export $M/v6m-070b33c-l1-seed0-ep40-cos.parquet $M/v6m-070b33c-l4-seed0-ep40-cos.parquet \
  "${args[@]}" --output-prefix "$1"
