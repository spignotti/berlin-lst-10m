#!/usr/bin/env bash
# Holdout evaluation, 9 arms + TESSERA + baselines (naive, RF stage 1 and 4). Usage: eval-holdout-tessera.sh <output-prefix> [extra args]
set -euo pipefail
X=~/vertex-runs/exports; T=$X/tessera
RF=$X/spatial-analysis-runs/random-forest-v6-notest/random-forest-v6-val-full-20261109T003033Z-2015-3360645
out=$1; shift
cd "${BLST_OLD_REPO:?set BLST_OLD_REPO to the archived working repository checked out at dd6805d}"
uv run python scripts/analyze_spatial_holdout.py \
  --matrix-export $X/matrix/v6m-*.parquet $(ls $T/v6cv-dd6805d-tessera-temporal-seed*.parquet) \
  --holdout-export $X/holdout/v6sh-*.parquet $(ls $T/v6cv-dd6805d-tessera-seed*.parquet) \
  --baseline-export $X/baselines/naive-20261118/eval_validation_patches.parquet $RF/eval_stage1_validation_patches.parquet $RF/eval_stage4_validation_patches.parquet \
  --tessera-scope $(ls $T/v6cv-dd6805d-tessera-seed*.evidence.json | head -1) \
  --output-prefix "$out" "$@"
