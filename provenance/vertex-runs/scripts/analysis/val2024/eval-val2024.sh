#!/usr/bin/env bash
# validation 2024 only; reads its inputs from a folder named test2025/, no test-year values
# Val 2024: same pairs and rule as eval-test2025.sh, on the validation re-score exports
# (GCS qa/modeling/vertex-smoke/v6m-070b33c-val-rescore-notest-r2, copied to ./patches).
# Code state: the archived working repository (BLST_OLD_REPO) main 4b9bbbe (.venv python); tool checked bit-identical against the test run (b256fc0) on A_L2-L1.
# Bootstrap: scene unit, B=10000, rng 0 (tool defaults). Run from this directory.
set -euo pipefail
H=~/vertex-runs; D=$H/analysis/val2024; M=$D/patches; O=$D/pairs; mkdir -p "$O"
NAIVE=$H/test2025/naive-full/eval_validation_patches.parquet
RF=$H/test2025/rf-full
cd "${BLST_OLD_REPO:?set BLST_OLD_REPO to the archived working repository}"
arm() { echo $M/v6m-070b33c-$1-seed{0,1,2}-ep40-cos/eval_validation_patches.parquet; }
run() { name=$1; a=$2; b=$3
  .venv/bin/python scripts/analyze_scene_bootstrap.py --split validation --arm-a $a --arm-b $b \
    --overpass-sensitivity --output-prefix "$O/$name" > "$O/$name.log" 2>&1 && echo "ok $name" || echo "FAIL $name"; }
run A_L2-L1 "$(arm l2)" "$(arm l1)"
run A_L3-L2 "$(arm l3)" "$(arm l2)"
run A_L4-L3 "$(arm l4)" "$(arm l3)"
run A_L5-L4 "$(arm l5)" "$(arm l4)"
run B_LOOM-L4 "$(arm loo-m)" "$(arm l4)"
run B_LOOS-L4 "$(arm loo-s)" "$(arm l4)"
run B_L3-L4 "$(arm l3)" "$(arm l4)"
run B_NONDVI-L4 "$(arm no-ndvi-ndwi)" "$(arm l4)"
run B_NOREDNIR-L4 "$(arm no-red-nir-idx)" "$(arm l4)"
run C_L1-Naive "$(arm l1)" "$NAIVE"
run C_L4-Naive "$(arm l4)" "$NAIVE"
run C_L1-RF1 "$(arm l1)" "$RF/eval_stage1_validation_patches.parquet"
run C_L4-RF4 "$(arm l4)" "$RF/eval_stage4_validation_patches.parquet"
run K_L4-L1 "$(arm l4)" "$(arm l1)"
