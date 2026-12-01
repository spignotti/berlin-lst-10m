#!/usr/bin/env bash
# reads the 2025 test year; reported once, never used for a decision
# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
# Final Berlin inference (2025 and warm season 2026) for L4 seed 2 and L1 seed 0, then mosaics.
# Usage: run-final.sh <native100|block1000-masked>
# Incremental: a scene whose product already exists in the output dir is skipped, so a later
# run after new 2026 feature stacks (August/September) computes only the new scenes and overpasses.
set -euo pipefail
MODE="${1:?prior mode}"
case "$MODE" in
  native100) FLAGS=(--prior-mode native100) ;;
  block1000-masked) FLAGS=(--prior-mode block1000 --mask-native-invalid) ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
REPO=<old-repo>
CK=<archive-root>/final/checkpoints
OUT=<archive-root>/final/products/$MODE
# local copies of gs://<data-bucket>/features/{v6,v6-inference-2026} (stacks + ledger), read once
F25=<archive-root>/final/features-mirror/v6
F26=<archive-root>/final/features-mirror/v6-inference-2026
A26=gs://<data-bucket>/ard/inference/2026-s2-mosaic-v10
export GOOGLE_APPLICATION_CREDENTIALS=<adc-credentials-file> PROJ_NETWORK=OFF WANDB_MODE=offline
cd "$REPO"

todo() {  # <features_root> <year> <out_dir>: done feature scenes of the year without a product yet
  uv run python - "$1" "$2" "$3" <<'EOF'
import sys
from pathlib import Path
from berlin_lst_downscaling.modeling.inference import scenes_with_done_features
root, year, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
for s in scenes_with_done_features(root):
    if s.split("_")[3][:4] == year and not (out / s / f"{s}.lst10m.tif").exists():
        print(s)
EOF
}

for spec in "l4:v6m-070b33c-l4-seed2-ep40-cos:v6_l4_locked" "l1:v6m-070b33c-l1-seed0-ep40-cos:v6_l1_locked"; do
  IFS=: read -r arm run cfg <<<"$spec"
  for yr in 2025 2026; do
    if [[ $yr == 2025 ]]; then ROOTS=(--features-root "$F25"); FR=$F25; else ROOTS=(--features-root "$F26" --ard-root "$A26"); FR=$F26; fi
    out="$OUT/$arm/$yr"; mkdir -p "$out"
    scenes=($(todo "$FR" "$yr" "$out"))
    echo "[$arm $yr] ${#scenes[@]} new scenes"
    [[ ${#scenes[@]} -eq 0 ]] && continue
    uv run python scripts/operators/run_berlin_inference.py --checkpoint "$CK/$run/best.ckpt" --config-name "$cfg" \
      --scenes "${scenes[@]}" "${ROOTS[@]}" "${FLAGS[@]}" --stride-px 160 --device mps --mosaic --out "$out"
  done
done
echo FINAL-DONE
