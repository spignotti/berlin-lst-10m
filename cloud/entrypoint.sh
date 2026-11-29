#!/usr/bin/env bash
# Thin container entrypoint for a Vertex job. Never run in tests.
#
#   entrypoint.sh train  <config-name> [hydra overrides...]
#   entrypoint.sh rescore [blst-evaluate rescore arguments...]
#
# train: runs `blst-train <config> <overrides>`, then cloud/evidence.py uploads, create-only,
# the best checkpoint, the epoch curve, the optional validation export and evidence.json.
# rescore: runs `blst-evaluate rescore ...`, which uploads its own exports and manifest.
#
# Env for train (set by cloud/launch.py): BLST_RUN_LABEL, BLST_SOURCE_SHA, BLST_IMAGE_DIGEST,
# BLST_OUTPUT_ROOT (the output_root override), BLST_EVIDENCE_URI (gs://.../evidence.json),
# BLST_DATA_ROOT; optional BLST_EPOCH_METRICS_URI, BLST_VALIDATION_EXPORT_URI.
# The container holds no secret: the job's service account reads and writes the bucket.
set -euo pipefail

mode="${1:?usage: entrypoint.sh train <config> [overrides...] | rescore [args...]}"
shift

case "$mode" in
  rescore)
    exec blst-evaluate rescore "$@"
    ;;
  train)
    : "${BLST_RUN_LABEL:?}" "${BLST_SOURCE_SHA:?}" "${BLST_IMAGE_DIGEST:?}"
    : "${BLST_OUTPUT_ROOT:?}" "${BLST_EVIDENCE_URI:?}" "${BLST_DATA_ROOT:?}"
    mkdir -p "$BLST_OUTPUT_ROOT"
    result="$BLST_OUTPUT_ROOT/vertex-entrypoint.txt"
    rc=0
    set +e
    blst-train "$@" 2>&1 | tee "$result"
    rc=${PIPESTATUS[0]}
    set -e

    evidence=(python /app/cloud/evidence.py
      --run-root "$BLST_OUTPUT_ROOT" --evidence-uri "$BLST_EVIDENCE_URI"
      --run-label "$BLST_RUN_LABEL" --source-sha "$BLST_SOURCE_SHA"
      --image-digest "$BLST_IMAGE_DIGEST")
    [[ -n "${BLST_EPOCH_METRICS_URI:-}" ]] && evidence+=(--epoch-metrics-uri "$BLST_EPOCH_METRICS_URI")
    if [[ "$rc" -ne 0 ]]; then
      # A failed run keeps its epoch curve, if any; no evidence.json is written.
      if [[ -n "${BLST_EPOCH_METRICS_URI:-}" && -f "$BLST_OUTPUT_ROOT/epoch_metrics.json" ]]; then
        "${evidence[@]}" --epoch-metrics-only || echo "epoch curve upload failed; keeping rc=$rc"
      fi
      echo "blst-train failed (rc=$rc); no evidence uploaded"
      exit "$rc"
    fi

    shopt -s nullglob
    ckpts=("$BLST_OUTPUT_ROOT"/checkpoints/best-*.ckpt)
    shopt -u nullglob
    if [[ "${#ckpts[@]}" -ne 1 ]]; then
      echo "expected exactly one best checkpoint, found ${#ckpts[@]}" >&2
      exit 1
    fi
    evidence+=(--checkpoint-path "${ckpts[0]}" --checkpoint-uri "${BLST_EVIDENCE_URI%/*}/best.ckpt")
    [[ -n "${BLST_VALIDATION_EXPORT_URI:-}" ]] && evidence+=(--validation-export-uri "$BLST_VALIDATION_EXPORT_URI")
    "${evidence[@]}"
    ;;
  *)
    echo "unknown mode: $mode" >&2
    exit 2
    ;;
esac
