#!/usr/bin/env bash
# Side loop: TESSERA spatial holdout seeds 0-2 only, while the main loop waits on TESSERA-TEMPORAL seed 1.
# At most 3 jobs (+1 of the main loop = 4). Stops when the 3 succeeded, on a non-capacity failure,
# after 30 attempts, or when STOP-SIDE exists in this folder.
set -uo pipefail
D=~/vertex-runs/cv-tessera-dd6805d; P=$D/tessera-side
cd ~/code/.worktrees/berlin-lst-downscaling-run-dd6805d || exit 1
source "$D/env.sh"
export V6M_RUN_DIR=$P V6M_TIMEOUT_SECONDS=10200 V6M_MAX_WAIT_SECONDS=1500 V6M_RESUBMIT_CANCELLED=1 V6M_RESUBMIT_FAILED=1
for attempt in $(seq 2 30); do
  [[ -e "$P/STOP-SIDE" ]] && { echo "$(date '+%F %T') STOP-SIDE present"; exit 0; }
  rows=$(scripts/operators/with-gcp-operator.sh -- gcloud ai custom-jobs list --region=europe-west3 \
    --project=berlin-lst-training --filter='displayName~"tessera-spatial-holdout-v6cv-dd6805d"' \
    --format='value(displayName,state,error.code)' 2>/dev/null) || { sleep 600; continue; }
  ok=$(awk '$2=="JOB_STATE_SUCCEEDED"{print $1}' <<<"$rows" | sort -u | wc -l | tr -d ' ')
  bad=$(awk '$2=="JOB_STATE_FAILED" && $3!="14"' <<<"$rows")
  echo "$(date '+%F %T') side attempt $attempt: $ok of 3 succeeded"
  [[ -n "$bad" ]] && { echo "non-capacity failure, stopping:"; echo "$bad"; exit 1; }
  (( ok >= 3 )) && { echo "all 3 succeeded"; exit 0; }
  scripts/runners/vertex/launch_v6_matrix.sh holdout --arms TESSERA --seeds 0,1,2 --max-total-usd 18.75 >"$P/batch-side-$attempt.log" 2>&1
  echo "$(date '+%F %T') batch exit $?: $(grep -E 'holdout batch:' "$P/batch-side-$attempt.log" | tail -1 | cut -c40-220)"
  sleep 900
done
echo "gave up"; exit 1
