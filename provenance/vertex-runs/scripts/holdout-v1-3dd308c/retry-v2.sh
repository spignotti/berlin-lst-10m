#!/usr/bin/env bash
# Re-run the holdout batch for the runs still missing while Vertex has no T4 capacity.
# (v2: threshold 25, the prefix holds all 25 runs) Stops when all 25 runs succeeded, on any failure that is not a capacity stockout (code 14),
# after 40 attempts, or when the file STOP exists next to this script.
set -uo pipefail
D=~/vertex-runs/holdout-v1-3dd308c
cd ~/code/.worktrees/berlin-lst-downscaling-run-3dd308c || exit 1
source "$D/env.sh"
export V6M_TIMEOUT_SECONDS=10200 V6M_MAX_WAIT_SECONDS=1500 V6M_RESUBMIT_CANCELLED=1 V6M_RESUBMIT_FAILED=1
for attempt in $(seq 1 40); do
  [[ -e "$D/STOP" ]] && { echo "$(date '+%F %T') STOP file present"; exit 0; }
  rows=$(scripts/operators/with-gcp-operator.sh -- gcloud ai custom-jobs list --region=europe-west3 \
    --project=berlin-lst-training --filter='displayName~"v6sh-3dd308c"' \
    --format='value(displayName,state,error.code)' 2>/dev/null) || { echo "$(date '+%F %T') lookup failed"; sleep 600; continue; }
  ok=$(awk '$2=="JOB_STATE_SUCCEEDED"{print $1}' <<<"$rows" | sort -u | wc -l | tr -d ' ')
  bad=$(awk '$2=="JOB_STATE_FAILED" && $3!="14"' <<<"$rows")
  echo "$(date '+%F %T') attempt $attempt: $ok of 25 succeeded"
  [[ -n "$bad" ]] && { echo "non-capacity failure, stopping:"; echo "$bad"; exit 1; }
  (( ok >= 25 )) && { echo "all 25 succeeded"; exit 0; }
  scripts/runners/vertex/launch_v6_matrix.sh holdout --max-total-usd 16.25 >"$D/batch-retry-$attempt.log" 2>&1
  echo "$(date '+%F %T') batch exit $?: $(grep -E 'holdout batch:' "$D/batch-retry-$attempt.log" | tail -1 | cut -c40-260)"
  sleep 900
done
echo "gave up after 40 attempts"; exit 1
