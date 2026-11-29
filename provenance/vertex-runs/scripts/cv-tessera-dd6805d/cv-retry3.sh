#!/usr/bin/env bash
# (v3: timeout 10200 s and queue allowance 1500 s like the holdout loop; stop file STOP-V3) CV L1/L4 seed 0 x 5 folds (#553). Waits for the holdout loop retry-v2.sh to end, then retries
# capacity misses every 15 min. Stops when all 10 succeeded, on a non-capacity failure,
# after 40 attempts, or when the file STOP-V3 exists next to this script.
set -uo pipefail
D=~/vertex-runs/cv-tessera-dd6805d
while pgrep -f "retry-v2.s[h]" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') holdout loop ended: $(tail -1 ~/vertex-runs/holdout-v1-3dd308c/retry.log)"
grep -q "all 25 succeeded" ~/vertex-runs/holdout-v1-3dd308c/retry.log || { echo "holdout not complete, CV not started"; exit 1; }
cd ~/code/.worktrees/berlin-lst-downscaling-run-dd6805d || exit 1
source "$D/env.sh"
export V6M_TIMEOUT_SECONDS=10200 V6M_MAX_WAIT_SECONDS=1500 V6M_RESUBMIT_CANCELLED=1 V6M_RESUBMIT_FAILED=1
for attempt in $(seq 1 40); do
  [[ -e "$D/STOP-V3" ]] && { echo "$(date "+%F %T") STOP-V3 file present"; exit 0; }
  rows=$(scripts/operators/with-gcp-operator.sh -- gcloud ai custom-jobs list --region=europe-west3 \
    --project=berlin-lst-training --filter='displayName~"v6cv-dd6805d"' \
    --format='value(displayName,state,error.code)' 2>/dev/null) || { echo "$(date '+%F %T') lookup failed"; sleep 600; continue; }
  ok=$(awk '$2=="JOB_STATE_SUCCEEDED"{print $1}' <<<"$rows" | sort -u | wc -l | tr -d ' ')
  bad=$(awk '$2=="JOB_STATE_FAILED" && $3!="14"' <<<"$rows")
  echo "$(date '+%F %T') attempt $attempt: $ok of 10 succeeded"
  [[ -n "$bad" ]] && { echo "non-capacity failure, stopping:"; echo "$bad"; exit 1; }
  (( ok >= 10 )) && { echo "all 10 succeeded"; exit 0; }
  scripts/runners/vertex/launch_v6_matrix.sh holdout --arms L1,L4 --seeds 0 \
    --assignments cv5-fold0,cv5-fold1,cv5-fold2,cv5-fold3,cv5-fold4 --max-total-usd 32.50 >"$D/batch-cv-$attempt.log" 2>&1
  echo "$(date '+%F %T') batch exit $?: $(grep -E 'holdout batch:' "$D/batch-cv-$attempt.log" | tail -1 | cut -c40-260)"
  sleep 900
done
echo "gave up after 40 attempts"; exit 1
