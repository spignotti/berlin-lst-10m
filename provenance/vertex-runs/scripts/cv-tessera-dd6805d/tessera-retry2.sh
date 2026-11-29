#!/usr/bin/env bash
# (v2: ignores job 7238550963701678080, holdout seed 1 failed on worker disk after a container restart; stop file STOP-TESSERA) TESSERA (#524): 3 seeds temporal + 3 seeds spatial holdout, image dd6805d. Retries capacity misses
# every 15 min. Stops when all 6 succeeded, on a non-capacity failure, after 40 attempts,
# or when the file STOP-TESSERA exists next to this script.
set -uo pipefail
D=~/vertex-runs/cv-tessera-dd6805d
cd ~/code/.worktrees/berlin-lst-downscaling-run-dd6805d || exit 1
source "$D/env.sh"
export V6M_TIMEOUT_SECONDS=10200 V6M_MAX_WAIT_SECONDS=1500 V6M_RESUBMIT_CANCELLED=1 V6M_RESUBMIT_FAILED=1
for attempt in $(seq 1 40); do
  [[ -e "$D/STOP-TESSERA" ]] && { echo "$(date '+%F %T') STOP-TESSERA file present"; exit 0; }
  rows=$(scripts/operators/with-gcp-operator.sh -- gcloud ai custom-jobs list --region=europe-west3 \
    --project=berlin-lst-training --filter='displayName~"v6cv-dd6805d-tessera"' \
    --format='value(displayName,state,error.code,name.basename())' 2>/dev/null) || { echo "$(date '+%F %T') lookup failed"; sleep 600; continue; }
  ok=$(awk '$2=="JOB_STATE_SUCCEEDED"{print $1}' <<<"$rows" | sort -u | wc -l | tr -d ' ')
  bad=$(awk '$2=="JOB_STATE_FAILED" && $3!="14" && $4!="7238550963701678080"' <<<"$rows")
  echo "$(date '+%F %T') attempt $attempt: $ok of 6 succeeded"
  [[ -n "$bad" ]] && { echo "non-capacity failure, stopping:"; echo "$bad"; exit 1; }
  (( ok >= 6 )) && { echo "all 6 succeeded"; exit 0; }
  scripts/runners/vertex/launch_v6_matrix.sh holdout --arms TESSERA,TESSERA-TEMPORAL --seeds 0,1,2 \
    --max-total-usd 37.50 >"$D/batch-tessera2-$attempt.log" 2>&1
  echo "$(date '+%F %T') batch exit $?: $(grep -E "holdout batch:" "$D/batch-tessera2-$attempt.log" | tail -1 | cut -c40-260)"
  sleep 900
done
echo "gave up after 40 attempts"; exit 1
