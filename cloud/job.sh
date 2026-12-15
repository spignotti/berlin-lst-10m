#!/usr/bin/env bash
# One Vertex AI job: inputs from the mounted bucket to the local disk, its blst commands one
# after the other, then every file they wrote back to the bucket.
# Usage: job.sh <bucket folder> <job> <command> [<command> ...]
#   bucket folder: /gcs/<bucket>/<prefix>, inputs in data/, outputs go to out/ (same layout)
#   job: the run or forest the job is named after
#   command: blst's arguments as one string, e.g. "stage train comparison-l1-fold0"; the
#   settings file is the one BLST_CONFIG names
set -euo pipefail

remote=$1 job=$2
shift 2
out=$remote/out
finished=$out/done/$job  # the list of the job's outputs

# The list is copied last, so its presence marks a finished job (also after a restart).
if [[ -f $finished ]]; then
  echo "job: $job is finished in the bucket, nothing to do"
  exit 0
fi

# A run on a GPU machine that sees no GPU would train on the CPU for hours: stop instead.
seen=$(python -c "import torch; print(torch.cuda.device_count())")
echo "job: $seen of ${BLST_GPUS:-0} GPUs visible"
if (( seen < ${BLST_GPUS:-0} )); then
  exit 1
fi

# Random window reads on compressed rasters through the mount would be slow: copy first.
export BLST_DATA=${TMPDIR:-/tmp}/blst-data
mkdir -p "$BLST_DATA"
cp -R "$remote/data/." "$BLST_DATA/"
echo "job: inputs copied, $(du -sh "$BLST_DATA" | cut -f1)"
# The data loader's worker processes hand batches over through /dev/shm.
echo "job: $(nproc) CPUs, /dev/shm $(df -h /dev/shm | awk 'NR == 2 {print $2}')"

stamp=$(mktemp)  # the outputs are the files written after it
for command in "$@"; do
  read -ra words <<< "$command"
  blst "${words[@]}"
done

# Only now, after every command succeeded, does anything go back to the bucket.
outputs=$(mktemp)
(cd "$BLST_DATA" && find . -type f -newer "$stamp" | sed 's|^\./||' | sort) > "$outputs"
if [[ ! -s $outputs ]]; then
  echo "job: $job wrote no file" >&2
  exit 1
fi
while read -r file; do
  mkdir -p "$out/$(dirname "$file")"
  cp "$BLST_DATA/$file" "$out/$file"
done < "$outputs"
mkdir -p "$out/done"
cp "$outputs" "$finished"
echo "job: $job, $(wc -l < "$outputs") files copied to $out"
