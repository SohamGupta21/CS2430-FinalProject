#!/usr/bin/env bash
# Compute pass on one host: local receiver + sender over loopback, one format after another.
#   scripts/compute_pass.sh <out.jsonl> <n_items> fmt [fmt ...]
# Resumable: rerun the same command after a crash.
set -euo pipefail
OUT=$1 N=$2; shift 2
UV=~/.local/bin/uv
cd ~/kvnet && mkdir -p results
$UV run python -m kvnet.agent --role receiver --port 5600 > results/compute_receiver.log 2>&1 &
trap 'kill $!' EXIT
for f in "$@"; do
  $UV run python -m kvnet.agent --role sender --port 5600 --fmt "$f" --max_samples "$N" --out "$OUT" 2>&1 | grep --line-buffered "^item"
done
