#!/usr/bin/env bash
# Run from laptop: shape both hosts, probe transfer times a -> b, unshape. Appends to results/bw.jsonl (OUT) on host a.
#   scripts/bw_pass.sh "2 50" "10 25 50 100 250 500 1000 2500 0"     (rtts, bws; bw 0 = unshaped)
#   env: OUT=bw (results/${OUT}.jsonl and ${OUT}_pass.log; another session's pass: its own name)
set -euo pipefail
RTTS=${1:-"2 50"} BWS=${2:-"10 25 50 100 250 500 1000 2500 0"} OUT=${OUT:-bw}
source "$(dirname "$0")/lib.sh"  # B, $A / $BB, shape, unshape
$BB 'pkill -f "[k]vnet.bwpass"; true'
$BB 'cd kvnet && (setsid nohup ~/.local/bin/uv run python -m kvnet.bwpass sink --bind 0.0.0.0 >> results/bw_sink.log 2>&1 < /dev/null &) && sleep 5'
trap 'unshape; $BB "pkill -f \"[k]vnet.bwpass\"; true"' EXIT
for rtt in $RTTS; do
  for bw in $BWS; do
    shape $bw $rtt
    $A "set -o pipefail; cd kvnet && ~/.local/bin/uv run python -m kvnet.bwpass probe --host $B --bw_mbps $bw --rtt_ms $rtt --out results/$OUT.jsonl 2>&1 | tee -a results/${OUT}_pass.log" | tail -n 1
  done
done
