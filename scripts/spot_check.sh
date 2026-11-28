#!/usr/bin/env bash
# Run from laptop after the compute pass: real a->b runs under netem, to validate e2e = compute + link.t(bytes).
#   scripts/spot_check.sh <n_items> "<bws>" "<fmts>"     e.g. scripts/spot_check.sh 10 "25 1000" "text kv_full kv_int8"
# A comma-joined group (chain_text,chain_kv) is one sender run: its formats share one generation.
# TRANSPORT=codec (default here, as in the midterm's spot check, which validated the codec path) or fast; STRIPES=1
# (TCP connections for fast; midterm_pass.sh STEPS=kvtext uses fast with 8, the final transport).
set -euo pipefail
N=${1:-10} BWS=${2:-"25 1000"} FMTS=${3:-"text kv_full kv_int8"} RTT=2
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
$BB 'pkill -f "[k]vnet.agent"; true'
$BB 'cd kvnet && (setsid nohup ~/.local/bin/uv run python -m kvnet.agent --role receiver --bind 0.0.0.0 --port 5555 > results/spot_receiver.log 2>&1 < /dev/null &) && sleep 25'
trap '$A kvnet/scripts/netem.sh off; $BB kvnet/scripts/netem.sh off' EXIT
for bw in $BWS; do
  $A "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  $BB "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  for f in $FMTS; do
    # item 0 is warmup in analysis; --out per bw keeps resume keyed on (fmt, item)
    $A "cd kvnet && ~/.local/bin/uv run python -m kvnet.agent --role sender --host $B --port 5555 --fmt ${f//,/ } --transport ${TRANSPORT:-codec} --stripes ${STRIPES:-1} --max_samples $((N + 1)) --bw_mbps $bw --rtt_ms $RTT --out results/spot_bw$bw.jsonl 2>&1 | grep '^item' | tail -n 1"
  done
done
