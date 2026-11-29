#!/usr/bin/env bash
# Run from laptop: shape both hosts, probe transfer times a -> b, unshape. Appends to results/bw.jsonl on host a.
#   scripts/bw_pass.sh "2 50" "10 25 50 100 250 500 1000 2500 0"     (rtts, bws; bw 0 = unshaped)
set -euo pipefail
RTTS=${1:-"2 50"} BWS=${2:-"10 25 50 100 250 500 1000 2500 0"}
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
$BB 'pkill -f "[k]vnet.bwpass"; true'
$BB 'cd kvnet && (setsid nohup ~/.local/bin/uv run python -m kvnet.bwpass sink --bind 0.0.0.0 >> results/bw_sink.log 2>&1 < /dev/null &) && sleep 5'
trap '$A kvnet/scripts/netem.sh off; $BB kvnet/scripts/netem.sh off; $BB "pkill -f \"[k]vnet.bwpass\"; true"' EXIT
for rtt in $RTTS; do
  for bw in $BWS; do
    $A "kvnet/scripts/netem.sh $bw $rtt" >/dev/null
    $BB "kvnet/scripts/netem.sh $bw $rtt" >/dev/null
    $A "set -o pipefail; cd kvnet && ~/.local/bin/uv run python -m kvnet.bwpass probe --host $B --bw_mbps $bw --rtt_ms $rtt --out results/bw.jsonl 2>&1 | tee -a results/bw_pass.log" | tail -n 1
  done
done
