#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the cost controller live, per message, on held-out
# (odd) GSM8K items, real a -> b runs under netem. The sender estimates the link itself (--link online: probe at
# connect, then every transfer); --bw_mbps only labels the rows for analysis. Item 0 runs first as warmup.
#   scripts/controller_check.sh [n_odd_items] ["<bws>"]     default 10 "10 100 1000"   (~20 min for the defaults)
#   env: TAG=live  PROFILE=profiles/qwen3-1.7b_t4.json  ACC_TOL=0.2 (the replay figure's cost@0.2)
#        CHOICES="text kv_full ..." (formats it may pick; default every profiled one. The final session leaves out the
#        size-matched random drops, as the replay does: kvnet.analyze.gsm8k.choices)
#        TRANSPORT=fast STRIPES=1: fp16 KV over kvnet.fastkv on one stream, the robust per-flow result (codec: the agents'
#        original path); the receiver needs no flag, it reads both
# -> results/controller_${TAG}_bw<bw>.jsonl on a; then: scripts/aws.sh pull; analyze --live results/aws/a/controller_${TAG}_bw*.jsonl
set -euo pipefail
N=${1:-10} BWS=${2:-"10 100 1000"} RTT=2 TAG=${TAG:-live} FIRST=${FIRST:-0}  # FIRST: N odd items from there (item 0 warms up)
RANGE="--max_samples $((2 * N))"
if [[ $FIRST -gt 0 ]]; then RANGE="--first $FIRST --warmup --max_samples $((FIRST + 2 * N))"; fi
PROFILE=${PROFILE:-profiles/qwen3-1.7b_t4.json} ACC_TOL=${ACC_TOL:-0.2} CHOICES=${CHOICES:-} TRANSPORT=${TRANSPORT:-fast} STRIPES=${STRIPES:-1}
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
AGENT="~/.local/bin/uv run python -m kvnet.agent"

# pkill in its own command: the receiver command below contains "kvnet.agent", so one shell would match and kill itself
$BB "pkill -f '[k]vnet.agent'; true"
$BB "cd kvnet && (setsid nohup $AGENT --role receiver --bind 0.0.0.0 --port 5555 >> results/controller_${TAG}_receiver.log 2>&1 < /dev/null &) && sleep 25"
cleanup() {
  $A "kvnet/scripts/netem.sh off" >/dev/null
  $BB "kvnet/scripts/netem.sh off" >/dev/null
  $BB "pkill -f '[k]vnet.agent'; true"
}
trap cleanup EXIT
for bw in $BWS; do
  echo "bw=$bw Mbps ($(date +%H:%M:%S))"
  $A "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  $BB "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  # items [0, 2N): item 0 (warmup) + N odd items; resumable like every pass (finished items are skipped)
  $A "set -o pipefail; cd kvnet && $AGENT --role sender --host $B --port 5555 --policy cost --link online --transport $TRANSPORT --stripes $STRIPES --profile $PROFILE --acc_tol $ACC_TOL ${CHOICES:+--choices $CHOICES} --parity odd $RANGE --bw_mbps $bw --rtt_ms $RTT --out results/controller_${TAG}_bw$bw.jsonl 2>&1 | tee -a results/controller_${TAG}.log | grep --line-buffered -E '^(probe|item)'" \
    || { echo "controller run failed at bw=$bw; see kvnet/results/controller_${TAG}.log on a, controller_${TAG}_receiver.log on b"; exit 1; }
done
echo "done ($(date +%H:%M:%S))"
