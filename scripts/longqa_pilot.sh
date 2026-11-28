#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: pilot of the long-document QA workload (kvnet.longqa:
# LongBench-E multifieldqa_en, 1k-16k-token documents interleaved across length buckets), a -> b on one host pair, per
# bandwidth under netem, formats doc_text, doc_kv, doc_kv_noinstr (one sender read) and notes, KV over --transport fast.
# Resumable (finished items are skipped); the estimate is printed at start (~21 min for the defaults).
#   scripts/longqa_pilot.sh [n_items] ["<bws>"]       default 20 "0 1000"   (bw 0 = unshaped, netem delay only)
#   env: TAG=longqa  STRIPES=1
# -> results/${TAG}_bw<bw>.jsonl on a; then: scripts/aws.sh pull; analyze --longqa results/aws/a/${TAG}_bw*.jsonl
set -euo pipefail
N=${1:-20} BWS=${2:-"0 1000"} RTT=2 TAG=${TAG:-longqa} STRIPES=${STRIPES:-1}
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
AGENT="~/.local/bin/uv run python -m kvnet.agent"
NBW=$(echo $BWS | wc -w | tr -d ' ')
# ~27 s per item per link on a T4: sender prefill ~1.5 s at the ~6k-token mean, notes ~8 s, each answer ~2 s, doc_kv
# transfers 0.3-15 s by length and link; plus ~3 min for model loads and the one-time LongBench download (114 MB)
echo "plan: $N items x $NBW links, ~$((N * 27 * NBW / 60 + 3)) min ($(date +%H:%M:%S))"

# pkill in its own command: the receiver command below contains "kvnet.agent", so one shell would match and kill itself
$BB "pkill -f '[k]vnet.agent'; true"
$BB "cd kvnet && (setsid nohup $AGENT --role receiver --bind 0.0.0.0 --port 5556 >> results/${TAG}_receiver.log 2>&1 < /dev/null &) && sleep 25"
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
  # grep may find nothing on a resumed, finished link: the agent's own exit status decides failure (pipefail)
  $A "set -o pipefail; cd kvnet && $AGENT --role sender --host $B --port 5556 --task longqa --fmt doc_text doc_kv doc_kv_noinstr notes --transport fast --stripes $STRIPES --max_samples $N --bw_mbps $bw --rtt_ms $RTT --out results/${TAG}_bw$bw.jsonl 2>&1 | tee -a results/${TAG}.log | { grep --line-buffered '^item' || true; }" \
    || { echo "longqa pilot failed at bw=$bw; see kvnet/results/${TAG}.log on a, ${TAG}_receiver.log on b"; exit 1; }
done
echo "done ($(date +%H:%M:%S))"
