#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the send-state vs recompute session (~20 min).
#   scripts/bench_pass.sh ["<bws>"]      link bandwidths for step 2, default "0 1000" (0 = unshaped); RTT 2 ms
# 1. local bench on both machines in parallel        -> results/bench_{a,b}.jsonl
# 2. measured hand-offs a -> b at each bandwidth     -> results/bench_link.jsonl (on a)
# 3. multi-stream ceiling, iperf3 8 streams a -> b   -> results/iperf_P8.json (on a)
# Then: scripts/aws.sh pull; add the files to analyze (--bench ... --iperf ...).
set -euo pipefail
BWS=${1:-"0 1000"} RTT=2
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
BENCH="~/.local/bin/uv run python -m kvnet.handoff_bench"

$A "cd kvnet && $BENCH --out results/bench_a.jsonl 2>&1 | grep --line-buffered '^n='" | sed 's/^/a: /' &
$BB "cd kvnet && $BENCH --out results/bench_b.jsonl 2>&1 | grep --line-buffered '^n='" | sed 's/^/b: /' &
wait

$BB "pkill -f '[h]andoff_bench'; cd kvnet && (setsid nohup $BENCH --role sink --bind 0.0.0.0 > results/bench_sink.log 2>&1 < /dev/null &) && sleep 30"
trap '$A kvnet/scripts/netem.sh off >/dev/null; $BB kvnet/scripts/netem.sh off >/dev/null; $BB "pkill -f [h]andoff_bench; true"' EXIT
for bw in $BWS; do
  $A "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  $BB "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  $A "cd kvnet && $BENCH --role source --host $B --bw_mbps $bw --rtt_ms $RTT --reps 3 --sizes 256 1024 4096 16384 --out results/bench_link.jsonl 2>&1 | grep --line-buffered '^n='"
done
$A "kvnet/scripts/netem.sh off" >/dev/null
$BB "kvnet/scripts/netem.sh off" >/dev/null

# unshaped NIC: how much more than one TCP stream gets (optional; skipped if iperf3 can't be installed)
$BB "command -v iperf3 >/dev/null || sudo timeout 120 apt-get install -y -qq iperf3 >/dev/null; (setsid nohup iperf3 -s -1 >/dev/null 2>&1 < /dev/null &); sleep 2" || true
$A "command -v iperf3 >/dev/null || sudo timeout 120 apt-get install -y -qq iperf3 >/dev/null; iperf3 -c $B -P 8 -t 10 -J > kvnet/results/iperf_P8.json && echo 'iperf3: done'" || echo "iperf3: skipped"
