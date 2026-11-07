#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the send-state vs recompute session (~20 min).
#   scripts/bench_pass.sh ["<bws>"]      link bandwidths for step 2, default "0 1000" (0 = unshaped); RTT 2 ms
#   LOCAL=0 scripts/bench_pass.sh        steps 2-3 only
# 1. local bench on both machines in parallel        -> results/bench_{a,b}.jsonl
# 2. measured hand-offs a -> b at each bandwidth     -> results/bench_link.jsonl (on a)
# 3. multi-stream ceiling, iperf3 8 streams a -> b   -> results/iperf_P8.json (on a)
# Then: scripts/aws.sh pull; add the files to analyze (--bench ... --iperf ...).
set -euo pipefail
BWS=${1:-"0 1000"} RTT=2
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
BENCH="~/.local/bin/uv run python -m kvnet.handoff_bench"
# full output goes to results/*.log on each host (tracebacks included); the terminal shows only progress lines
APT="sudo env DEBIAN_FRONTEND=noninteractive timeout 120 apt-get install -y -qq iperf3 >/dev/null < /dev/null"

if [[ ${LOCAL:-1} != 0 ]]; then  # LOCAL=0 skips step 1 (e.g. rerunning steps 2-3 after a failure)
  $A "set -o pipefail; cd kvnet && $BENCH --out results/bench_a.jsonl 2>&1 | tee results/bench_a.log | grep --line-buffered '^n='" | sed 's/^/a: /' & PA=$!
  $BB "set -o pipefail; cd kvnet && $BENCH --out results/bench_b.jsonl 2>&1 | tee results/bench_b.log | grep --line-buffered '^n='" | sed 's/^/b: /' & PB=$!
  fail=0
  wait $PA || { echo "a: local bench failed; see kvnet/results/bench_a.log on a"; fail=1; }
  wait $PB || { echo "b: local bench failed; see kvnet/results/bench_b.log on b"; fail=1; }
  [[ $fail == 0 ]] || exit 1
fi

# pkill in its own command: the sink command below contains "handoff_bench", so one shell would match and kill itself
$BB "pkill -f '[h]andoff_bench'; true"
$BB "cd kvnet && (setsid nohup $BENCH --role sink --bind 0.0.0.0 > results/bench_sink.log 2>&1 < /dev/null &) && sleep 30"
trap '$A kvnet/scripts/netem.sh off >/dev/null; $BB kvnet/scripts/netem.sh off >/dev/null; $BB "pkill -f [h]andoff_bench; true"' EXIT
for bw in $BWS; do
  $A "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  $BB "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  $A "set -o pipefail; cd kvnet && $BENCH --role source --host $B --bw_mbps $bw --rtt_ms $RTT --reps 3 --sizes 256 1024 4096 16384 --out results/bench_link.jsonl 2>&1 | tee -a results/bench_link.log | grep --line-buffered '^n='" \
    || { echo "link bench failed at bw=$bw; see kvnet/results/bench_link.log on a, bench_sink.log on b"; exit 1; }
done
$A "kvnet/scripts/netem.sh off" >/dev/null
$BB "kvnet/scripts/netem.sh off" >/dev/null

# unshaped NIC: how much more than one TCP stream gets (optional; skipped if iperf3 can't be installed)
# noninteractive: the iperf3 package asks whether to start a daemon, which would wait on stdin until the timeout
$BB "command -v iperf3 >/dev/null || $APT; (setsid nohup iperf3 -s -1 >/dev/null 2>&1 < /dev/null &); sleep 2" || true
$A "command -v iperf3 >/dev/null || $APT; iperf3 -c $B -P 8 -t 10 -J > kvnet/results/iperf_P8.json && echo 'iperf3: done'" || echo "iperf3: skipped"
