#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the send-state vs recompute session (~30-45 min).
#   scripts/bench_pass.sh ["<bws>"]      link bandwidths for step 2, default "0 1000" (0 = unshaped); RTT 2 ms
#   LOCAL=0 scripts/bench_pass.sh        steps 2-3 only
#   env defaults: TAG=run2  MODELS="Qwen/Qwen3-1.7B Qwen/Qwen3-4B"  STRIPES=8
# 0. both hosts: wait for boot-time apt runs (they hold the dpkg lock and use the CPUs), install iperf3
# 1. local bench on both machines in parallel, once per model      -> results/bench_${TAG}_{a,b}.jsonl
# 2. measured hand-offs a -> b at each bandwidth: text, the agents' KV codec, low-copy KV (one stream),
#    low-copy KV over $STRIPES connections                          -> results/bench_link_${TAG}.jsonl (on a)
# 3. NIC ceiling, iperf3 with 1 and 8 streams a -> b               -> results/iperf_${TAG}_P{1,8}.json (on a)
# Then: scripts/aws.sh pull; add the files to analyze (--bench ... --iperf ...).
set -euo pipefail
BWS=${1:-"0 1000"} RTT=2 TAG=${TAG:-run2} STRIPES=${STRIPES:-8}
MODELS=${MODELS:-"Qwen/Qwen3-1.7B Qwen/Qwen3-4B"}
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
BENCH="~/.local/bin/uv run python -m kvnet.handoff_bench"
# full output goes to results/*.log on each host (tracebacks included); the terminal shows only progress lines

echo "step 0: waiting for boot-time apt on both hosts ($(date +%H:%M:%S))"
$A "kvnet/scripts/wait_apt.sh" | sed 's/^/a: /' &
$BB "kvnet/scripts/wait_apt.sh" | sed 's/^/b: /' &
wait

if [[ ${LOCAL:-1} != 0 ]]; then  # LOCAL=0 skips step 1 (e.g. rerunning steps 2-3 after a failure)
  for m in $MODELS; do
    echo "step 1: local bench, $m ($(date +%H:%M:%S))"
    $A "set -o pipefail; cd kvnet && $BENCH --model_name $m --out results/bench_${TAG}_a.jsonl 2>&1 | tee -a results/bench_${TAG}_a.log | grep --line-buffered '^n='" | sed 's/^/a: /' & PA=$!
    $BB "set -o pipefail; cd kvnet && $BENCH --model_name $m --out results/bench_${TAG}_b.jsonl 2>&1 | tee -a results/bench_${TAG}_b.log | grep --line-buffered '^n='" | sed 's/^/b: /' & PB=$!
    fail=0
    wait $PA || { echo "a: local bench failed ($m); see kvnet/results/bench_${TAG}_a.log on a"; fail=1; }
    wait $PB || { echo "b: local bench failed ($m); see kvnet/results/bench_${TAG}_b.log on b"; fail=1; }
    [[ $fail == 0 ]] || exit 1
  done
fi

echo "step 2: hand-offs a -> b ($(date +%H:%M:%S))"
# pkill in its own command: the sink command below contains "handoff_bench", so one shell would match and kill itself
$BB "pkill -f '[h]andoff_bench'; true"
$BB "cd kvnet && (setsid nohup $BENCH --role sink --bind 0.0.0.0 > results/bench_sink_${TAG}.log 2>&1 < /dev/null &) && sleep 30"
trap '$A kvnet/scripts/netem.sh off >/dev/null; $BB kvnet/scripts/netem.sh off >/dev/null; $BB "pkill -f [h]andoff_bench; pkill -x iperf3; true"' EXIT
for bw in $BWS; do
  $A "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  $BB "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  $A "set -o pipefail; cd kvnet && $BENCH --role source --host $B --bw_mbps $bw --rtt_ms $RTT --reps 3 --stripes $STRIPES --sizes 256 1024 4096 16384 --out results/bench_link_${TAG}.jsonl 2>&1 | tee -a results/bench_link_${TAG}.log | grep --line-buffered '^n='" \
    || { echo "link bench failed at bw=$bw; see kvnet/results/bench_link_${TAG}.log on a, bench_sink_${TAG}.log on b"; exit 1; }
done
$A "kvnet/scripts/netem.sh off" >/dev/null
$BB "kvnet/scripts/netem.sh off" >/dev/null

echo "step 3: iperf3 ($(date +%H:%M:%S))"
# unshaped NIC: what 1 and 8 TCP streams get; -J output goes to a temp file, so a failed run leaves no empty JSON
if $A "command -v iperf3 >/dev/null" && $BB "command -v iperf3 >/dev/null"; then
  $BB "pkill -x iperf3; (setsid nohup iperf3 -s >/dev/null 2>&1 < /dev/null &); sleep 2"
  for p in 1 8; do
    $A "cd kvnet/results && iperf3 -c $B -P $p -t 10 -J > iperf_${TAG}_P$p.tmp && mv iperf_${TAG}_P$p.tmp iperf_${TAG}_P$p.json && echo 'iperf3 -P $p: done'" || echo "iperf3 -P $p: failed"
  done
else
  echo "iperf3: not installed on both hosts; skipped"
fi
