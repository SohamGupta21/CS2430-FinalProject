#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the send-state vs recompute session (~30-45 min).
#   scripts/bench_pass.sh ["<bws>"]      link bandwidths for step 2, default "0 1000" (0 = unshaped); RTT 2 ms
#   LOCAL=0 APPEND=1 scripts/bench_pass.sh   step 2 only (e.g. after a failure, adding to the same TAG)
#   RTT=50 LOCAL=0 TAG=final scripts/bench_pass.sh "0"   the hand-offs on a 50 ms link (~20 min): their files get
#                                        _rtt50 (bench_link_${TAG}_rtt50.jsonl, iperf_${TAG}_bw0_rtt50_P*.json), so they
#                                        sit next to the 2 ms run's under the same TAG; analyze groups rows by link
#   env defaults: TAG=run2  RTT=2  MODELS="Qwen/Qwen3-1.7B Qwen/Qwen3-4B"  STRIPES=8
#   handoff_bench appends, so files this run would write that already exist on a host stop the run (they would mix
#   sessions, and `aws.sh pull` would then overwrite the committed copies): use a new TAG, or APPEND=1 on purpose
# 0. both hosts: wait for boot-time apt runs (they hold the dpkg lock and use the CPUs), install iperf3, then check
#    the GPU still answers (an nvidia driver upgrade breaks CUDA until reboot) and log its PCIe link
# 1. local bench on both machines in parallel, once per model      -> results/bench_${TAG}_{a,b}.jsonl
# 2. per bandwidth, on the same netem setting: iperf3 a -> b with 1 and $STRIPES streams
#    -> results/iperf_${TAG}_bw${bw}[_rtt$RTT]_P{1,$STRIPES}.json, then measured hand-offs a -> b: text, the agents' KV codec,
#    low-copy KV on one stream and over $STRIPES connections, then pipelined over $STRIPES (copies overlapping the
#    wire on both GPUs; analyze's "Pipelined hand-off" section)  -> results/bench_link_${TAG}[_rtt$RTT].jsonl (on a)
#    ("unshaped" = netem delay only, as in bw_pass.sh; its one netem queue is part of the link being measured)
# Then: scripts/aws.sh pull; add the files to analyze (--bench ... --iperf <the bw0 files>).
set -euo pipefail
BWS=${1:-"0 1000"} RTT=${RTT:-2} TAG=${TAG:-run2} STRIPES=${STRIPES:-8}
SUF=""  # every midterm run was at 2 ms and kept these names; other RTTs say theirs
if [[ $RTT != 2 ]]; then SUF=_rtt$RTT; fi
LINK_OUT=bench_link_${TAG}${SUF}.jsonl
MODELS=${MODELS:-"Qwen/Qwen3-1.7B Qwen/Qwen3-4B"}
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
BENCH="~/.local/bin/uv run python -m kvnet.handoff_bench"
# full output goes to results/*.log on each host (tracebacks included); the terminal shows only progress lines

if [[ ${APPEND:-0} != 1 ]]; then  # only the files this run writes: LOCAL=0 with a new RTT may share a TAG
  for h in a b; do
    want="kvnet/results/$LINK_OUT"
    if [[ ${LOCAL:-1} != 0 ]]; then want="$want kvnet/results/bench_${TAG}_$h.jsonl"; fi
    if scripts/aws.sh ssh $h "ls $want 2>/dev/null | grep -q ."; then
      echo "$h already has some of $want: use a new TAG (e.g. TAG=final), or APPEND=1 to add to them"
      exit 1
    fi
  done
fi

echo "step 0: waiting for boot-time apt on both hosts ($(date +%H:%M:%S))"
$A "kvnet/scripts/wait_apt.sh" | sed 's/^/a: /' &
$BB "kvnet/scripts/wait_apt.sh" | sed 's/^/b: /' &
wait
GPUQ="nvidia-smi --query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv,noheader"  # current idles low
for h in a b; do
  scripts/aws.sh ssh $h "$GPUQ" | sed "s/^/$h: GPU, driver, PCIe gen (current, max), width (current, max): /" \
    || { echo "$h: nvidia-smi failed (a driver upgrade needs a reboot: scripts/aws.sh stop && scripts/aws.sh up)"; exit 1; }
done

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
$BB "pkill -f '[h]andoff_bench'; pkill -x iperf3; true"
$BB "cd kvnet && (setsid nohup $BENCH --role sink --bind 0.0.0.0 >> results/bench_sink_${TAG}.log 2>&1 < /dev/null &) && sleep 30"
IPERF=0
if $A "command -v iperf3 >/dev/null" && $BB "command -v iperf3 >/dev/null"; then
  $BB "(setsid nohup iperf3 -s >/dev/null 2>&1 < /dev/null &); sleep 2" && IPERF=1
else
  echo "iperf3: not installed on both hosts; link ceilings skipped"
fi
cleanup() {
  $A "kvnet/scripts/netem.sh off" >/dev/null
  $BB "kvnet/scripts/netem.sh off" >/dev/null
  $BB "pkill -f '[h]andoff_bench'; pkill -x iperf3; true"
}
trap cleanup EXIT
for bw in $BWS; do
  $A "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  $BB "kvnet/scripts/netem.sh $bw $RTT" >/dev/null
  if [[ $IPERF == 1 ]]; then  # the ceiling on this exact link; -J goes to a temp file, so a failure leaves no empty JSON
    for p in 1 $STRIPES; do
      f=iperf_${TAG}_bw${bw}${SUF}_P$p
      $A "cd kvnet/results && iperf3 -c $B -P $p -t 5 -J > $f.tmp && mv $f.tmp $f.json && echo 'iperf3 bw=$bw -P $p: done'" || echo "iperf3 bw=$bw -P $p: failed"
    done
  fi
  $A "set -o pipefail; cd kvnet && $BENCH --role source --host $B --bw_mbps $bw --rtt_ms $RTT --reps 3 --stripes $STRIPES --sizes 256 1024 4096 16384 --out results/$LINK_OUT 2>&1 | tee -a results/${LINK_OUT%.jsonl}.log | grep --line-buffered '^n='" \
    || { echo "link bench failed at bw=$bw; see kvnet/results/${LINK_OUT%.jsonl}.log on a, bench_sink_${TAG}.log on b"; exit 1; }
done
echo "done ($(date +%H:%M:%S))"
