#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the cost controller live, per message, on held-out
# (odd) GSM8K items, real a -> b runs under netem. The sender estimates the link itself (--link online: probe at
# connect, then every transfer); --bw_mbps only labels the rows for analysis. Item 0 runs first as warmup.
#   scripts/controller_check.sh [n_odd_items] ["<bws>"]     default 10 "10 100 1000"   (~20 min for the defaults)
#   env: PROFILE (required: the GSM8K profile)  TAG=live  ACC_TOL=0.2 (the replay figure's cost@0.2)
#        CHOICES="text kv_full ..." (formats it may pick; default every profiled one. The final session leaves out the
#        size-matched random drops, as the replay does: kvnet.analyze.gsm8k.choices)
#        TRANSPORT=fast STRIPES=1: fp16 KV over kvnet.fastkv on one stream, the robust per-flow result (codec: the agents'
#        original path); the receiver needs no flag, it reads both
#        LOADS="none" (add prefill-loop: kvnet.gpu_load next to the receiver on b, as scripts/longqa_controller.sh; those
#        runs write controller_${TAG}_bw<bw>_<load>.jsonl) MODEL= (the agents' default, Qwen/Qwen3-1.7B)
#        FIXED="<fmts>" (not the controller: those formats on every item, the fixed baselines a loaded run needs: the
#        compute pass is unloaded) RECV_LOAD= (online: --recv_load online) ONLINE_SENDER=0 CALIBRATE=0 CALIB_OUT= (as
#        scripts/longqa_controller.sh; one CALIB_OUT for every run of a session calibrates once, at its first run)
# -> results/controller_${TAG}_bw<bw>.jsonl on a; then: scripts/aws.sh pull; analyze --live results/aws/a/controller_${TAG}_bw*.jsonl
set -euo pipefail
N=${1:-10} BWS=${2:-"10 100 1000"} RTT=2 TAG=${TAG:-live} FIRST=${FIRST:-0}  # FIRST: N odd items from there (item 0 warms up)
RANGE="--max_samples $((2 * N))"
if [[ $FIRST -gt 0 ]]; then RANGE="--first $FIRST --warmup --max_samples $((FIRST + 2 * N))"; fi
PROFILE=${PROFILE:?set PROFILE (kvnet.controller fit output; the final session: profiles/qwen3-1.7b_t4_final.json)} ACC_TOL=${ACC_TOL:-0.2} CHOICES=${CHOICES:-} TRANSPORT=${TRANSPORT:-fast} STRIPES=${STRIPES:-1}
LOADS=${LOADS:-none} FIXED=${FIXED:-} CALIBRATE=${CALIBRATE:-0} CALIB_OUT=${CALIB_OUT:-}
source "$(dirname "$0")/lib.sh"  # B, $A / $BB, shape, unshape
AGENT="~/.local/bin/uv run python -m kvnet.agent${MODEL:+ --model_name $MODEL}"
POLICY="--policy cost --link online --profile $PROFILE --acc_tol $ACC_TOL ${CHOICES:+--choices $CHOICES}"
if [[ -n ${RECV_LOAD:-} ]]; then POLICY="$POLICY --recv_load $RECV_LOAD"; fi
if [[ ${ONLINE_SENDER:-0} == 1 ]]; then POLICY="$POLICY --online_sender"; fi
if [[ $CALIBRATE != 0 ]]; then POLICY="$POLICY --calibrate $CALIBRATE${CALIB_OUT:+ --calib_out $CALIB_OUT}"; fi
if [[ -n $FIXED ]]; then POLICY="--fmt $FIXED"; fi

# pkill in its own command: the receiver command below contains "kvnet.agent", so one shell would match and kill itself
$BB "pkill -f '[k]vnet.agent'; true"
$BB "pkill -f '[k]vnet.gpu_load'; true"
$BB "cd kvnet && (setsid nohup $AGENT --role receiver --bind 0.0.0.0 --port 5555 >> results/controller_${TAG}_receiver.log 2>&1 < /dev/null &) && sleep 25"
cleanup() {
  unshape
  $BB "pkill -f '[k]vnet.gpu_load'; true"
  $BB "pkill -f '[k]vnet.agent'; true"
}
trap cleanup EXIT
for load in $LOADS; do
  if [[ $load != none ]]; then  # the stressor next to the receiver; wait (up to 5 min) for its first throughput report
    n0=$($BB "wc -l 2>/dev/null < kvnet/results/controller_${TAG}_stress.jsonl || echo 0")
    $BB "cd kvnet && (setsid nohup ~/.local/bin/uv run python -m kvnet.gpu_load${MODEL:+ --model_name $MODEL} --out results/controller_${TAG}_stress.jsonl >> results/controller_${TAG}_stress.log 2>&1 < /dev/null &)"
    for _ in $(seq 30); do
      n=$($BB "wc -l 2>/dev/null < kvnet/results/controller_${TAG}_stress.jsonl || echo 0")
      [[ ${n:-0} -gt ${n0:-0} ]] && break
      sleep 10
    done
    [[ ${n:-0} -gt ${n0:-0} ]] || { echo "stressor never reported; see kvnet/results/controller_${TAG}_stress.log on b"; exit 1; }
  fi
  for bw in $BWS; do
    echo "load=$load bw=$bw Mbps ($(date +%H:%M:%S))"
    shape $bw $RTT
    out=controller_${TAG}_bw$bw.jsonl LABEL=""
    if [[ $load != none ]]; then out=controller_${TAG}_bw${bw}_$load.jsonl LABEL="--load_label $load"; fi
    # items [0, 2N): item 0 (warmup) + N odd items; resumable like every pass (finished items are skipped)
    rc=0
    $A "set -o pipefail; cd kvnet && $AGENT --role sender --host $B --port 5555 $POLICY --transport $TRANSPORT --stripes $STRIPES --parity odd $RANGE --bw_mbps $bw --rtt_ms $RTT $LABEL --out results/$out 2>&1 | tee -a results/controller_${TAG}.log | { grep --line-buffered -E '^(probe|calibrated|item)' || true; }" \
      || rc=$?
    gone=0  # the stressor checked first, a failed run included: its rows must not claim a load they ran without
    if [[ $load != none ]]; then $BB "pgrep -f '[k]vnet.gpu_load' >/dev/null" || gone=$?; fi  # 1: no stressor (255: ssh)
    if [[ $gone == 1 ]]; then  # rows that claim a load they ran without
      stamp=$(date -u +%Y%m%dT%H%M%SZ)
      $A "if [ -e kvnet/results/$out ]; then mv kvnet/results/$out kvnet/results/$out.partial-$stamp; fi"
      echo "the stressor died during load=$load bw=$bw (see kvnet/results/controller_${TAG}_stress.log on b): results/$out"
      echo "moved aside to $out.partial-$stamp; rerun to measure it again"
      exit 1
    fi
    if [[ $rc != 0 ]]; then
      echo "controller run failed at load=$load bw=$bw; see kvnet/results/controller_${TAG}.log on a, controller_${TAG}_receiver.log on b"
      exit 1
    fi
  done
  if [[ $load != none ]]; then
    $BB "pkill -f '[k]vnet.gpu_load'; true" >/dev/null
    sleep 5
  fi
done
echo "done ($(date +%H:%M:%S))"
