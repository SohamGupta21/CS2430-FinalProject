#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the cost controller live on held-out long documents
# (kvnet.longqa; --parity odd = fold 1 of kvnet.controller.folds, half of each length bucket), a -> b under netem, per
# bandwidth, with the receiver alone and then next to kvnet.gpu_load (another Judger request in a loop on b's GPU).
# The sender is told each document's length; it estimates the link (probe at connect, then every transfer, a re-probe
# when no transfer has measured it for REPROBE_S) and the receiver's load (from its replies) itself. --bw_mbps and
# --load_label only label the rows. Resumable (finished items are skipped); prints its plan first.
#   scripts/longqa_controller.sh [n_items] ["<bws>"] ["<loads>"]     default 40 "0 1000" "none prefill-loop"
#   env: MODEL=Qwen/Qwen3-1.7B (a profile must be fit on the same model)  TAG=lqctl  PROFILE (required: kvnet.controller fit on fold 0 of a --task longqa run)
#        CHOICES="doc_text doc_kv" (the same state two ways: same answers, so ACC_TOL=1 admits both)
#        TRANSPORT=fast STRIPES=8 PIPELINE= (as scripts/longqa_full.sh)  REPROBE_S=30  LINK_JUMP=2  RECV_LOAD=online (or a fixed
#        factor, or none)
#        CALIBRATE=0 (k: --calibrate k, the profile's times rescaled to k fit-half documents at connect, another GPU's
#          profile; kvnet.agent) CALIB_OUT (their rows; default per run: <out>.calib.jsonl. One file for every run of a
#          session calibrates once, at its first run, and the later runs reuse those rows: put an unshaped, idle run first)
#        ONLINE_SENDER=0 (1: --online_sender, each format's sender parts corrected from its own messages)
#        DOC_MAX=16000 (keep it as the fixed runs' longqa_full.sh used: item ids index the documents in that range, and
#        a resume refuses an --out whose ids now name other documents; a document the loaded receiver cannot fit is
#        recorded as oom and listed by the analysis)
# A stressor that died during a loaded setting fails the run, and that setting's file is moved aside (rows partly
# unloaded) so the rerun measures it again.
# -> results/${TAG}_bw<bw>_<load>.jsonl on a, ${TAG}_stress.jsonl on b
#    then: scripts/aws.sh pull; analyze --longqa <fixed-format runs> --longqa_live results/aws/a/${TAG}_*.jsonl
set -euo pipefail
N=${1:-40} BWS=${2:-"0 1000"} LOADS=${3:-"none prefill-loop"} RTT=2 TAG=${TAG:-lqctl}
PROFILE=${PROFILE:?set PROFILE (kvnet.controller fit output; the final session: profiles/qwen3-1.7b_t4_longqa_final.json)} CHOICES=${CHOICES:-"doc_text doc_kv"} ACC_TOL=${ACC_TOL:-1}
TRANSPORT=${TRANSPORT:-fast} STRIPES=${STRIPES:-8} REPROBE_S=${REPROBE_S:-30} LINK_JUMP=${LINK_JUMP:-2}
RECV_LOAD=${RECV_LOAD:-online} DOC_MAX=${DOC_MAX:-16000} CALIBRATE=${CALIBRATE:-0} CALIB_OUT=${CALIB_OUT:-}
EXTRA=""  # the opt-in controller pieces (kvnet.agent --calibrate, --online_sender)
if [[ $CALIBRATE != 0 ]]; then EXTRA="--calibrate $CALIBRATE${CALIB_OUT:+ --calib_out $CALIB_OUT}"; fi
if [[ ${ONLINE_SENDER:-0} == 1 ]]; then EXTRA="$EXTRA --online_sender"; fi
source "$(dirname "$0")/lib.sh"  # B, $A / $BB, shape, unshape
MODEL=${MODEL:-Qwen/Qwen3-1.7B}  # sender, receiver and stressor alike
# shellcheck disable=SC2088  # ~ expands on the hosts, where these commands run
AGENT="~/.local/bin/uv run python -m kvnet.agent --model_name $MODEL${PIPELINE:+ --pipeline $PIPELINE}"
NBW=$(echo $BWS | wc -w | tr -d ' ') NLOAD=$(echo $LOADS | wc -w | tr -d ' ')
# ~N/2 held-out documents per setting, ~5 s each on a T4 (sender read ~1.5 s at the ~6k-token mean, one hand-off, a
# ~1 s answer; slower under load), plus ~2 min per stressor start and ~3 min for model loads
echo "plan: ~$((N / 2)) documents x $NBW links x $NLOAD receiver loads, ~$((N / 2 * 5 * NBW * NLOAD / 60 + 2 * NLOAD + 3)) min ($(date +%H:%M:%S))"

# pkill in its own command: the receiver command below contains "kvnet.agent", so one shell would match and kill itself
$BB "pkill -f '[k]vnet.agent'; true"
$BB "pkill -f '[k]vnet.gpu_load'; true"
$BB "cd kvnet && (setsid nohup $AGENT --role receiver --bind 0.0.0.0 --port 5557 >> results/${TAG}_receiver.log 2>&1 < /dev/null &) && sleep 25"
cleanup() {
  unshape
  $BB "pkill -f '[k]vnet.gpu_load'; true"
  $BB "pkill -f '[k]vnet.agent'; true"
}
trap cleanup EXIT
for load in $LOADS; do
  if [[ $load != none ]]; then  # the stressor next to the receiver; wait (up to 5 min) for its first throughput report
    n0=$($BB "wc -l 2>/dev/null < kvnet/results/${TAG}_stress.jsonl || echo 0")
    $BB "cd kvnet && (setsid nohup ~/.local/bin/uv run python -m kvnet.gpu_load --model_name $MODEL --out results/${TAG}_stress.jsonl >> results/${TAG}_stress.log 2>&1 < /dev/null &)"
    for _ in $(seq 30); do
      n=$($BB "wc -l 2>/dev/null < kvnet/results/${TAG}_stress.jsonl || echo 0")
      [[ ${n:-0} -gt ${n0:-0} ]] && break
      sleep 10
    done
    [[ ${n:-0} -gt ${n0:-0} ]] || { echo "stressor never reported; see kvnet/results/${TAG}_stress.log on b"; exit 1; }
  fi
  for bw in $BWS; do
    echo "load=$load bw=$bw Mbps ($(date +%H:%M:%S))"
    shape $bw $RTT
    LABEL=""
    if [[ $load != none ]]; then LABEL="--load_label $load"; fi
    # grep may find nothing on a resumed, finished setting: the agent's own exit status decides failure (pipefail)
    $A "set -o pipefail; cd kvnet && $AGENT --role sender --host $B --port 5557 --task longqa --doc_tokens 1000 $DOC_MAX --policy cost --profile $PROFILE --choices $CHOICES --acc_tol $ACC_TOL --link online --reprobe_s $REPROBE_S --link_jump $LINK_JUMP --recv_load $RECV_LOAD $EXTRA --transport $TRANSPORT --stripes $STRIPES --parity odd --max_samples $N --bw_mbps $bw --rtt_ms $RTT $LABEL --out results/${TAG}_bw${bw}_${load}.jsonl 2>&1 | tee -a results/${TAG}.log | { grep --line-buffered -E '^(probe|item)' || true; }" \
      || { echo "controller run failed at load=$load bw=$bw; see kvnet/results/${TAG}.log on a, ${TAG}_receiver.log on b"; exit 1; }
    gone=0
    if [[ $load != none ]]; then $BB "pgrep -f '[k]vnet.gpu_load' >/dev/null" || gone=$?; fi  # 1: no stressor (255: ssh)
    if [[ $gone == 1 ]]; then  # rows that claim a load they ran without
      out=${TAG}_bw${bw}_${load}.jsonl stamp=$(date -u +%Y%m%dT%H%M%SZ)
      $A "mv kvnet/results/$out kvnet/results/$out.partial-$stamp"
      echo "the stressor died during load=$load bw=$bw (see kvnet/results/${TAG}_stress.log on b): results/$out moved"
      echo "aside to $out.partial-$stamp; rerun to measure it again"
      exit 1
    fi
    gate a docs "results/${TAG}_bw${bw}_${load}.jsonl" || exit $?  # kvnet.gate; 3 stops the session
  done
  if [[ $load != none ]]; then
    $BB "pkill -f '[k]vnet.gpu_load'; true" >/dev/null
    sleep 5
  fi
done
echo "done ($(date +%H:%M:%S))"
