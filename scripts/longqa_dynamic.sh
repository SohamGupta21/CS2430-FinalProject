#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the controller live while the link and the receiver's
# load change during the run (kvnet.agent --schedule), on held-out long documents (--parity odd), a -> b. Two passes over
# the same documents and schedule:
#   fixed  doc_text and doc_kv for every document (one sender read): always-text, always-KV and the per-document oracle,
#          measured under each message's conditions
#   cost   the controller (link estimated online, with jump detection and re-probes; receiver load from its replies),
#          told nothing about the changes
# The schedule is by message: between messages the sender reshapes its own egress (scripts/netem.sh: the payload
# direction; b's netem stays delay-only, so RTT holds) and asks the receiver to start or stop kvnet.gpu_load (control
# frame; the reply waits for the stressor's first report). Synchronous over ssh, resumable: rerun to continue.
#   scripts/longqa_dynamic.sh ["<schedule>"]   default "14:0:none,14:2000:none,14:3000:prefill-loop,14:3000:none,14:0:none"
#                                              (n:bw_mbps:load per segment; 0 = unshaped; kvnet.dynsim's default shape)
#   env: MODEL=Qwen/Qwen3-1.7B (a profile must be fit on the same model)  TAG=lqdyn  PROFILE (required)  STRIPES=8  PIPELINE= (as scripts/longqa_full.sh)  REPROBE_S=30  LINK_JUMP=2  DOC_MAX=16000
#        N=149 (documents to draw the held-out half from)  PORT=5559  PASSES="fixed cost"
#        CHOICES="doc_text doc_kv" ACC_TOL=1 (the controller's formats and budget; the ext run: every document method at a
#        5-point F1 budget) FIXED="doc_text doc_kv" (the fixed pass's formats: the baselines)
#        CALIBRATE=0 CALIB_OUT= ONLINE_SENDER=0 (as scripts/longqa_controller.sh)
# -> results/${TAG}_fixed.jsonl, ${TAG}_cost.jsonl on a; ${TAG}_stress.jsonl on b
#    then: scripts/aws.sh pull; analyze --longqa_dynamic results/aws/a/${TAG}_{fixed,cost}.jsonl
set -euo pipefail
SCHEDULE=${1:-"14:0:none,14:2000:none,14:3000:prefill-loop,14:3000:none,14:0:none"} RTT=2 TAG=${TAG:-lqdyn}
PROFILE=${PROFILE:?set PROFILE (kvnet.controller fit output; the final session: profiles/qwen3-1.7b_t4_longqa_final.json)} STRIPES=${STRIPES:-8} REPROBE_S=${REPROBE_S:-30}
LINK_JUMP=${LINK_JUMP:-2} DOC_MAX=${DOC_MAX:-16000} N=${N:-149} PORT=${PORT:-5559} PASSES=${PASSES:-"fixed cost"}
CHOICES=${CHOICES:-"doc_text doc_kv"} ACC_TOL=${ACC_TOL:-1} FIXED=${FIXED:-"doc_text doc_kv"} CALIBRATE=${CALIBRATE:-0} CALIB_OUT=${CALIB_OUT:-}
EXTRA=""  # the opt-in controller pieces (kvnet.agent --calibrate, --online_sender)
if [[ $CALIBRATE != 0 ]]; then EXTRA="--calibrate $CALIBRATE${CALIB_OUT:+ --calib_out $CALIB_OUT}"; fi
if [[ ${ONLINE_SENDER:-0} == 1 ]]; then EXTRA="$EXTRA --online_sender"; fi
source "$(dirname "$0")/lib.sh"  # B, $A / $BB, shape, unshape
MODEL=${MODEL:-Qwen/Qwen3-1.7B}  # sender, receiver and stressor alike
# shellcheck disable=SC2088  # ~ expands on the hosts, where these commands run
AGENT="~/.local/bin/uv run python -m kvnet.agent --model_name $MODEL${PIPELINE:+ --pipeline $PIPELINE}"
M=$(tr ',' '\n' <<<"$SCHEDULE" | awk -F: '{s += $1} END {print s}')
NLOAD=$(tr ',' '\n' <<<"$SCHEDULE" | awk -F: '$3 != "none" && $3 != prev {n++} {prev = $3} END {print n + 0}')
# ~7 s per message for fixed (one read, both hand-offs), ~5 s for cost, ~2 min per stressor start, ~3 min model loads
echo "plan: $M messages ($SCHEDULE), passes: $PASSES, ~$((M * 12 / 60 + 4 * NLOAD + 3)) min ($(date +%H:%M:%S))"

# pkill in its own command: the receiver command below contains "kvnet.agent", so one shell would match and kill itself
$BB "pkill -f '[k]vnet.agent'; pkill -f '[k]vnet.gpu_load'; true"
$BB "kvnet/scripts/netem.sh 0 $RTT" >/dev/null  # b: delay only, for the whole run; a's egress follows the schedule
$BB "cd kvnet && (setsid nohup $AGENT --role receiver --bind 0.0.0.0 --port $PORT --allow_load_control --stress_out results/${TAG}_stress.jsonl >> results/${TAG}_receiver.log 2>&1 < /dev/null &) && sleep 25"
cleanup() {
  unshape
  $BB "pkill -f '[k]vnet.gpu_load'; pkill -f '[k]vnet.agent'; true"
}
trap cleanup EXIT
COMMON="--host $B --port $PORT --task longqa --doc_tokens 1000 $DOC_MAX --parity odd --max_samples $N --transport fast --stripes $STRIPES --schedule $SCHEDULE --rtt_ms $RTT --netem scripts/netem.sh"
for pass in $PASSES; do
  case $pass in
    fixed) ARGS="--fmt $FIXED" ;;
    cost) ARGS="--policy cost --profile $PROFILE --choices $CHOICES --acc_tol $ACC_TOL --link online --reprobe_s $REPROBE_S --link_jump $LINK_JUMP --recv_load online $EXTRA" ;;
    *) echo "unknown pass: $pass (want fixed, cost)"; exit 1 ;;
  esac
  echo "pass $pass ($(date +%H:%M:%S))"
  # grep may find nothing on a resumed, finished pass: the agent's own exit status decides failure (pipefail)
  $A "set -o pipefail; cd kvnet && $AGENT --role sender $COMMON $ARGS --out results/${TAG}_$pass.jsonl 2>&1 | tee -a results/${TAG}.log | { grep --line-buffered -E '^(probe|item)' || true; }" \
    || { echo "pass $pass failed; see kvnet/results/${TAG}.log on a, ${TAG}_receiver.log on b"; exit 1; }
  gate a docs "results/${TAG}_$pass.jsonl" || exit $?  # kvnet.gate (each segment's link); 3 stops the session
done
echo "done ($(date +%H:%M:%S)); next: scripts/aws.sh pull"
