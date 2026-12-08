#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the long-document QA workload in full (kvnet.longqa:
# all 149 LongBench-E multifieldqa_en documents of 1k-16k tokens), a -> b, KV over the low-copy transport, striped and
# pipelined on both GPUs (the agents' defaults). Three steps (STEPS), each resumable:
#   all    every format (ALL_FMTS: doc_text, doc_kv, doc_kv_noinstr from one sender read; notes) on the unshaped link: every part
#          that does not depend on the link (reading, encode/decode, re-prefill, answers, F1), for every document
#   links  doc_text and doc_kv (LINK_FMTS; one read) at each shaped link in BWS: measured hand-offs where
#          the link decides. Text payloads are ~50 KB, so with `all` these also give every format's e2e at these links
#   load   (opt-in) LINK_FMTS at each link in LOAD_BWS next to kvnet.gpu_load on b: the receiver-load effect
#          on this workload, measured, and the fixed baselines of longqa_controller.sh's loaded runs (same links). If the
#          stressor is gone when a loaded pass ends, that pass's file is moved aside (rows partly unloaded) and it fails
#   scripts/longqa_full.sh ["<bws>"]   default "6000 4000 2000" (Mbps). At the pilot's costs doc_kv beats re-prefill
#                                      above ~4.6 Gbps unloaded, so these straddle it; netem has only been checked up to
#                                      2.5 Gbps: run scripts/link_check.sh "6000:2 4000:2 2000:2" first
#   env: MODEL=Qwen/Qwen3-1.7B  TAG=lqfull  N=149  STRIPES=8  STEPS="all links" (add load)  LOAD_BWS=4000  DOC_MAX=16000  PORT=5558
#        ALL_FMTS="doc_text doc_kv doc_kv_noinstr notes" (step all)  LINK_FMTS="doc_text doc_kv" (steps links and load; the
#          ext run adds the lossy caches doc_kv_int8 doc_kv_int4 doc_kv_topk, and runs only doc_text on 10-100 Mbps links,
#          where a cache would take minutes per document)
#        PARITY=all (odd: only the held-out half, kvnet.controller.folds, the documents the live controller is compared on)
#        DOC_MIN=1000 (documents of DOC_MIN-DOC_MAX tokens; item ids count within that range: give another range its own TAG)
#        DTYPE (empty: fp16 on CUDA; bfloat16 if a model overflows)
#        PIPELINE (empty: the agents' auto, pipelined on CUDA; off: the plain striped low-copy path on both hosts, faster for
#          caches past ~4k tokens on the L40S; give it its own TAG)
#        SUBSET=multifieldqa_en_e (the LongBench-E set; multi-passage QA, final runs:
#          SUBSET=hotpotqa_e TAG=hotpot N=251 STEPS="all links" scripts/longqa_full.sh "4000")
# Synchronous over ssh on purpose: if the connection drops, the sender dies with it, instead of running on under a link
# the exit trap has already reset (rows labeled with the wrong bandwidth). Rerun the same command to continue.
# -> results/${TAG}_bw<bw>.jsonl (+ ${TAG}_bw<each of LOAD_BWS>_prefill-loop.jsonl, ${TAG}_stress.jsonl on b), then:
#    scripts/aws.sh pull
#    uv run python -m kvnet.controller fit --compute results/aws/a/${TAG}_bw0.jsonl --out profiles/qwen3-1.7b_t4_longqa_full.json
#    uv run python -m kvnet.analyze ... --longqa results/aws/a/${TAG}_bw*.jsonl
set -euo pipefail
BWS=${1:-"6000 4000 2000"} RTT=2 TAG=${TAG:-lqfull} N=${N:-149} STRIPES=${STRIPES:-8} STEPS=${STEPS:-"all links"}
ALL_FMTS=${ALL_FMTS:-"doc_text doc_kv doc_kv_noinstr notes"} LINK_FMTS=${LINK_FMTS:-"doc_text doc_kv"} PARITY=${PARITY:-all}
LOAD_BWS=${LOAD_BWS:-${LOAD_BW:-4000}} DOC_MIN=${DOC_MIN:-1000} DOC_MAX=${DOC_MAX:-16000} PORT=${PORT:-5558}
source "$(dirname "$0")/lib.sh"  # B, $A / $BB, shape, unshape
MODEL=${MODEL:-Qwen/Qwen3-1.7B}  # sender, receiver and stressor alike
SUBSET=${SUBSET:-multifieldqa_en_e}  # the receiver reads it from each message's header
# shellcheck disable=SC2088  # ~ expands on the hosts, where these commands run
AGENT="~/.local/bin/uv run python -m kvnet.agent --model_name $MODEL${DTYPE:+ --dtype $DTYPE}${PIPELINE:+ --pipeline $PIPELINE}"
NBW=$(echo $BWS | wc -w | tr -d ' ') NLB=$(echo $LOAD_BWS | wc -w | tr -d ' ')
NA=$(echo $ALL_FMTS | wc -w | tr -d ' ') NL=$(echo $LINK_FMTS | wc -w | tr -d ' ') ND=$N
if [[ $PARITY != all ]]; then ND=$((N / 2)); fi
# minutes on a T4 (pilot): ~27 s per document with every format (notes ~8 s of writing, four answers), ~7 s with
# doc_text and doc_kv only (one read ~1.5 s at the ~6k-token mean, a re-prefill, two answers), ~10 s of that loaded;
# ~3 s per further format; plus ~3 min of model loads and ~2 min for the stressor to start
est=3
for s in $STEPS; do
  case $s in
    all) est=$((est + ND * (27 + 3 * (NA - 4)) / 60)) ;;
    links) est=$((est + ND * (7 + 3 * (NL - 2)) * NBW / 60)) ;;
    load) est=$((est + ND * (10 + 4 * (NL - 2)) * NLB / 60 + 2)) ;;
    *) echo "unknown step: $s (want all, links, load)"; exit 1 ;;
  esac
done
echo "plan: $N documents ($PARITY), steps: $STEPS (links: $BWS Mbps; load at $LOAD_BWS), stripes $STRIPES, ~$est min ($(date +%H:%M:%S))"

# pkill in its own command: the receiver command below contains "kvnet.agent", so one shell would match and kill itself
$BB "pkill -f '[k]vnet.agent'; true"
$BB "pkill -f '[k]vnet.gpu_load'; true"
$BB "cd kvnet && (setsid nohup $AGENT --role receiver --bind 0.0.0.0 --port $PORT >> results/${TAG}_receiver.log 2>&1 < /dev/null &) && sleep 25"
cleanup() {
  unshape
  $BB "pkill -f '[k]vnet.gpu_load'; true"
  $BB "pkill -f '[k]vnet.agent'; true"
}
trap cleanup EXIT

run() {  # run BW FORMATS OUT [extra sender args]: one sender pass on that link
  local bw=$1 fmts=$2 out=$3
  shift 3
  echo "bw=$bw Mbps: $fmts -> $out ($(date +%H:%M:%S))"
  shape $bw $RTT
  # grep may find nothing on a resumed, finished pass: the agent's own exit status decides failure (pipefail)
  $A "set -o pipefail; cd kvnet && $AGENT --role sender --host $B --port $PORT --task longqa --lq_subset $SUBSET --doc_tokens $DOC_MIN $DOC_MAX --fmt $fmts --transport fast --stripes $STRIPES --parity $PARITY --max_samples $N --bw_mbps $bw --rtt_ms $RTT $* --out results/$out 2>&1 | tee -a results/${TAG}.log | { grep --line-buffered '^item' || true; }" \
    || { echo "failed at bw=$bw ($fmts); see kvnet/results/${TAG}.log on a, ${TAG}_receiver.log on b"; exit 1; }
  gate a docs "results/$out" || exit $?  # F1, out of memory, what the link delivered (kvnet.gate; 3 stops the session)
}

for s in $STEPS; do
  case $s in
    all) run 0 "$ALL_FMTS" "${TAG}_bw0.jsonl" ;;
    links) for bw in $BWS; do run "$bw" "$LINK_FMTS" "${TAG}_bw$bw.jsonl"; done ;;
    load)
      n0=$($BB "wc -l 2>/dev/null < kvnet/results/${TAG}_stress.jsonl || echo 0")
      $BB "cd kvnet && (setsid nohup ~/.local/bin/uv run python -m kvnet.gpu_load --model_name $MODEL --out results/${TAG}_stress.jsonl >> results/${TAG}_stress.log 2>&1 < /dev/null &)"
      for _ in $(seq 30); do  # wait (up to 5 min) for the stressor's first throughput report
        n=$($BB "wc -l 2>/dev/null < kvnet/results/${TAG}_stress.jsonl || echo 0")
        [[ ${n:-0} -gt ${n0:-0} ]] && break
        sleep 10
      done
      [[ ${n:-0} -gt ${n0:-0} ]] || { echo "stressor never reported; see kvnet/results/${TAG}_stress.log on b"; exit 1; }
      for bw in $LOAD_BWS; do
        out=${TAG}_bw${bw}_prefill-loop.jsonl
        run "$bw" "$LINK_FMTS" "$out" --load_label prefill-loop
        gone=0; $BB "pgrep -f '[k]vnet.gpu_load' >/dev/null" || gone=$?  # 1: no stressor (255: ssh failed, not that)
        if [[ $gone == 1 ]]; then  # some of these rows ran without the load they claim
          stamp=$(date -u +%Y%m%dT%H%M%SZ)
          $A "mv kvnet/results/$out kvnet/results/$out.partial-$stamp"
          echo "the stressor died during the loaded pass at bw=$bw (see kvnet/results/${TAG}_stress.log on b):"
          echo "results/$out moved aside to $out.partial-$stamp; rerun to measure it again"
          exit 1
        fi
      done
      $BB "pkill -f '[k]vnet.gpu_load'; true" >/dev/null
      ;;
  esac
done
echo "done ($(date +%H:%M:%S)); next: scripts/aws.sh pull"
