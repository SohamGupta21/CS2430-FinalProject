#!/usr/bin/env bash
# Every table and figure, from the committed midterm results plus whichever final runs have been pulled
# (scripts/aws.sh pull), into $OUT. An input is passed only when its files exist; a final run replaces the earlier run
# it repeats (bench run2 -> $BENCH_TAG, the long-document pilot -> $LQ_TAG); the 50 ms hand-offs (bench_pass.sh RTT=50,
# _rtt50 files) and KV-of-text (chain_{a,b}.jsonl into --compute, where they get their own section) are added when
# present. Prints the command, then runs it.
#   scripts/analyze_final.sh
#   env: OUT=results/final  BENCH_TAG=final  LQ_TAG=lqfull  LQCTL_TAG=lqctl  LQDYN_TAG=lqdyn  CAUSAL_TAG=causal_ctl
#        LQ_TOKENIZER (e.g. Qwen/Qwen3-0.6B: count answer tokens for records without them, i.e. the pilot's)
# One model per run (analyze refuses to mix models in --longqa): for a second model's long-document run,
#   LQ_TAG=lqfull4b OUT=results/final_4b scripts/analyze_final.sh
set -euo pipefail
A=results/aws/a B=results/aws/b
OUT=${OUT:-results/final} BENCH_TAG=${BENCH_TAG:-final} LQ_TAG=${LQ_TAG:-lqfull} LQCTL_TAG=${LQCTL_TAG:-lqctl}
LQDYN_TAG=${LQDYN_TAG:-lqdyn} CAUSAL_TAG=${CAUSAL_TAG:-causal_ctl}
shopt -s nullglob
compute=("$A/compute_a.jsonl" "$B/compute_b.jsonl")
for f in "$A/chain_a.jsonl" "$B/chain_b.jsonl"; do  # KV-of-text (midterm_pass.sh STEPS=kvtext): its own section
  if [[ -f $f ]]; then compute+=("$f"); fi
done
args=(--compute "${compute[@]}" --bw "$A/bw.jsonl" --out "$OUT")
add() {  # add FLAG FILE...: the flag with the files that exist, if any
  local flag=$1 f have=()
  shift
  for f in "$@"; do [[ -f $f ]] && have+=("$f"); done
  if ((${#have[@]})); then args+=("$flag" "${have[@]}"); fi
}
first() {  # first SET1 | SET2 ...: the first '|'-separated set whose files all exist, into $picked (bash 3.2: no mapfile)
  local set=() f x ok
  picked=()
  for f in "$@" "|"; do
    if [[ $f == "|" ]]; then
      ok=1
      for x in "${set[@]}"; do [[ -f $x ]] || ok=0; done
      if ((ok && ${#set[@]})); then picked=("${set[@]}"); return; fi
      set=()
    else
      set+=("$f")
    fi
  done
}
add --jev results/jev.jsonl
add --spot "$A"/spot_bw*.jsonl
first "$A/bench_${BENCH_TAG}_a.jsonl" "$B/bench_${BENCH_TAG}_b.jsonl" "$A/bench_link_${BENCH_TAG}.jsonl" "|" \
  "$A/bench_run2_a.jsonl" "$B/bench_run2_b.jsonl" "$A/bench_link_run2.jsonl"
add --bench ${picked[@]+"${picked[@]}"} "$A/bench_link_${BENCH_TAG}_rtt50.jsonl" "$A/bench_load_a.jsonl" "$B/bench_load_b.jsonl"
if [[ -f $A/bench_link_${BENCH_TAG}.jsonl ]]; then add --iperf "$A"/iperf_"${BENCH_TAG}"_bw*_P*.json  # 2 ms and _rtt50 runs
else add --iperf "$A"/iperf_run2_bw*_P*.json "$A"/iperf_"${BENCH_TAG}"_bw*_rtt*_P*.json; fi
add --live "$A"/controller_live_bw*.jsonl
add --causal "$A/causal_a.jsonl" "$B/causal_b.jsonl" "$A/${CAUSAL_TAG}_a.jsonl" "$B/${CAUSAL_TAG}_b.jsonl"  # later files win
add --stress "$B/stress_b.jsonl" "$A/stress_a.jsonl"
add --sustain "$A/iperf_sustain_P8.json"
lq=("$A"/"${LQ_TAG}"_bw*.jsonl)
if ((${#lq[@]})); then add --longqa "${lq[@]}"; else add --longqa "$A/longqa_bw0.jsonl" "$A/longqa_bw1000.jsonl"; fi
add --longqa_live "$A"/"${LQCTL_TAG}"_bw*.jsonl
add --longqa_dynamic "$A/${LQDYN_TAG}_fixed.jsonl" "$A/${LQDYN_TAG}_cost.jsonl"
if [[ -n ${LQ_TOKENIZER:-} ]]; then args+=(--lq_tokenizer "$LQ_TOKENIZER"); fi
echo "uv run python -m kvnet.analyze ${args[*]}"
uv run python -m kvnet.analyze "${args[@]}"
