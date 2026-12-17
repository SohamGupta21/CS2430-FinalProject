#!/usr/bin/env bash
# Analyze the original final session (the extension has its own analyze_ext.sh): the files `DEST=results/final_raw
# scripts/aws.sh pull` brings back after `scripts/aws.sh fresh` (docs/experiments.md, section 4). Nothing comes from the
# midterm's results. The GSM8K pass and the bandwidth pass are required; every other input is passed when its files
# exist, and the ones missing are listed (their sections are left out). Prints the command, then runs it.
#   scripts/analyze_final.sh       env: RAW=results/final_raw  OUT=results/final
#                                       EXTRA="results/final_raw_l4 results/final_raw_l40s" (other machine pairs, if pulled)
# The T4 pair's runs are the primary sets; the other pairs' (and other models') runs go in the *_extra flags: their
# benchmarks (across GPUs, fig16), GSM8K passes of other models (across models), document runs (per GPU, model and
# dataset, plus whether the T4 profile carries over) and controller live runs (against their own fixed runs).
set -euo pipefail
RAW=${RAW:-results/final_raw} OUT=${OUT:-results/final} EXTRA=${EXTRA:-results/final_raw_l4 results/final_raw_l40s}
A=$RAW/a B=$RAW/b
shopt -s nullglob
for f in "$A"/qwen3-*_final.json; do  # profiles session.sh fit on host a: the rows name them under profiles/
  [[ -f profiles/$(basename "$f") ]] || { cp "$f" profiles/ && echo "restored profiles/$(basename "$f") (commit it with the results)"; }
done
dirs=("$RAW"); for E in $EXTRA; do [[ -d $E ]] && dirs+=("$E"); done
echo "== checking the pulled results (kvnet.verify; the report goes to $OUT/verify.txt, its verdict into summary.md)"
mkdir -p "$OUT"
uv run python -m kvnet.verify "${dirs[@]}" | tee "$OUT/verify.txt" \
  || echo "kvnet.verify found problems (listed above): the analysis runs anyway, but sections over missing or broken files are incomplete"
for f in "$A/gsm8k_a.jsonl" "$B/gsm8k_b.jsonl" "$A/bw.jsonl"; do
  [[ -f $f ]] || { echo "missing $f: the GSM8K pass (measure.sh STEPS=gsm8k) and bw_pass.sh come first"; exit 1; }
done
compute=("$A/gsm8k_a.jsonl" "$B/gsm8k_b.jsonl")
for f in "$A/chain_a.jsonl" "$B/chain_b.jsonl"; do  # KV-of-text (STEPS=kvtext): its own section
  if [[ -f $f ]]; then compute+=("$f"); fi
done
args=(--compute "${compute[@]}" --bw "$A/bw.jsonl" --out "$OUT")
missing=()
add() {  # add FLAG FILE...: the flag with the files that exist; else note what is missing
  local flag=$1 f have=()
  shift
  for f in "$@"; do [[ -f $f ]] && have+=("$f"); done
  if ((${#have[@]})); then args+=("$flag" "${have[@]}"); else missing+=("$flag"); fi
}
add --jev "$RAW/jev.jsonl"  # kvnet.jev --first ... --out results/final_raw/jev.jsonl (laptop, needs the Jev key)
add --spot "$A"/spot_bw*.jsonl
add --bench "$A/bench_final_a.jsonl" "$B/bench_final_b.jsonl" "$A/bench_link_final.jsonl" "$A/bench_link_final_rtt50.jsonl" \
  "$A/bench_load_a.jsonl" "$B/bench_load_b.jsonl"
add --iperf "$A"/iperf_final_bw*_P*.json
add --live "$A"/controller_live_bw*.jsonl
causal=("$A/gsm8k_a.jsonl" "$B/gsm8k_b.jsonl")  # the causal variants ran in each GSM8K pass, on the same generations
for E in $EXTRA; do causal+=("$E"/a/gsm8k8b_a.jsonl "$E"/b/gsm8k8b_b.jsonl); done  # 8B's (L40S), its own section
add --causal "${causal[@]}"
add --stress "$B/stress_b.jsonl" "$A/stress_a.jsonl"
add --sustain "$A/iperf_sustain_P8.json"
add --longqa "$A"/lqfull_bw*.jsonl
xbench=() xcompute=() xlq=() xlive=() xsustain=() xlinks=() xseeds=() xdrift=()
for E in $EXTRA; do  # other machine pairs (DEST=results/final_raw_<pair> scripts/aws.sh pull)
  xbench+=("$E/a/bench_final_a.jsonl" "$E/b/bench_final_b.jsonl" "$E/a/bench_link_final.jsonl")
  for f in "$E"/a/gsm8k*_a.jsonl "$E"/b/gsm8k*_b.jsonl; do  # the extra seeds' passes (*_s<seed>_*) go in --compute_seeds
    if [[ $f == *_s[0-9]*_[ab].jsonl ]]; then xseeds+=("$f"); else xcompute+=("$f"); fi
  done
  xlq+=("$E"/a/lqfull*_bw*.jsonl "$E"/a/hotpot*_bw*.jsonl)
  xlive+=("$E"/a/lqctl_bw*.jsonl)
  xdrift+=("$E"/a/lqdrift_bw*.jsonl)
  xsustain+=("$E/a/iperf_sustain_P8.json")
  xlinks+=("$E"/a/linkcheck*_P*.json)
done
add --bench_extra ${xbench[@]+"${xbench[@]}"}
add --compute_extra ${xcompute[@]+"${xcompute[@]}"}
add --compute_seeds "$A"/gsm8k_s[0-9]*_a.jsonl "$B"/gsm8k_s[0-9]*_b.jsonl ${xseeds[@]+"${xseeds[@]}"}  # seeds 43, 44 of each GSM8K pass
add --sustain_extra ${xsustain[@]+"${xsustain[@]}"}
add --linkcheck "$A"/linkcheck*_P*.json ${xlinks[@]+"${xlinks[@]}"}
add --longqa_extra "$A"/hotpot_bw*.jsonl "$A"/lqfull4b_bw*.jsonl "$A"/lqfull06b_bw*.jsonl ${xlq[@]+"${xlq[@]}"}
add --longqa_live "$A"/lqctl_bw*.jsonl ${xlive[@]+"${xlive[@]}"}
add --longqa_drift "$A"/lqdrift_bw*.jsonl ${xdrift[@]+"${xdrift[@]}"}  # the same documents again before the live controller
add --longqa_dynamic "$A"/lqdyn*_fixed.jsonl "$A"/lqdyn*_cost.jsonl  # both live schedules (lqdyn, lqdyn2)
if ((${#missing[@]})); then echo "no files for: ${missing[*]} (those sections are left out)"; fi
echo "uv run python -m kvnet.analyze ${args[*]}"
uv run python -m kvnet.analyze "${args[@]}"
