#!/usr/bin/env bash
# Every table and figure of the final report from the final session alone: the files `DEST=results/final_raw
# scripts/aws.sh pull` brings back after `scripts/aws.sh fresh` (docs/experiments.md, section 4). Nothing comes from the
# midterm's results. The GSM8K pass and the bandwidth pass are required; every other input is passed when its files
# exist, and the ones missing are listed (their sections are left out). Prints the command, then runs it.
#   scripts/analyze_final.sh       env: RAW=results/final_raw  OUT=results/final
set -euo pipefail
RAW=${RAW:-results/final_raw} OUT=${OUT:-results/final}
A=$RAW/a B=$RAW/b
shopt -s nullglob
for f in "$A/gsm8k_a.jsonl" "$B/gsm8k_b.jsonl" "$A/bw.jsonl"; do
  [[ -f $f ]] || { echo "missing $f: the GSM8K pass (midterm_pass.sh STEPS=gsm8k) and bw_pass.sh come first"; exit 1; }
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
add --causal "$A/gsm8k_a.jsonl" "$B/gsm8k_b.jsonl"  # the causal variants ran in the GSM8K pass, on the same generations
add --stress "$B/stress_b.jsonl" "$A/stress_a.jsonl"
add --sustain "$A/iperf_sustain_P8.json"
add --longqa "$A"/lqfull_bw*.jsonl
add --longqa_extra "$A"/hotpot_bw*.jsonl "$A"/lqfull4b_bw*.jsonl
add --longqa_live "$A"/lqctl_bw*.jsonl
add --longqa_dynamic "$A/lqdyn_fixed.jsonl" "$A/lqdyn_cost.jsonl"
if ((${#missing[@]})); then echo "no files for: ${missing[*]} (those sections are left out)"; fi
echo "uv run python -m kvnet.analyze ${args[*]}"
uv run python -m kvnet.analyze "${args[@]}"
