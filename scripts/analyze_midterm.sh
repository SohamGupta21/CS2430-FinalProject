#!/usr/bin/env bash
# The midterm's tables and figures from the committed midterm results (results/aws/{a,b}, results/jev.jsonl), into
# $OUT (default results/midterm_check, so the committed results/midterm stays as it is). Also the regression check for
# analysis changes: on these files the midterm's sections come out as committed, except where the analysis has since
# been corrected: random routing in the Jev comparison draws as many items as Jev routes (not q of them), and the
# long-document pilot's held-out half counts item 0 when alternating within a length bucket, as the agent's --parity
# and `controller fit` always did (its replay and simulation numbers moved by a few percent); and GSM8K answers are
# graded by number (kvnet.grading: \boxed{26.00} is right for 26), which moves the KV formats' accuracy up 1-3 points.
#   scripts/analyze_midterm.sh            env: OUT=results/midterm_check
set -euo pipefail
A=results/aws/a B=results/aws/b OUT=${OUT:-results/midterm_check}
args=(--compute "$A/compute_a.jsonl" "$B/compute_b.jsonl" --bw "$A/bw.jsonl" --out "$OUT" --jev results/jev.jsonl
      --spot "$A"/spot_bw*.jsonl
      --bench "$A/bench_run2_a.jsonl" "$B/bench_run2_b.jsonl" "$A/bench_link_run2.jsonl" "$A/bench_load_a.jsonl" "$B/bench_load_b.jsonl"
      --iperf "$A"/iperf_run2_bw*_P*.json --live "$A"/controller_live_bw*.jsonl --causal "$A/causal_a.jsonl" "$B/causal_b.jsonl"
      --stress "$B/stress_b.jsonl" "$A/stress_a.jsonl" --sustain "$A/iperf_sustain_P8.json"
      --longqa "$A/longqa_bw0.jsonl" "$A/longqa_bw1000.jsonl")
echo "uv run python -m kvnet.analyze ${args[*]}"
uv run python -m kvnet.analyze "${args[@]}"
