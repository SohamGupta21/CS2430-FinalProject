#!/usr/bin/env bash
# The ext run's tables (docs/experiments.md section 8), from the pulls of scripts/session.sh ext_t4, ext_l4 and
# ext_l40s (run_pairs.sh EXT=1: results/ext_raw, results/ext_raw_l4, results/ext_raw_l40s) and, read only, the final
# run's T4 pull (GSM8K items 101-200, and the drift check's reference). Writes $OUT:
#   verify.txt   kvnet.verify over the pulls (every planned file there, complete, the right model)
#   sim_ext/     kvnet.simgrid --ext: the simulation grid over the ext document setups (every method)
#   live/        kvnet.analyze.ext: the live controller against the best single method per pair, task and condition;
#                live against simulated; the T4's profile as is against self-calibrated; Qwen3-8B; the drift check;
#                the changing schedule
# results/ext/sim (the grid over the final run's setups, committed) is read by the figures, not rebuilt here: `uv run
# python -m kvnet.simgrid` rebuilds it (~10 min). The pairs not pulled yet are listed and left out. Then, for the report:
#   cp -r results/ext/sim results/ext/sim_ext results/ext/live results/ext/verify.txt final_results/ext/analysis/
#   uv run python final_results/ext/make_figures.py
#
#   scripts/analyze_ext.sh       env: OUT=results/ext  FINAL=results/final_raw  N_RANDOM=20  N_SENS=10
#                                     PAIRS="T4=results/ext_raw L4=results/ext_raw_l4 L40S=results/ext_raw_l40s"
#                                     RESTORE=1 (copy the profiles the pulls fit into profiles/, when missing there)
#   PAIRS=T4=results/ext_smoke_raw OUT=/tmp/ext_smoke RESTORE=0 scripts/analyze_ext.sh   # the smoke run's pull
set -euo pipefail
OUT=${OUT:-results/ext} FINAL=${FINAL:-results/final_raw} N_RANDOM=${N_RANDOM:-20} N_SENS=${N_SENS:-10}
PAIRS=${PAIRS:-T4=results/ext_raw L4=results/ext_raw_l4 L40S=results/ext_raw_l40s} RESTORE=${RESTORE:-1}
shopt -s nullglob
have=() dirs=() missing=()
for p in $PAIRS; do
  d=${p#*=}
  if [[ -d $d/a ]]; then have+=("$p") dirs+=("$d"); else missing+=("$p"); fi
done
((${#have[@]})) || { echo "no pulled ext results in: $PAIRS (DEST=results/ext_raw[_l4|_l40s] scripts/aws.sh pull)"; exit 1; }
if ((${#missing[@]})); then echo "not pulled yet (left out): ${missing[*]}"; fi
if [[ $RESTORE == 1 ]]; then
  for d in "${dirs[@]}"; do  # the profiles the sessions fit (fit_docs) on host a: the live rows name them under profiles/
    for f in "$d"/a/qwen3-*_ext.json; do
      t=profiles/$(basename "$f")
      if [[ ! -f $t ]]; then
        cp "$f" "$t" && echo "restored $t from $d/a (commit it with the results)"
      elif ! cmp -s "$f" "$t"; then
        echo "warning: $t differs from $d/a/$(basename "$f") (left as it is; the analysis loads the copy whose sha256 the live rows recorded)"
      fi
    done
  done
fi
mkdir -p "$OUT"
echo "== checking the pulled results (kvnet.verify; the report goes to $OUT/verify.txt)"
uv run python -m kvnet.verify "${dirs[@]}" | tee "$OUT/verify.txt" \
  || echo "kvnet.verify found problems (listed above): the analysis runs anyway, but sections over missing or broken files are incomplete"
echo "== the simulation grid over the ext document setups -> $OUT/sim_ext"
if ! uv run python -m kvnet.simgrid --ext --pair "${have[@]}" --n_random "$N_RANDOM" --n_sens "$N_SENS" --out "$OUT/sim_ext"; then
  echo "kvnet.simgrid --ext found nothing to simulate (no extlq_bw0.jsonl pulled yet?): $OUT/sim_ext left out"
fi
echo "== the live runs -> $OUT/live"
echo "uv run python -m kvnet.analyze.ext --pair ${have[*]} --final $FINAL --out $OUT/live"
uv run python -m kvnet.analyze.ext --pair "${have[@]}" --final "$FINAL" --out "$OUT/live"
