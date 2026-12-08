# final_results/: the final run's results, for the final presentation

Start here. This folder holds everything known so far from the final AWS run of the CS2430 project
("Network-Aware Transport for KV-Cache Communication Between LLM Agents"): a readable digest, presentation figures,
the data behind each figure, and a copy of the full analysis. It sits at the repo root (not under the git-ignored
`results/`) so that tools that skip ignored files still find it. Committed together with the raw data it is built from.

**Status (2026-12-08):** the final run is complete and analyzed: T4, L4 and L40S pairs (the L40S pair ran Dec 5-6
after waiting ~3.5 days for AWS capacity; it added Qwen3-8B, three GSM8K draws and the third GPU) plus the Jev
comparison (GSM8K items 101-300). Everything below covers all of it.

## Files

| path | what it is |
|---|---|
| `RESULTS.md` | **the digest**: status and provenance, headline findings, every experiment's key numbers, midterm vs final, caveats, pending work, a suggested presentation order, figure index |
| `figures/fig01..fig11_*.png` | presentation figures (one claim each; title = the takeaway) |
| `data/fig01..fig11_*.csv` | the numbers plotted in each figure |
| `make_figures.py` | regenerates `figures/` and `data/` from `analysis/summary.md` (`uv run python final_results/make_figures.py` from the repo root) |
| `analysis/summary.md` | the full analysis report (~2,100 lines, every table), copied from `results/final/summary.md` |
| `analysis/verify.txt` | completeness check of the raw results (`kvnet.verify`) |
| `analysis/figures/` | the analysis's own 34 detailed figures (fig1-fig16, fig_midterm) |

## Where the raw data is

- `results/final_raw/{a,b}/`: T4 pair, every JSONL / log the session wrote (host a = sender, b = receiver)
- `results/final_raw_l4/{a,b}/`: L4 pair
- `results/final_raw_l40s/{a,b}/`: L40S pair (also Qwen3-8B and GSM8K seeds 43, 44)
- `results/final_raw/jev.jsonl`: Jev's score per GSM8K item (laptop run)
- `results/run_pairs.log`, `results/run_pairs.state`: the coordinator's log of the whole run
- `profiles/qwen3-1.7b_t4_final.json`, `profiles/qwen3-1.7b_t4_longqa_final.json`: the controller profiles fit during the run
- `results/` is git-ignored, so these were force-added (`git add -f`), as the midterm's `results/aws/` was.
  `results/final/` is not committed: it is identical to `analysis/` and `scripts/analyze_final.sh` rebuilds it

Record format and every experiment's script: `docs/experiments.md` (sections 2, 4 and 6).

## Regenerating

```bash
scripts/analyze_final.sh                                   # rebuilds results/final/ from results/final_raw*
cp results/final/summary.md results/final/verify.txt final_results/analysis/
cp results/final/*.png results/final/*.pdf final_results/analysis/figures/
uv run python final_results/make_figures.py
```



## Rules for anyone (person or agent) using this folder

- `analysis/summary.md` is the source of truth; `RESULTS.md` quotes it. Do not invent numbers that are not in it.
- GSM8K accuracy over three draws is in `RESULTS.md` 3.1 and fig11; single-draw tables (seed 42) are labeled as such.
  Keep the caveats in `RESULTS.md` section 5 with any claim you lift.
- The GSM8K compute speedup of KV formats over text is the latent reasoning method, not the network.
- Never commit the report itself (`report/overleaf/` is excluded on purpose).
