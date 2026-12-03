# final_results/: the final run's results, for the final presentation

Start here. This folder holds everything known so far from the final AWS run of the CS2430 project
("Network-Aware Transport for KV-Cache Communication Between LLM Agents"): a readable digest, presentation figures,
the data behind each figure, and a copy of the full analysis. It sits at the repo root (not under the git-ignored
`results/`) so that tools that skip ignored files still find it. Committed together with the raw data it is built from.

**Status (2026-12-02, ~16:00 UTC):** T4 and L4 pairs done and analyzed. The L40S pair (Qwen3-8B, extra GSM8K draws,
third GPU) has not run: AWS has had no `g6e.xlarge` capacity in us-east-1 since 13:52 UTC Dec 1 (146 tries so far), and
the GPU quota requests for us-east-2 / us-west-2 are still open. The Jev
comparison is done (GSM8K items 101-300). Everything below covers T4 + L4 + Jev.

## Files

| path | what it is |
|---|---|
| `RESULTS.md` | **the digest**: status and provenance, headline findings, every experiment's key numbers, midterm vs final, caveats, pending work, a suggested presentation order, figure index |
| `figures/fig01..fig10_*.png` | presentation figures (one claim each; title = the takeaway) |
| `data/fig01..fig10_*.csv` | the numbers plotted in each figure |
| `make_figures.py` | regenerates `figures/` and `data/` from `analysis/summary.md` (`uv run python final_results/make_figures.py` from the repo root) |
| `analysis/summary.md` | the full analysis report (~1,400 lines, every table), copied from `results/final/summary.md` |
| `analysis/verify.txt` | completeness check of the raw results (`kvnet.verify`) |
| `analysis/figures/` | the analysis's own 32 detailed figures (fig1-fig16, fig_midterm) |

## Where the raw data is

- `results/final_raw/{a,b}/`: T4 pair, every JSONL / log the session wrote (host a = sender, b = receiver)
- `results/final_raw_l4/{a,b}/`: L4 pair
- `results/final_raw/jev.jsonl`: Jev's score per GSM8K item (laptop run)
- `results/run_pairs.log`, `results/run_pairs.state`: the coordinator's log of the whole run
- `profiles/qwen3-1.7b_t4_final.json`, `profiles/qwen3-1.7b_t4_longqa_final.json`: the controller profiles fit during the run
- `results/` is git-ignored, so these were force-added (`git add -f`), as the midterm's `results/aws/` was.
  `results/final/` is not committed: it is identical to `analysis/` and `scripts/analyze_final.sh` rebuilds it

Record format and every experiment's script: `docs/experiments.md` (sections 2, 4 and 6).

## Refreshing after the L40S pair

```bash
scripts/analyze_final.sh                                   # rebuilds results/final/ from results/final_raw*
cp results/final/summary.md results/final/verify.txt final_results/analysis/
cp results/final/*.png results/final/*.pdf final_results/analysis/figures/
uv run python final_results/make_figures.py                # fig02 and fig03 pick up an L40S panel automatically
```

Then update the status lines in this README and `RESULTS.md` sections 0 and 6.

## Rules for anyone (person or agent) using this folder

- `analysis/summary.md` is the source of truth; `RESULTS.md` quotes it. Do not invent numbers that are not in it.
- Say "GSM8K accuracy is one draw" until the L40S seeds are in, and keep the caveats in `RESULTS.md` section 5 with any
  claim you lift.
- The GSM8K compute speedup of KV formats over text is the latent reasoning method, not the network.
- Never commit the report itself (`report/overleaf/` is excluded on purpose).
