# ext_run_all_pairs/: the ext run's figures, from all three GPU pairs

Drawn 2026-12-12 by `uv run python final_results/ext/make_figures.py --out final_results/ext/ext_run_all_pairs` from
`results/ext/` (`scripts/analyze_ext.sh` over the T4, L4 and L40S pulls, main 845047e). These are the figures to use.

- `figures/fig12..fig19_*.png`: one claim each; each title is computed from the data.
- `data/fig12..fig19_*.csv`: the numbers plotted in each figure.

The earlier set in `../figures/` and `../data/` (fig13-fig15 and fig17, drawn 2026-12-08 before the ext run, from the
final run's simulation grid only) is kept unchanged for the record. The numbers behind every figure are discussed in
`../RESULTS_EXT.md`.

| figure | what it shows |
|---|---|
| fig12 | live, documents and GSM8K: the controller against the best single method within its 5-point budget, every pair and condition, 95% intervals |
| fig13 | simulated, every setup and budget: against the best method in hindsight and against the best its own estimates allow |
| fig14 | ablations: each piece of the controller off in turn, against the controller told the true link and load |
| fig15 | sensitivity: link noise, how often conditions change, RTT 50 ms, the receiver's load |
| fig16 | live against simulated: time per message and the share of identical picks |
| fig17 | calibration: the T4's profile as is against self-calibrated, on the L4 and L40S (live and simulated) |
| fig18 | Qwen3-8B: every method per GPU, goodput per link, the cache against re-reading by length, striped against pipelined |
| fig19 | the changing schedule, live: the controller per segment against every method on the same documents |
