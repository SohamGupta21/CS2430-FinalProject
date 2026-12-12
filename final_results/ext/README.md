# final_results/ext/: the ext run, the controller over every method

This folder holds what the ext run adds to the final run's results (`final_results/`, read only). The ext run answers
the professor's feedback: test the controller on every Figure 1a method, on both tasks, not only on text against the
full cache. It covers figures fig12 onward, the data behind each one, and (once the run is analyzed) the digest
`RESULTS_EXT.md`. The plan and how to run it are in `docs/experiments.md`, section 8.

**Status (2026-12-12):**
- The ext smoke run (T4, a few items through every path) is done and pulled (`results/ext_smoke_raw/`).
  `scripts/analyze_ext.sh` runs end to end on it. It found the netem bug below, fixed in PR #72 before the full run.
- The full ext run is done on all three pairs: T4, L4 and L40S, pulled to `results/ext_raw/`, `results/ext_raw_l4/` and
  `results/ext_raw_l40s/` and analyzed (2026-12-12). `RESULTS_EXT.md` is the digest over the three, and `analysis/`
  holds copies of the analysis and an independent cross-check. Every GPU instance is stopped.
- The offline simulation grid over the final run's data (`results/ext/sim/`) is done. fig13-fig15 and the simulated
  panel of fig17 are drawn from it.
- Everything live (fig12, fig16, fig18, fig19, the live panel of fig17) and the ext document setups in the grid
  (every method, the lossy caches included) come once the run is pulled and analyzed. `RESULTS_EXT.md` is written then.

## Files

| path | what it is |
|---|---|
| `ext_run_all_pairs/figures/fig12..fig19_*.png` | **the current figures** (2026-12-12): drawn from the ext run's T4, L4 and L40S data; one claim each, title = the takeaway, computed from the data |
| `ext_run_all_pairs/data/fig12..fig19_*.csv` | the numbers plotted in each current figure |
| `figures/`, `data/` | the earlier set, kept as it was: fig13-fig15 and fig17 drawn 2026-12-08, before the ext run, from the final run's simulation grid only (no ext data, no live panels) |
| `make_figures.py` | draws the figures from `results/ext/`: `uv run python final_results/ext/make_figures.py --out final_results/ext/ext_run_all_pairs` (without `--out` it writes `figures/` and `data/`, over the earlier set); a figure whose input is missing is skipped |
| `RESULTS_EXT.md` | the digest (after the run): what is new, each figure's numbers, caveats |
| `analysis/` | (after the run) copies of `results/ext/live/summary.md`, `results/ext/sim_ext/summary.md` and `results/ext/verify.txt` |

## Figures

| figure | what it shows | source |
|---|---|---|
| fig12 | live, per task: the controller's time against the best single method within its budget (5 points), every GPU pair and condition, with 95% intervals | `results/ext/live/live.csv` |
| fig13 | simulated, every setup and budget (0, 2, 5, 10 points): against the best single method in hindsight, and against the best one the controller's own estimates allow | `results/ext/sim*/rows.csv` |
| fig14 | the ablation table: each piece of the controller off in turn, against the controller told the true link and load | `results/ext/sim*/rows.csv` |
| fig15 | the sensitivity curves: link noise, how often conditions change, RTT 50 ms, the receiver's load | `results/ext/sim*/rows.csv` |
| fig16 | live against simulated on each GPU: time per message and the share of identical picks | `results/ext/live/sim_agreement.csv` |
| fig17 | calibration: the T4's profile as is against self-calibrated, on the L4 and L40S (live and simulated) | `results/ext/live/calibration.csv`, `results/ext/sim*/rows.csv` |
| fig18 | Qwen3-8B: every method per GPU, the striped transport's goodput, the cache against re-reading by document length, striped against pipelined | `results/ext/live/eightb.csv` |
| fig19 | the changing schedule, live: the controller per segment against every method on the same documents | `results/ext/live/dynamic.csv` |

## What is new against the final run

- **Every method on documents.** The lossy caches (`doc_kv_int8`, `doc_kv_int4`, `doc_kv_topk`) are measured next to
  `doc_text`, `doc_kv` and `notes` (the compressed-text method for documents: they have no latent steps). The
  controller trades time against F1 under the same budget mechanism as GSM8K.
- **The controller live at scale on GSM8K:** 100 held-out questions per link (the final run had 10), over every
  format. It also runs with a busy receiver, against the formats within the budget run live as fixed baselines.
- **Live document runs choose among every method.** The final run's live controller chose between `doc_text` and
  `doc_kv` only. The baseline is now the best single method within the budget, chosen afterwards on the same items,
  link and load.
- **A simulator over every method and both tasks** (`kvnet/dynsim.py`, `kvnet/simgrid.py`): every measured setup, four
  budgets, ablations, sensitivity sweeps. Its predictions are checked against every live run (fig16).
- **Self-calibration at connect** (`--calibrate`): the L4 and L40S run the T4's profile both calibrated and as is.
- **Striped 8-stream document hand-offs** (`PIPELINE=off`) for Qwen3-8B on the L40S. The final run's 8B hand-offs
  reached 9-11.5 Gbps on a link that sustains 18.8 Gbps with 8 streams.
- **New data:** every method on each GPU pair (T4, L4, L40S), Qwen3-8B on the L4 (where it fits in 24 GB), HotpotQA with
  every method on the T4, and a held-out GSM8K pass on items 201-299 (the T4; all of 101-299 on the L4 and L40S).

## A correction to the final run: its busy "unshaped" document runs were capped

Found while analyzing the ext smoke run.
- **Cause.** Before PR #72, `scripts/netem.sh` set to bw 0 ("unshaped", delay only) right after a rate cap kept the cap.
  `tc qdisc replace` keeps the netem options it is not given. Every run labeled unshaped that followed a shaped one in
  the same script ran at that cap.
- **Idle runs were fine.** The final run's idle unshaped runs came first and are unaffected: 9-11 Gbps.
- **Affected final-run data** (read only, left as is). Numbers are in `results/ext/live/final_links.csv` and
  `final_busy.csv`, from `kvnet.analyze.ext`:
  - **The busy-receiver baselines** (`lqfull_bw0_prefill-loop`) delivered 1.98 Gbps on the T4 and L4 and 3.97 on the
    L40S. Their pairs' idle unshaped runs delivered 11.0, 9.0 and 10.0.
  - **The live controller with a busy receiver** (`lqctl_bw0_prefill-loop`) delivered 3.96, 3.97 and 7.69 Gbps. So the
    controller and its baselines ran on different links.
  - **The headline it affects.** `final_results/RESULTS.md` item 5 says the controller is "1.27 s (18%) faster with a
    busy T4 receiver". There, the controller sent the cache for 67 of 74 documents. Those transfers took 1.74 s on the
    same documents where the fixed `doc_kv` took 3.47 s: 1.57 s per message over the run, more than the whole 1.27 s.
    That result is the link difference, not the controller. The L4 and L40S busy unshaped rows carry 0.41 s and 0.15 s
    per message of the same bias.
  - **The changing schedules** (`lqdyn*`): segments labeled unshaped after a shaped one ran at its cap (1.98-2.97 Gbps).
    The fixed and live passes ran the same schedule, so they saw the same link, but the labels are wrong, and so is
    anything told "unshaped" there.
  - **The T4 bandwidth pass's bw-0 fit** is 2.02 Gbps, the 2500 Mbps cap before it. GSM8K's unshaped replay used it.
    Its payloads are 1.6-62 MB (median per format, `results/final_raw/a/gsm8k_a.jsonl`). At 2 Gbps instead of ~10, that
    adds at most ~0.2 s to a 25-77 s message, under 1%.
  - **Not affected:** the analyses that use measured compute and a modeled link. These are the document replay, the
    receiver slowdowns, fig09's load breakeven (a local bench) and the simulation grid. Also unaffected: the cache
    against re-reading at each link (idle runs) and the changing schedules' told policy, which was given each segment's
    measured goodput, not its label.
- **What the ext run does about it.** It runs with the fix and re-measures these conditions:
  - the busy unshaped baselines and the controller next to them, on every pair;
  - its own changing schedule.
- **A new check.** The live table's "delivered Gbps: controller / baseline" column shows whether both sides got the same
  link.

## Where the raw data is

- `results/ext_raw/{a,b}/`: T4 pair (host a = sender, b = receiver)
- `results/ext_raw_l4/{a,b}/`: L4 pair
- `results/ext_raw_l40s/{a,b}/`: L40S pair
- `results/ext_smoke_raw/`: the smoke run (`ext_smoke_t4`), a check of every path, not results
- `results/run_pairs_ext.log`, `results/run_pairs_ext.state`: the coordinator's log of the run
- `profiles/qwen3-1.7b_t4_longqa_ext.json`, `profiles/qwen3-8b_l40s_longqa_ext.json`: the document profiles the run fit
  (restored from the pulls by `scripts/analyze_ext.sh`); GSM8K uses the final run's `profiles/qwen3-1.7b_t4_gsm8k_parts.json`
- Read only, for comparison: `results/final_raw/` (the T4's GSM8K pass on items 101-200, the drift check's reference).

`results/` is git-ignored, so the pulls and `results/ext/` are force-added (`git add -f`), as for the final run.

## Regenerating

```bash
scripts/analyze_ext.sh                                   # results/ext/{verify.txt,sim_ext,live} from the pulls
uv run python -m kvnet.simgrid                           # results/ext/sim (the final run's setups; ~10 min, done)
mkdir -p final_results/ext/analysis
cp results/ext/live/summary.md final_results/ext/analysis/live_summary.md
cp results/ext/sim_ext/summary.md final_results/ext/analysis/sim_ext_summary.md
cp results/ext/verify.txt final_results/ext/analysis/
uv run python final_results/ext/make_figures.py
```

## Rules for anyone (person or agent) using this folder

- `results/ext/*/summary.md` and their CSVs are the source of truth; `RESULTS_EXT.md` quotes them. Every figure's
  numbers are in `data/`. Do not invent numbers that are not there.
- Keep the caveats with any claim you lift:
  - The baseline is chosen afterwards, with the true quality of each method on the held-out items. The controller only
    has its fit-half estimates, so at small budgets the two can disagree on which methods qualify. fig13's right panel
    separates that from the choice itself.
  - GSM8K idle compares the controller's picks replayed on the compute pass (like for like), not its live seconds.
  - Documents: `notes` is measured only unshaped and idle. It is ~1 KB, so its unshaped run stands in at every idle
    link, and it is left out of the busy baselines.
  - The simulator charges the calibration's own seconds, about a minute, over each changing schedule. Live, a session
    calibrates once and reuses it.
- The final run's results (`final_results/`, `results/final_raw*`) are never changed by anything here.
- Never commit the report itself (`report/overleaf/` is excluded on purpose).
