# RESULTS_EXT.md: the ext run (T4, L4 and L40S)

**Status (2026-12-12).** All three pairs are done, and every number below comes from them. The L40S waited a day for
AWS capacity (g6e.xlarge in us-east-1b had none from 2026-12-10 11:55 to 2026-12-11 10:25 UTC). The coordinator
retried every 10 minutes and then ran it with the same code as the others. Every GPU instance is stopped.

| pair | instances | session | ran (UTC) | code | pull |
|---|---|---|---|---|---|
| T4 | g4dn.xlarge x2 | `ext_t4` | 2026-12-09 03:00 - 18:07 | main c4df91a | `results/ext_raw/` (78 files) |
| L4 | g6.xlarge x2 | `ext_l4` | 2026-12-09 18:18 - 2026-12-10 11:55 | main c4df91a | `results/ext_raw_l4/` (113 files) |
| L40S | g6e.xlarge x2 | `ext_l40s` | 2026-12-11 10:26 - 23:42 | main c4df91a | `results/ext_raw_l40s/` (121 files) |

Model: Qwen3-1.7B everywhere, plus Qwen3-8B on the L4 and the L40S (it fit on both, so no 8B step was skipped).
Controller budget: `acc_tol` 0.05, i.e. 5 points of F1 or accuracy. The L4 and L40S run the T4's 1.7B profile, as is
and self-calibrated; the L40S fits its own 8B profile.

## How these numbers were checked

1. **`kvnet.verify`** over the three pulls: 0 problems, 3 warnings (`analysis/verify.txt`). Every planned file is
   there, complete and from the right model. All three warnings are the known `uncommitted_changes: true` in the
   session manifests: `scripts/aws.sh sync` leaves out the tracked PDFs, so the hosts' checkouts look dirty. The code
   that ran is exactly c4df91a on every pair.
2. **The L40S pull is one clean session:** one start and one end in its manifest (10:26 and 23:41 UTC), every file
   written after the start, and the 121 files' sha256 identical on the coordinator and the laptop.
3. **An independent recomputation** (`analysis/crosscheck.py`, plain Python, no `kvnet` import) re-derives the
   headline numbers from the raw JSONL and compares them with `results/ext/live/*.csv`. 106 of 106 checks pass
   (`analysis/crosscheck.md`). It checks:
   - every row's GPU and model;
   - no duplicate rows;
   - every controller row ran the method it chose;
   - each document and GSM8K controller run's mean time, quality and picks (1.7B and 8B);
   - the allowed set and the best fixed baseline;
   - the changing schedule;
   - the 8B per-method rows and the L40S's pipelined against striped hand-offs;
   - the drift check.
4. **Adding the L40S changed no T4 or L4 number.** Every T4 and L4 row of the committed `results/ext/live/*.csv` and
   `results/ext/sim_ext/rows.csv` is still there, unchanged (`eightb.csv` only gained five columns for the
   pipelined comparison).
5. **The netem fix (PR #72) holds.** Busy unshaped document links now deliver what idle ones do:

   | pair | idle | busy |
   |---|---|---|
   | T4 | 14.3 Gbps | 12.0 Gbps |
   | L4 | 9.7 Gbps | 9.6 Gbps |
   | L40S | 15.6 Gbps | 18.2 Gbps |

   These are medians over transfers of 1 MB and up (crosscheck section 4). In the final run, the busy runs were
   capped at 2-4 Gbps.
6. **The T4 drift check:** 50 of 50 GSM8K rows (10 questions x 5 methods) are graded the same as in the final run
   (2026-11-30), with compute 0.95-0.96x then.

## Headlines

- **Documents: the controller is within 0-2% of the best single method where `doc_text` is the right call, but it
  never beats the best fixed method on a fixed link.** Where it falls behind, there are two causes:
  - **The T4 and L4 at 2000-8000 Mbps (and the L4 unshaped): +6.6% to +10.5%.** There the fastest method within the
    budget on the held-out documents is `doc_kv_int4`. The controller's profile, fit on the other half of the
    documents, puts int4 just outside the 5-point budget (fit F1: 0.431 against `notes` 0.497), so it never picks it.
    It uses `doc_kv_int8` or `doc_text` instead, and gets higher F1 than the baseline (0.449 against 0.413 on the T4
    at 4000 Mbps). So the gap is the two halves of the documents disagreeing about int4's quality, not a timing error.
  - **The L40S with the T4's profile at 4000 Mbps and up: +4.0% to +6.8% idle, +12.3% busy unshaped.** The L40S
    re-reads a document in 1.23 s, so `doc_text` is the best method at almost every link. The T4's profile, made on
    a GPU that re-reads 3.8x slower, still sends some documents as a cache. Self-calibration fixes most of this:
    +0.6% to +3.7% idle (see Calibration).

  The simulator agrees that the choice itself costs little: against the best method its own profile allows, the
  controller is within +0.4% to +0.9% (sim grid, MultiFieldQA 1.7B and 8B, own profile, fixed links, 5 points, every
  GPU).
- **The changing schedule is where per-message choice pays off.** The schedule has six 12-document segments with a
  different link or receiver load each (scaled to each pair's link). Over the 72 documents:

  | pair | controller | `doc_text` | `doc_kv_int8` | `doc_kv` | `doc_kv_int4` (F1 0.41) | `doc_kv_topk` (F1 0.36) |
  |---|---|---|---|---|---|---|
  | T4 | 4.72 s | 5.67 s | 5.58 s | 7.39 s | 4.93 s | 3.73 s |
  | L4 | 2.74 s | 2.93 s | 4.06 s | 5.87 s | 3.25 s | 2.56 s |
  | L40S | 1.29 s | 1.29 s | 2.07 s | 2.98 s | 1.68 s | 1.36 s |

  Against the fastest single method within the 5-point budget over the whole schedule (chosen afterwards, as in
  fig19), the controller is 4.3% faster on the T4 (that method is `doc_kv_int4`: F1 0.410, 4.1 points below `notes`),
  6.4% faster on the L4 (`doc_text`) and level on the L40S (`doc_text`, +0.1%; picked on 65 of 72). Against the
  methods that keep full quality it is 15-17% faster on the T4 (`doc_text`, `doc_kv_int8`; `doc_kv` and `notes` are
  slower still). Only `doc_kv_topk`, outside the budget, is faster on the T4 and L4. The controller's F1 matches the
  full-quality methods': 0.445 / 0.444 / 0.441 against 0.440-0.448.
- **GSM8K on the T4 and the L40S: the controller ties the best method at every link.** It picks `kv_drop_critic` on
  every question at unshaped, 1000 and 100 Mbps on both, and that is the best method within the budget (+0.0%). At
  10 Mbps the T4 mixes `kv_drop_prompts` and `kv_topk` (+2.6%, 95% CI of the gap -1.4 to +3.2 s, not significant);
  the L40S picks `kv_latent_only`, the best there (+0.0%). With a busy receiver: T4 -0.0%, L40S -1.7% (CI -0.42 to
  -0.24 s).
- **GSM8K on the L4: -24% to -35% against the best method in the budget, but read it with care.** The L4 runs the
  T4's profile, in which `kv_drop_critic` is the most accurate method (0.91 on the T4's held-out questions). On the
  same 100 questions:

  | method | T4 | L4 | L40S |
  |---|---|---|---|
  | `text` | 0.87 | 0.92 | 0.90 |
  | `kv_drop_critic` | 0.91 | 0.84 | 0.87 |
  | `kv_latent_only` | 0.85 | 0.87 | 0.86 |
  | `kv_drop_prompts` | 0.88 | 0.87 | 0.88 |

  On the L4, `kv_drop_critic` is 8 points behind `text`, outside the 5-point budget. So the baseline is the slower
  `kv_latent_only`, and the controller's speed-up comes from a method the L4's own measurement would not allow
  (accuracy 0.84 against 0.87). On the L40S the same method is 3 points behind `text`, inside the budget, and there
  the controller simply ties it. Whether the L4 really scores `kv_drop_critic` lower is borderline:
  - T4 against L4: 8 of its 9 disagreements favor the T4 (two-sided sign test p ≈ 0.04);
  - T4 against L40S: 6 of 8 favor the T4 (p ≈ 0.29); L4 against L40S: 4 of 5 favor the L40S (p ≈ 0.38);
  - on 100 questions, each accuracy has a standard error of about 3.5 points.

  The comparison sits on the edge of the budget either way. At 10 Mbps the L4 controller is +9.2% (CI -0.1 to
  +5.9 s).
- **Live matches the simulator.** For documents and idle GSM8K, the measured mean is within -3.6% to +6.7% of the
  simulated one on every pair, and both name the same best fixed method in every condition. The exception is busy
  GSM8K on the T4 and L4: the simulator predicts 29% (T4) and 13% (L4) slower than measured; on the L40S, 4.7%.
- **Self-calibration matters more the further the GPU is from the T4.** On the L4 (about 2x the T4's compute) it
  changes little: 1.7 points better on the unshaped idle link, up to 1.3 points worse elsewhere. On the L40S (about
  7-8x faster re-prefill on documents) it cuts the gap at 4000 Mbps and up from +4.0-6.8% to +0.6-3.7% idle, and from
  +12.3% to +8.6% busy unshaped; at 1000 Mbps and below, where every run picks `doc_text`, it is 0.5-1.6 points
  worse. Its one-off cost (22 s on documents) is not in these numbers; the simulator charges it, see below.
- **Qwen3-8B: the cache beats re-reading only on fast links, and on the L40S barely at all.** On the L4's unshaped
  link `doc_kv` is faster than `doc_text` for 98-100% of documents (by 0.3 s at under 2k tokens, 2.4 s at over 8k);
  at 2000 Mbps and below it is slower for every document. The L40S re-reads 3x faster than the L4 (2.48 against
  7.37 s), so even on its 19 Gbps unshaped link the full cache saves only 0.0-0.2 s, and at 8000 Mbps and below it
  loses every document. The quantized caches still win: `doc_kv_int4` takes 1.88 s against 2.48 at F1 0.522 against
  0.526. With its own 8B profile, the L40S controller picks int4 at 4000 Mbps and up and `doc_text` below, within
  +1.0% to +4.6% of the best fixed method.
- **Pipelined 8B hand-offs (L40S) are 4% faster than striped ones** for `doc_kv`: 2.37 against 2.46 s per document
  (paired difference -0.10 s, 95% CI -0.16 to -0.02, faster on 71 of 74 documents), even though the transfer itself
  measures 0.03 s longer. `doc_text`, which sends no cache, is unchanged (+0.2%).

## Documents: every method, fixed, per link

These are the fixed runs every baseline is chosen from: mean seconds per document over all 148 measured documents
(both halves). '-' means not run at that link; at 10 and 100 Mbps only `doc_text` is run, since a cache of over
200 MB would take minutes. "Busy" means the receiver runs a prefill loop (the stressor).

**T4**

| link | doc_text | doc_kv | doc_kv_int8 | doc_kv_int4 | doc_kv_topk | notes |
|---|---|---|---|---|---|---|
| unshaped, idle | 4.73 | 3.51 | 3.42 | 3.41 | 2.81 | 7.23 |
| unshaped, busy | 7.50 | 4.92 | 4.73 | 4.96 | 3.19 | - |
| 4000 Mbps | 4.76 | 4.66 | 4.06 | 3.81 | 3.07 | - |
| 4000 Mbps, busy | 7.52 | 5.91 | 5.32 | 5.27 | 3.48 | - |
| 2000 Mbps | 4.74 | 6.30 | 4.88 | 4.26 | 3.47 | - |
| 1000 Mbps | 4.73 | 9.61 | 6.56 | 5.19 | 4.29 | - |
| 100 Mbps | 4.75 | - | - | - | - | - |
| 10 Mbps | 4.77 | - | - | - | - | - |
| F1 (unshaped idle) | 0.456 | 0.456 | 0.463 | 0.422 | 0.354 | 0.475 |
| payload MB | 0.0 | 820.1 | 416.5 | 230.7 | 205.1 | 0.0 |

**L4**

| link | doc_text | doc_kv | doc_kv_int8 | doc_kv_int4 | doc_kv_topk | notes |
|---|---|---|---|---|---|---|
| unshaped, idle | 2.43 | 2.45 | 2.19 | 2.05 | 1.71 | 4.78 |
| unshaped, busy | 3.92 | 3.28 | 3.01 | 2.94 | 2.01 | - |
| 8000 Mbps | 2.45 | 2.58 | 2.27 | 2.11 | 1.70 | - |
| 4000 Mbps | 2.45 | 3.35 | 2.69 | 2.34 | 1.90 | - |
| 4000 Mbps, busy | 3.93 | 4.15 | 3.51 | 3.22 | 2.26 | - |
| 2000 Mbps | 2.44 | 5.01 | 3.53 | 2.81 | 2.32 | - |
| 1000 Mbps | 2.43 | 8.33 | 5.21 | 3.74 | 3.15 | - |
| 100 Mbps | 2.47 | - | - | - | - | - |
| 10 Mbps | 2.49 | - | - | - | - | - |
| F1 (unshaped idle) | 0.458 | 0.458 | 0.457 | 0.427 | 0.352 | 0.469 |
| payload MB | 0.0 | 820.1 | 416.5 | 230.7 | 205.1 | 0.0 |

**L40S**

| link | doc_text | doc_kv | doc_kv_int8 | doc_kv_int4 | doc_kv_topk | notes |
|---|---|---|---|---|---|---|
| unshaped, idle | 1.23 | 1.45 | 1.30 | 1.23 | 1.07 | 3.89 |
| unshaped, busy | 1.40 | 1.48 | 1.36 | 1.29 | 1.02 | - |
| 16000 Mbps | 1.23 | 1.51 | 1.32 | 1.24 | 0.99 | - |
| 8000 Mbps | 1.23 | 1.88 | 1.53 | 1.36 | 1.10 | - |
| 8000 Mbps, busy | 1.40 | 1.93 | 1.58 | 1.42 | 1.13 | - |
| 4000 Mbps | 1.23 | 2.71 | 1.95 | 1.59 | 1.30 | - |
| 2000 Mbps | 1.23 | 4.37 | 2.79 | 2.06 | 1.72 | - |
| 1000 Mbps | 1.23 | 7.68 | 4.47 | 2.99 | 2.55 | - |
| 100 Mbps | 1.22 | - | - | - | - | - |
| 10 Mbps | 1.24 | - | - | - | - | - |
| F1 (unshaped idle) | 0.457 | 0.457 | 0.456 | 0.426 | 0.352 | 0.466 |
| payload MB | 0.0 | 820.1 | 416.5 | 230.7 | 205.1 | 0.0 |

The L4 re-reads a document about twice as fast as the T4 (2.4 s against 4.7 s), but its link is slower (about 9.7
against 14.3 Gbps unshaped). So on the L4 the full cache never beats `doc_text`, even unshaped (2.45 against 2.43
s), while on the T4 it saves 1.2 s. The quantized caches still win on the L4's unshaped link.

The L40S re-reads in 1.23 s, 3.8x faster than the T4, and its link is the fastest (about 15.6 Gbps). Re-reading is
so cheap that the full cache loses at every link (1.45 s unshaped), `doc_kv_int4` only ties `doc_text` unshaped, and
only `doc_kv_topk` is faster, at 0.35 F1. With a busy receiver, `doc_text` slows to 1.40 s and int4 (1.29 s) is the
fastest method within the budget.

## Documents: the controller live

Each row compares the controller with the fastest method whose held-out F1 is within 5 points of the best method's,
measured on the same 74 held-out documents at the same link and load. That baseline is chosen afterwards, so it
knows what the controller can only estimate. The gap is the mean seconds per document, with its 95% bootstrap
interval. Source: `results/ext/live/live.csv`.

| pair | profile | link | receiver | picks (74 docs) | controller s | best fixed in budget | its s | vs it | gap s, 95% CI | F1: controller / it |
|---|---|---|---|---|---|---|---|---|---|---|
| T4 | own | unshaped | idle | doc_kv_int8:59 doc_kv:13 doc_text:2 | 3.52 | doc_kv_int8 | 3.44 | +2.5% | +0.09 (+0.03 to +0.18) | 0.448 / 0.449 |
| T4 | own | unshaped | busy | doc_kv_int8:52 doc_kv:22 | 4.74 | doc_kv_int8 | 4.73 | +0.1% | +0.00 (-0.04 to +0.06) | 0.448 / 0.449 |
| T4 | own | 4000 Mbps | idle | doc_kv_int8:71 doc_text:3 | 4.07 | doc_kv_int4 | 3.81 | +6.8% | +0.26 (+0.12 to +0.39) | 0.449 / 0.413 |
| T4 | own | 4000 Mbps | busy | doc_kv_int8:72 doc_text:2 | 5.41 | doc_kv_int4 | 5.27 | +2.8% | +0.15 (-0.12 to +0.40) | 0.449 / 0.413 |
| T4 | own | 2000 Mbps | idle | doc_text:57 doc_kv_int8:17 | 4.70 | doc_kv_int4 | 4.26 | +10.5% | +0.45 (+0.31 to +0.60) | 0.447 / 0.413 |
| T4 | own | 1000 Mbps | idle | doc_text:74 | 4.77 | doc_text | 4.73 | +1.0% | +0.05 (+0.03 to +0.07) | 0.443 / 0.443 |
| T4 | own | 100 Mbps | idle | doc_text:74 | 4.77 | doc_text | 4.75 | +0.4% | +0.02 (+0.01 to +0.03) | 0.443 / 0.443 |
| T4 | own | 10 Mbps | idle | doc_text:74 | 4.80 | doc_text | 4.77 | +0.7% | +0.03 (+0.02 to +0.05) | 0.443 / 0.443 |
| L4 | T4's | unshaped | idle | doc_kv_int8:56 doc_text:17 doc_kv:1 | 2.24 | doc_kv_int4 | 2.07 | +8.3% | +0.17 (+0.07 to +0.27) | 0.450 / 0.418 |
| L4 | T4's | unshaped | busy | doc_kv_int8:70 doc_kv:4 | 3.02 | doc_kv_int4 | 2.94 | +2.6% | +0.08 (-0.12 to +0.25) | 0.450 / 0.418 |
| L4 | T4's | 8000 Mbps | idle | doc_kv_int8:52 doc_text:22 | 2.32 | doc_kv_int4 | 2.11 | +9.5% | +0.20 (+0.10 to +0.29) | 0.450 / 0.418 |
| L4 | T4's | 4000 Mbps | idle | doc_text:52 doc_kv_int8:22 | 2.54 | doc_kv_int4 | 2.34 | +8.2% | +0.19 (+0.09 to +0.29) | 0.443 / 0.418 |
| L4 | T4's | 4000 Mbps | busy | doc_kv_int8:60 doc_text:14 | 3.55 | doc_kv_int4 | 3.22 | +10.3% | +0.33 (+0.14 to +0.51) | 0.450 / 0.418 |
| L4 | T4's | 2000 Mbps | idle | doc_text:74 | 2.46 | doc_text | 2.44 | +0.9% | +0.02 (+0.02 to +0.03) | 0.443 / 0.443 |
| L4 | T4's | 1000 Mbps | idle | doc_text:74 | 2.47 | doc_text | 2.43 | +1.5% | +0.04 (+0.03 to +0.05) | 0.443 / 0.443 |
| L4 | T4's | 100 Mbps | idle | doc_text:74 | 2.47 | doc_text | 2.47 | +0.0% | +0.00 (-0.01 to +0.01) | 0.443 / 0.443 |
| L4 | T4's | 10 Mbps | idle | doc_text:74 | 2.49 | doc_text | 2.49 | +0.1% | +0.00 (-0.01 to +0.02) | 0.443 / 0.443 |
| L4 | T4's, calibrated | unshaped | idle | doc_kv_int8:71 doc_text:3 | 2.21 | doc_kv_int4 | 2.07 | +6.6% | +0.14 (+0.03 to +0.23) | 0.451 / 0.418 |
| L4 | T4's, calibrated | unshaped | busy | doc_kv_int8:71 doc_text:3 | 3.06 | doc_kv_int4 | 2.94 | +3.9% | +0.11 (-0.09 to +0.30) | 0.451 / 0.418 |
| L4 | T4's, calibrated | 8000 Mbps | idle | doc_kv_int8:48 doc_text:26 | 2.32 | doc_kv_int4 | 2.11 | +9.5% | +0.20 (+0.10 to +0.29) | 0.450 / 0.418 |
| L4 | T4's, calibrated | 4000 Mbps | idle | doc_text:65 doc_kv_int8:9 | 2.51 | doc_kv_int4 | 2.34 | +7.2% | +0.17 (+0.06 to +0.27) | 0.443 / 0.418 |
| L4 | T4's, calibrated | 4000 Mbps | busy | doc_kv_int8:56 doc_text:18 | 3.55 | doc_kv_int4 | 3.22 | +10.2% | +0.33 (+0.14 to +0.50) | 0.451 / 0.418 |
| L4 | T4's, calibrated | 2000 Mbps | idle | doc_text:74 | 2.48 | doc_text | 2.44 | +1.7% | +0.04 (+0.03 to +0.05) | 0.443 / 0.443 |
| L4 | T4's, calibrated | 1000 Mbps | idle | doc_text:74 | 2.47 | doc_text | 2.43 | +1.6% | +0.04 (+0.03 to +0.05) | 0.443 / 0.443 |
| L4 | T4's, calibrated | 100 Mbps | idle | doc_text:74 | 2.49 | doc_text | 2.47 | +0.8% | +0.02 (+0.01 to +0.03) | 0.443 / 0.443 |
| L4 | T4's, calibrated | 10 Mbps | idle | doc_text:74 | 2.50 | doc_text | 2.49 | +0.5% | +0.01 (+0.00 to +0.03) | 0.443 / 0.443 |
| L40S | T4's | unshaped | idle | doc_text:52 doc_kv:12 doc_kv_int8:10 | 1.32 | doc_text | 1.23 | +6.8% | +0.08 (+0.03 to +0.16) | 0.443 / 0.443 |
| L40S | T4's | unshaped | busy | doc_text:48 doc_kv:18 doc_kv_int8:8 | 1.45 | doc_kv_int4 | 1.29 | +12.3% | +0.16 (+0.05 to +0.28) | 0.443 / 0.417 |
| L40S | T4's | 16000 Mbps | idle | doc_text:52 doc_kv:12 doc_kv_int8:10 | 1.27 | doc_text | 1.23 | +4.0% | +0.05 (+0.03 to +0.07) | 0.443 / 0.443 |
| L40S | T4's | 8000 Mbps | idle | doc_text:54 doc_kv_int8:20 | 1.31 | doc_text | 1.23 | +6.5% | +0.08 (+0.05 to +0.12) | 0.443 / 0.443 |
| L40S | T4's | 8000 Mbps | busy | doc_text:54 doc_kv_int8:20 | 1.46 | doc_text | 1.40 | +4.3% | +0.06 (+0.03 to +0.09) | 0.443 / 0.443 |
| L40S | T4's | 4000 Mbps | idle | doc_text:70 doc_kv_int8:4 | 1.28 | doc_text | 1.23 | +4.6% | +0.06 (+0.02 to +0.11) | 0.443 / 0.443 |
| L40S | T4's | 2000 Mbps | idle | doc_text:74 | 1.24 | doc_text | 1.23 | +1.0% | +0.01 (+0.01 to +0.02) | 0.443 / 0.443 |
| L40S | T4's | 1000 Mbps | idle | doc_text:74 | 1.23 | doc_text | 1.23 | +0.5% | +0.01 (-0.00 to +0.02) | 0.443 / 0.443 |
| L40S | T4's | 100 Mbps | idle | doc_text:74 | 1.23 | doc_text | 1.22 | +0.6% | +0.01 (+0.00 to +0.01) | 0.443 / 0.443 |
| L40S | T4's | 10 Mbps | idle | doc_text:74 | 1.25 | doc_text | 1.24 | +0.7% | +0.01 (+0.00 to +0.02) | 0.443 / 0.443 |
| L40S | T4's, calibrated | unshaped | idle | doc_kv_int8:38 doc_text:36 | 1.26 | doc_text | 1.23 | +2.4% | +0.03 (+0.01 to +0.05) | 0.446 / 0.443 |
| L40S | T4's, calibrated | unshaped | busy | doc_text:57 doc_kv_int8:17 | 1.40 | doc_kv_int4 | 1.29 | +8.6% | +0.11 (+0.01 to +0.21) | 0.444 / 0.417 |
| L40S | T4's, calibrated | 16000 Mbps | idle | doc_text:51 doc_kv_int8:23 | 1.27 | doc_text | 1.23 | +3.7% | +0.05 (+0.02 to +0.08) | 0.447 / 0.443 |
| L40S | T4's, calibrated | 8000 Mbps | idle | doc_text:74 | 1.24 | doc_text | 1.23 | +1.1% | +0.01 (+0.01 to +0.02) | 0.443 / 0.443 |
| L40S | T4's, calibrated | 8000 Mbps | busy | doc_text:73 doc_kv_int8:1 | 1.42 | doc_text | 1.40 | +1.5% | +0.02 (+0.01 to +0.04) | 0.443 / 0.443 |
| L40S | T4's, calibrated | 4000 Mbps | idle | doc_text:74 | 1.23 | doc_text | 1.23 | +0.6% | +0.01 (+0.00 to +0.01) | 0.443 / 0.443 |
| L40S | T4's, calibrated | 2000 Mbps | idle | doc_text:74 | 1.23 | doc_text | 1.23 | +0.6% | +0.01 (+0.00 to +0.01) | 0.443 / 0.443 |
| L40S | T4's, calibrated | 1000 Mbps | idle | doc_text:74 | 1.24 | doc_text | 1.23 | +1.6% | +0.02 (+0.01 to +0.03) | 0.443 / 0.443 |
| L40S | T4's, calibrated | 100 Mbps | idle | doc_text:74 | 1.23 | doc_text | 1.22 | +1.1% | +0.01 (+0.01 to +0.02) | 0.443 / 0.443 |
| L40S | T4's, calibrated | 10 Mbps | idle | doc_text:74 | 1.27 | doc_text | 1.24 | +2.3% | +0.03 (+0.02 to +0.04) | 0.443 / 0.443 |

The held-out F1 each baseline is chosen from (unshaped idle, the 74 held-out documents) is:

| pair | notes | doc_kv_int8 | doc_text | doc_kv | doc_kv_int4 | doc_kv_topk |
|---|---|---|---|---|---|---|
| T4 | 0.453 | 0.449 | 0.443 | 0.443 | 0.413 | 0.363 |
| L4 | 0.460 | 0.451 | 0.443 | 0.443 | 0.418 | 0.361 |
| L40S | 0.459 | 0.449 | 0.443 | 0.443 | 0.417 | 0.361 |

`doc_kv_int4` is 4.0 points below `notes` on the T4 and 4.2 on the L4 and L40S, so it is allowed. On the fit half it
is 6.6 points below `notes` (0.431 against 0.497), so the controller excludes it. The Qwen3-8B controller rows are in
the Qwen3-8B section.

## The changing schedule (documents)

The schedule has six 12-document segments, each with its own link and receiver load. The live controller and every
fixed method run on the same documents. The T4 runs its own profile; the L4 and L40S run the T4's, calibrated.
Source: `results/ext/live/dynamic.csv`.

| pair | controller s (picks) | doc_text | doc_kv | doc_kv_int8 | doc_kv_int4 | doc_kv_topk | notes | F1: controller / doc_text / int8 / topk |
|---|---|---|---|---|---|---|---|---|
| T4 | 4.72 (doc_text 30, doc_kv_int8 29, doc_kv 12, notes 1) | 5.67 | 7.39 | 5.58 | 4.93 | 3.73 | 7.25 | 0.445 / 0.440 / 0.447 / 0.356 |
| L4 | 2.74 (doc_text 50, doc_kv_int8 22) | 2.93 | 5.87 | 4.06 | 3.25 | 2.56 | 4.95 | 0.444 / 0.440 / 0.448 / 0.354 |
| L40S | 1.29 (doc_text 65, doc_kv_int8 7) | 1.29 | 2.98 | 2.07 | 1.68 | 1.36 | 3.99 | 0.441 / 0.440 / 0.446 / 0.355 |

The worst single segment for a fixed method is the slowest link with a busy receiver (500 Mbps on the T4 and L4,
1000 Mbps on the L40S). There `doc_kv` takes 13.7 s on the T4, 12.6 s on the L4 and 6.2 s on the L40S. The
controller takes 5.3 s, 2.6 s and 0.9 s, choosing `doc_text` on 11, 12 and 12 of the 12 documents. The per-segment
rows are in `analysis/live_summary.md`.

## GSM8K: every method (the compute pass)

This is each method on the same 100 held-out questions (odd items 101-299). For the T4, items 101-199 come from the
final run's pass and 201-299 from this run's. The e2e is measured on the same host with no network (the hand-off is
local); the controller's idle baselines replay these over each link's fitted model.

| pair | measure | text | kv_full | kv_int8 | kv_int4 | kv_topk | kv_latent_only | kv_drop_critic | kv_drop_planner | kv_drop_prompts |
|---|---|---|---|---|---|---|---|---|---|---|
| T4 | held-out accuracy | 0.87 | 0.76 | 0.78 | 0.58 | 0.85 | 0.85 | 0.91 | 0.88 | 0.88 |
| T4 | compute-pass e2e s | 74.0 | 25.9 | 26.1 | 27.8 | 32.3 | 37.2 | 21.7 | 26.8 | 39.8 |
| L4 | held-out accuracy | 0.92 | 0.76 | 0.76 | 0.55 | 0.84 | 0.87 | 0.84 | 0.86 | 0.87 |
| L4 | compute-pass e2e s | 58.4 | 18.2 | 21.8 | 20.4 | 22.5 | 27.8 | 17.9 | 22.9 | 28.6 |
| L40S | held-out accuracy | 0.90 | 0.77 | 0.73 | 0.63 | 0.88 | 0.86 | 0.87 | 0.79 | 0.88 |
| L40S | compute-pass e2e s | 55.1 | 18.6 | 19.7 | 19.2 | 22.3 | 27.0 | 15.3 | 19.3 | 29.3 |
| all | payload MB | 0.0 | 64.4 | 32.7 | 18.1 | 16.1 | 1.6 | 41.9 | 47.1 | 3.9 |

Across GPUs, the same method grades some of the same 100 questions differently. For the methods near the top of the
budget it is 2-9 questions; for the lossy caches (`kv_full`, `kv_int8`, `kv_int4`) and `kv_drop_planner` it is
6-33:

| method | T4 / L4 | T4 / L40S | L4 / L40S |
|---|---|---|---|
| `text` | 5 (0 / 5) | 3 (0 / 3) | 2 (2 / 0) |
| `kv_drop_critic` | 9 (8 / 1) | 8 (6 / 2) | 5 (1 / 4) |
| `kv_latent_only` | 6 (2 / 4) | 7 (3 / 4) | 5 (3 / 2) |
| `kv_drop_prompts` | 7 (4 / 3) | 2 (1 / 1) | 5 (2 / 3) |
| `kv_topk` | 7 (4 / 3) | 5 (1 / 4) | 6 (1 / 5) |
| `kv_drop_planner` | 6 (4 / 2) | 17 (13 / 4) | 13 (10 / 3) |
| `kv_full` | 18 (9 / 9) | 17 (8 / 9) | 17 (8 / 9) |
| `kv_int8` | 18 (10 / 8) | 25 (15 / 10) | 21 (12 / 9) |
| `kv_int4` | 27 (15 / 12) | 33 (14 / 19) | 32 (12 / 20) |

Each cell: questions graded differently (right only on the first GPU / right only on the second). The answer text
is rarely identical across GPUs (0-18 of 100 per method and pair). Same model, same seed and prompts, but different
GPU numerics change long sampled generations, and the more the cache is compressed, the more the answers move.

## GSM8K: the controller live

The 100 held-out questions run at each link; with a busy receiver, 40 of them. Idle rows compare the controller's
picks replayed over the bandwidth pass's link model (like for like with the baseline), with the live mean in
parentheses. Busy rows are live against the fixed methods run live next to the stressor; only the methods within the
budget were run there. The L4 and L40S run the T4's profile, as is (one link) and calibrated. Source:
`results/ext/live/live.csv`.

| pair | profile | link | receiver | n | picks | controller s (live) | best fixed in budget | its s | vs it | gap s, 95% CI | accuracy: controller / it |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T4 | own | unshaped | idle | 100 | kv_drop_critic:100 | 21.76 (20.82) | kv_drop_critic | 21.76 | +0.0% | +0.00 (+0.00 to +0.00) | 0.910 / 0.910 |
| T4 | own | unshaped | busy | 40 | kv_drop_critic:40 | 32.66 (live) | kv_drop_critic | 32.68 | -0.0% | -0.01 (-0.03 to +0.01) | 0.900 / 0.900 |
| T4 | own | 1000 Mbps | idle | 100 | kv_drop_critic:100 | 22.03 (21.08) | kv_drop_critic | 22.03 | +0.0% | +0.00 (+0.00 to +0.00) | 0.910 / 0.910 |
| T4 | own | 100 Mbps | idle | 100 | kv_drop_critic:100 | 25.08 (24.16) | kv_drop_critic | 25.08 | +0.0% | +0.00 (+0.00 to +0.00) | 0.910 / 0.910 |
| T4 | own | 10 Mbps | idle | 100 | kv_drop_prompts:76 kv_topk:24 | 44.01 (42.45) | kv_drop_prompts | 42.91 | +2.6% | +1.10 (-1.38 to +3.23) | 0.870 / 0.880 |
| L4 | T4's | 1000 Mbps | idle | 100 | kv_drop_critic:100 | 18.24 (18.30) | kv_latent_only | 27.78 | -34.3% | -9.53 (-12.09 to -6.67) | 0.840 / 0.870 |
| L4 | T4's, calibrated | unshaped | idle | 100 | kv_drop_critic:100 | 17.97 (17.97) | kv_latent_only | 27.77 | -35.3% | -9.79 (-12.35 to -6.92) | 0.840 / 0.870 |
| L4 | T4's, calibrated | unshaped | busy | 40 | kv_drop_critic:40 | 32.13 (live) | kv_drop_prompts | 48.52 | -33.8% | -16.38 (-25.28 to -9.02) | 0.850 / 0.850 |
| L4 | T4's, calibrated | 1000 Mbps | idle | 100 | kv_drop_critic:100 | 18.24 (18.25) | kv_latent_only | 27.78 | -34.3% | -9.53 (-12.09 to -6.67) | 0.840 / 0.870 |
| L4 | T4's, calibrated | 100 Mbps | idle | 100 | kv_drop_critic:100 | 21.29 (21.26) | kv_latent_only | 27.89 | -23.7% | -6.61 (-9.18 to -3.77) | 0.840 / 0.870 |
| L4 | T4's, calibrated | 10 Mbps | idle | 100 | kv_drop_prompts:100 | 31.72 (31.60) | kv_latent_only | 29.06 | +9.2% | +2.66 (-0.13 to +5.92) | 0.870 / 0.870 |
| L40S | T4's | 1000 Mbps | idle | 100 | kv_drop_critic:100 | 15.68 (15.66) | kv_drop_critic | 15.68 | +0.0% | +0.00 (+0.00 to +0.00) | 0.870 / 0.870 |
| L40S | T4's, calibrated | unshaped | idle | 100 | kv_drop_critic:100 | 15.38 (15.10) | kv_drop_critic | 15.38 | +0.0% | +0.00 (+0.00 to +0.00) | 0.870 / 0.870 |
| L40S | T4's, calibrated | unshaped | busy | 40 | kv_drop_critic:40 | 18.53 (live) | kv_drop_critic | 18.85 | -1.7% | -0.32 (-0.42 to -0.24) | 0.875 / 0.875 |
| L40S | T4's, calibrated | 1000 Mbps | idle | 100 | kv_drop_critic:100 | 15.68 (15.38) | kv_drop_critic | 15.68 | +0.0% | +0.00 (+0.00 to +0.00) | 0.870 / 0.870 |
| L40S | T4's, calibrated | 100 Mbps | idle | 100 | kv_drop_critic:100 | 18.72 (18.35) | kv_drop_critic | 18.72 | +0.0% | +0.00 (+0.00 to +0.00) | 0.870 / 0.870 |
| L40S | T4's, calibrated | 10 Mbps | idle | 100 | kv_latent_only:100 | 28.28 (27.59) | kv_latent_only | 28.28 | +0.0% | +0.00 (+0.00 to +0.00) | 0.860 / 0.860 |

Not every method in the budget was run busy, so the busy baselines leave some out:
- T4: `text` and `kv_drop_planner`, of four in the budget;
- L4 and L40S: `text`.

None of these could have been the baseline: in the compute pass each is slower than the method that is the baseline
(`text` takes 55-74 s against 15-22 s; `kv_drop_planner` 26.8 against 21.7 s on the T4).

On the L4, `kv_drop_critic` is outside the budget measured on the L4. The controller matches its baseline's accuracy
in two L4 GSM8K comparisons:
- busy: 0.85 / 0.85 against `kv_drop_prompts`, at -33.8%;
- 10 Mbps: 0.87 / 0.87, where it picks `kv_drop_prompts` and is +9.2%.

## Live against the simulator

`kvnet.dynsim` runs the full controller on the same items in the same order, at the goodput each run's transfers
delivered, with the GPU's measured receiver slowdown and the profile the run used. Source:
`results/ext/live/sim_agreement.csv`.

| what | live / sim | picks that agree |
|---|---|---|
| T4 documents, 8 conditions | -0.0% to +3.4% | 92-100% |
| L4 documents, 18 conditions (T4's profile, as is and calibrated: 9 each) | +0.1% to +6.7% | 73-100% (lowest: 8000 Mbps calibrated 73%, 4000 Mbps as is 78%) |
| L40S documents, 20 conditions (T4's profile, as is and calibrated: 10 each) | -0.7% to +5.5% | 36-100% (lowest: unshaped busy, calibrated 36% and as is 81%) |
| L40S 8B documents, 7 conditions (own profile) | +0.8% to +3.7% | 93-100% |
| T4 GSM8K idle, 4 links | -3.6% to -2.5% | 96-100% |
| L4 GSM8K idle, 5 runs | -0.4% to +0.3% | 100% |
| L40S GSM8K idle, 5 runs | -2.4% to -0.2% | 100% |
| GSM8K busy | T4 -29.2%, L4 -13.0%, L40S -4.7% | 100% |

In every condition both live and the simulator name the same best fixed method. The busy GSM8K runs finish faster
than simulated: the receiver slowdown measured on documents (1.7-2.0x for re-prefill and answering on the T4 and L4)
overstates what the stressor does to GSM8K's long answer generation. The L40S's measured slowdown is smaller (1.59x
and 1.06x), and so is its gap. The L40S's unshaped busy documents agree on only 36% (calibrated) of picks because
`doc_text`, `doc_kv_int8` and `doc_kv_int4` are within about 0.1 s of each other there, so small timing differences
flip the choice; the mean still agrees within 5.5%.

## Calibration: the T4's profile on the L4 and L40S, as is and self-calibrated

On documents, against the best fixed method:

| link, receiver | L4: T4's as is | L4: calibrated | L40S: T4's as is | L40S: calibrated |
|---|---|---|---|---|
| unshaped, idle | +8.3% | +6.6% | +6.8% | +2.4% |
| unshaped, busy | +2.6% | +3.9% | +12.3% | +8.6% |
| 16000 Mbps | - | - | +4.0% | +3.7% |
| 8000 Mbps | +9.5% | +9.5% | +6.5% | +1.1% |
| 8000 Mbps, busy | - | - | +4.3% | +1.5% |
| 4000 Mbps | +8.2% | +7.2% | +4.6% | +0.6% |
| 4000 Mbps, busy | +10.3% | +10.2% | - | - |
| 2000 Mbps | +0.9% | +1.7% | +1.0% | +0.6% |
| 1000 / 100 / 10 Mbps | +1.5 / +0.0 / +0.1% | +1.6 / +0.8 / +0.5% | +0.5 / +0.6 / +0.7% | +1.6 / +1.1 / +2.3% |

On GSM8K the only paired condition is 1000 Mbps, where both give the same picks on each GPU (L4 -34.3%, L40S +0.0%).

The calibration runs once per session and task, at the first controller run, and is reused after:

| pair | task | items | rows | took (s) | factors: sender generation / re-prefill / answering |
|---|---|---|---|---|---|
| L4 | documents | 8, 111 | 8 | 26 | 0.47 / 0.46 / 0.75-0.79 |
| L4 | GSM8K | 102, 104 | 12 | 650 | 0.68-0.77 / - / 0.78 |
| L40S | documents | 8, 111 | 8 | 22 | 0.13 / 0.12 / 0.69-0.75 |
| L40S | GSM8K | 102, 104 | 12 | 841 | 0.60-0.73 / - / 0.72-0.73 |

So on documents the L4 computes about 2x faster than the T4 and the L40S about 7-8x faster for sender generation and
re-prefill. Both answer only 20-30% faster, and GSM8K's long generations take 23-40% less time. The larger the
difference, the more the T4's profile misjudges re-reading against sending a cache, and the more calibration helps:
little on the L4, up to 5.4 points at the L40S's fast idle links (8000 Mbps: +6.5% to +1.1%).

One factor is an artifact, on both GPUs: `doc_kv` encode = 26.2x (L4) and 26.1x (L40S). The calibration uses items
8 and 111. Item 111's `doc_kv` encode took 0.580 s on the L4 and 0.578 s on the L40S, against about 1 ms for the
same document in the fixed runs; the warm-up row, item 0, took 0.15 s. Occasional encodes are slow: in the fixed
runs, 4 of 149 `doc_kv` encodes took 0.12-1.30 s (items 0-2 and 7, the same items on all three GPUs) and the rest
about 1 ms. The T4 profile predicts a flat 0.011 s, and (0.0015 + 0.578) / 2 against 0.011 is about 26. So the
calibrated profile overestimates `doc_kv`'s encode by about 0.3 s, which pushes it toward `doc_kv_int8`. The effect
is small (`doc_kv` was picked on at most 18 of 74 documents uncalibrated), but the calibration should take the median
of warm rows. The code was left unchanged so all three pairs ran the same code.

## The simulation grid over the ext document setups

`results/ext/sim_ext/` has six setups: T4 MultiFieldQA, T4 HotpotQA, L4 MultiFieldQA, L4 8B MultiFieldQA, L40S
MultiFieldQA and L40S 8B MultiFieldQA. Each has 20 random changing schedules plus the first, and 10 per sensitivity
variant. Full tables are in `analysis/sim_ext_summary.md`. At the 5-point budget, own profile:

**Against the best method the controller's own profile allows** (what choosing per message adds):

| | T4 MFQA | T4 HotpotQA | L4 MFQA | L4 8B | L40S MFQA | L40S 8B |
|---|---|---|---|---|---|---|
| fixed links | +0.9% | +0.3% | +0.7% | +0.4% | +0.6% | +0.8% |
| changing schedules | -2.6% | +0.3% | -3.5% | +0.2% | +0.5% | -4.1% |

**Against the best method in hindsight,** the results depend on whether the fit and held-out halves agree on which
methods are in the budget:

| setup | vs best in hindsight (fixed links) | why |
|---|---|---|
| T4 MFQA | +5.4% | fit and held-out halves mostly agree |
| L4 MFQA | +0.7% | fit and held-out halves mostly agree |
| L40S MFQA | +0.6% | fit and held-out halves mostly agree |
| T4 HotpotQA | +98% | the fit half allows only `notes` (fit F1 well above the rest), the slowest method; held-out, `doc_text`, `doc_kv` and `doc_kv_int8` are within 5 points |
| L4 8B, at 0 and 2 points | -37% and -41% | quality drops 3.1 and 2.3 points |
| L40S 8B, at 0 and 2 points | -50% and -52% | quality drops 3.8 and 3.7 points |

**Ablations at 5 points (changing schedules), cost against the controller told the true link and load:**

| setup | full | no online link estimate | static | length-blind | other ablations |
|---|---|---|---|---|---|
| T4 MFQA | +1.1% | +8.6% | +11.1% | +7.1% | +1.1% to +2.0% |
| L4 MFQA | +1.3% | +12.4% | +11.7% | +7.1% | +1.3% to +2.9% (no load estimate: +2.9%) |
| L40S MFQA | +1.5% | +19.7% | +17.2% | +4.8% | +0.7% to +2.5% |
| L40S 8B | +1.2% | +9.7% | +9.5% | +6.2% | +1.2% to +2.8% |

"Other ablations" are no jump reset, no re-probing, no load estimate and no sender estimate. On every GPU, losing the
online link estimate or adapting at all (static) costs the most (+8.6% to +19.7%), then ignoring document length
(+4.8% to +7.1%).

**Sensitivity at 5 points:** the result is robust to:
- RTT 50 ms;
- segment length;
- link noise up to 0.3;
- the receiver's load.

At noise 0.5, the controller's lead over the best allowed method shrinks: on the T4 from -1.9% to -0.4%, on the L4
from -4.0% to -2.3%, and on the L40S 8B from -6.2% to -4.5%. The L40S MFQA stays at +0.3% to +0.5%; segments of 5-10
messages raise it to +2.0%.

**Self-calibration, simulated (changing schedules):**

| setup | budget | T4's as is | calibrated | calibrated, paying for it | own profile | calibration (s) | saved over a schedule (s) |
|---|---|---|---|---|---|---|---|
| L4 MFQA | 2 points | 3.233 | 3.264 | 3.359 | 2.789 | 13.7 | -4.4 |
| L4 MFQA | 5 points | 2.806 | 2.799 | 2.950 | 2.658 | 21.7 | 1.0 |
| L4 MFQA | 10 points | 2.670 | 2.673 | 2.844 | 2.658 | 24.6 | -0.4 |
| L40S MFQA | 2 points | 2.196 | 2.232 | 2.313 | 1.303 | 11.6 | -5.3 |
| L40S MFQA | 5 points | 1.328 | 1.307 | 1.437 | 1.298 | 18.7 | 3.0 |
| L40S MFQA | 10 points | 1.331 | 1.334 | 1.481 | 1.298 | 21.3 | -0.4 |

Seconds per message. The simulator's calibration saves at most 3 s over a schedule and costs 12-25 s, so in the grid
it does not pay for itself (the fixed-link tables in `analysis/sim_ext_summary.md` include that cost, which is why
"T4's, calibrated" is +7% to +28% over the best allowed method there). Live, calibration is paid once per session
and reused, and the tables above leave it out. With the GPU's own profile (not available live for 1.7B), the
controller would be 0-14% faster than with the T4's on the L4, and 2-3% (5 and 10 points) to 41% (2 points) on the
L40S.

## Qwen3-8B on the L4 and L40S

The 8B model fit in the L4's 24 GB and the L40S's 46 GB: no document ran out of memory. The L4 host has about
4.5 GB of free RAM, which stops the hand-off benchmark at 8192 tokens (`bench_ext8b`); 16384 would need about
10.9 GB. Every method at unshaped, idle (148 documents):

| method | L4 e2e s | L4 F1 | L4 transfer s | L40S e2e s | L40S F1 | L40S transfer s |
|---|---|---|---|---|---|---|
| doc_text | 7.37 | 0.529 | 0.00 | 2.48 | 0.526 | 0.00 |
| doc_kv | 5.74 | 0.529 | 1.05 | 2.37 | 0.526 | 0.47 |
| doc_kv_int8 | 5.41 | 0.531 | 0.44 | 2.07 | 0.527 | 0.23 |
| doc_kv_int4 | 5.06 | 0.520 | 0.25 | 1.88 | 0.522 | 0.13 |
| doc_kv_topk | 4.64 | 0.435 | 0.22 | 1.85 | 0.433 | 0.11 |
| notes | 11.91 | 0.520 | 0.00 | 5.33 | 0.522 | 0.00 |

The 8-stream striped transfers delivered 8.8-9.8 Gbps unshaped on the L4 and 19.3-19.4 on the L40S (each link's
limit), and 99% of each shaped rate.

The cache (`doc_kv`) against re-reading (`doc_text`), as the mean e2e difference per document with its 95% interval
(below 0: the cache is faster), and the share of documents where the cache is faster:

| pair | link | 0-2k tokens | 2-4k | 4-8k | 8k+ |
|---|---|---|---|---|---|
| L4 | unshaped | -0.33 s (100%) | -0.67 s (100%) | -1.44 s (100%) | -2.43 s (98%) |
| L4 | 4000 Mbps | -0.03 s (100%) | -0.10 s (93%) | -0.41 s (96%) | -0.93 s (97%) |
| L4 | 2000 Mbps | +0.45 s (0%) | +0.80 s (0%) | +1.46 s (0%) | +2.23 s (0%) |
| L4 | 1000 Mbps | +1.41 s (0%) | +2.65 s (0%) | +5.19 s (0%) | +8.59 s (0%) |
| L40S | unshaped | -0.01 s (50%) | +0.00 s (70%) | -0.10 s (98%) | -0.19 s (97%) |
| L40S | 16000 Mbps | +0.03 s (0%) | +0.10 s (13%) | +0.06 s (79%) | -0.00 s (97%) |
| L40S | 8000 Mbps | +0.15 s (0%) | +0.29 s (0%) | +0.47 s (0%) | +0.72 s (0%) |
| L40S | 4000 Mbps | +0.38 s (0%) | +0.75 s (0%) | +1.41 s (0%) | +2.28 s (0%) |
| L40S | 2000 Mbps | +0.86 s (0%) | +1.67 s (0%) | +3.25 s (0%) | +5.44 s (0%) |

For the 8B on the L4, the cache wins at 4 Gbps and above and loses at 2 Gbps and below, more so the longer the
document. On the L40S, re-reading is 3x faster, so the full cache needs more than 16 Gbps to break even.

**The 8B controller on the L40S** (its own 8B profile, fit on the L40S; held-out F1: `notes` 0.521, int4 0.500,
int8 0.486, `doc_text` and `doc_kv` 0.484, topk 0.405):

| link | picks (74 docs) | controller s | best fixed in budget | its s | vs it | gap s, 95% CI | F1: controller / it |
|---|---|---|---|---|---|---|---|
| unshaped | doc_kv_int4:71 doc_text:3 | 2.01 | doc_kv_int4 | 1.93 | +4.6% | +0.09 (+0.05 to +0.14) | 0.500 / 0.500 |
| 16000 Mbps | doc_kv_int4:71 doc_text:3 | 2.00 | doc_kv_int4 | 1.95 | +2.7% | +0.05 (+0.03 to +0.09) | 0.500 / 0.500 |
| 8000 Mbps | doc_kv_int4:70 doc_text:4 | 2.15 | doc_kv_int4 | 2.09 | +2.9% | +0.06 (+0.03 to +0.10) | 0.498 / 0.500 |
| 4000 Mbps | doc_kv_int4:62 doc_text:12 | 2.45 | doc_kv_int4 | 2.40 | +2.1% | +0.05 (+0.03 to +0.07) | 0.499 / 0.500 |
| 2000 Mbps | doc_text:74 | 2.60 | doc_text | 2.56 | +1.5% | +0.04 (+0.03 to +0.05) | 0.484 / 0.484 |
| 100 Mbps | doc_text:74 | 2.61 | doc_text | 2.59 | +1.0% | +0.03 (+0.02 to +0.03) | 0.484 / 0.484 |
| 10 Mbps | doc_text:74 | 2.65 | doc_text | 2.62 | +1.0% | +0.03 (+0.01 to +0.04) | 0.484 / 0.484 |

With a profile from its own GPU and both halves agreeing on int4, the controller picks the right method nearly
every time, and its gap is the few documents it sends as text plus its own overhead.

**Pipelined against striped hand-offs** (L40S, 8B, unshaped idle, the same 74 documents; `PIPELINE=off` for
striped):

| method | transfer s: striped / pipelined | e2e s: striped / pipelined | pipelined vs striped |
|---|---|---|---|
| doc_kv | 0.47 / 0.50 | 2.46 / 2.37 | -4.0% (paired -0.10 s, 95% CI -0.16 to -0.02; faster on 71 of 74) |
| doc_text | 0.00 / 0.00 | 2.57 / 2.58 | +0.2% (no cache to send: the control) |

## HotpotQA (T4 only, fixed, unshaped idle, 250 documents)

| method | e2e s | F1 | payload MB |
|---|---|---|---|
| doc_text | 5.07 | 0.456 | 0.0 |
| doc_kv | 3.42 | 0.456 | 1009.1 |
| doc_kv_int8 | 3.37 | 0.458 | 512.4 |
| doc_kv_int4 | 3.26 | 0.368 | 283.8 |
| doc_kv_topk | 2.84 | 0.400 | 252.3 |
| notes | 8.43 | 0.504 | 0.0 |

`notes` is the most accurate method on HotpotQA (+4.8 points over `doc_text`) and the slowest. With a 5-point budget
measured on a fit half where its lead is larger, only `notes` is allowed: hence the simulator's +98% above.

## Caveats

1. **The L4 GSM8K "speed-up" uses a method just outside the L4's measured budget.** See the GSM8K headline. The
   L40S does not reproduce it: there `kv_drop_critic` is within the budget and the controller ties the best method.
   The GPUs disagree on 2-9 of 100 questions for the methods near the budget's edge, about the size of the L4's
   8-point gap, and the T4 / L4 sign test is borderline (p ≈ 0.04).
2. **The budget is applied to 74 fit documents or 100 questions,** and the fit and held-out halves disagree on
   methods near the 5-point edge (`doc_kv_int4` on MultiFieldQA, everything but `notes` on HotpotQA). Most of the
   T4's and L4's document gap against the hindsight baseline comes from this, not from timing estimates.
3. **On the L40S, the T4's profile misjudges re-reading,** which costs up to 6.8% idle and 12.3% busy at fast
   links. Calibration recovers most of it live; the L40S's own 1.7B profile was not fitted in this run.
4. **The calibration's `doc_kv` encode factor (26.2 on the L4, 26.1 on the L40S) is a cold-start artifact;** its
   effect is small.
5. **The busy GSM8K baselines did not measure every method in the budget** (`text` everywhere, and
   `kv_drop_planner` on the T4). Each is slower than the chosen baseline in the compute pass, so it is unlikely to
   change it.
6. **Pick agreement with the simulator is low (36%) on the L40S's unshaped busy documents,** where three methods are
   within about 0.1 s; the mean still agrees within 5.5%.
7. **The manifests' `uncommitted_changes: true`** comes from the sync leaving out the PDFs, not from code changes.

## Files

| path | what |
|---|---|
| `results/ext_raw/{a,b}/` | the T4 pull (78 files), add only |
| `results/ext_raw_l4/{a,b}/` | the L4 pull (113 files), add only |
| `results/ext_raw_l40s/{a,b}/` | the L40S pull (121 files), add only |
| `results/ext/live/` | `kvnet.analyze.ext` over the three pairs: `summary.md` and 8 CSVs |
| `results/ext/sim_ext/` | `kvnet.simgrid --ext` over the six ext setups (23,388 rows) |
| `results/ext/verify.txt` | `kvnet.verify` over the three pulls |
| `final_results/ext/ext_run_all_pairs/` | fig12-fig19 and their data, drawn from the three pairs (2026-12-12) |
| `final_results/ext/analysis/` | copies of the three above (`live_summary.md`, `sim_ext_summary.md`, `verify.txt`), the cross-check script and its output |

To reproduce:

```
RESTORE=0 scripts/analyze_ext.sh
python3 -I final_results/ext/analysis/crosscheck.py > final_results/ext/analysis/crosscheck.md
```

`RESTORE=0` was used because the profiles the sessions fit are read from the pulls' `a/` folders; `profiles/` was not
touched.

**Figures.** `ext_run_all_pairs/figures/` (fig12-fig19) is drawn from these outputs, all three pairs:
`uv run python final_results/ext/make_figures.py --out final_results/ext/ext_run_all_pairs`. The older
`figures/` (fig13-fig15, fig17, drawn 2026-12-08 before the ext run, from the final run's simulation only) is kept
as it was.
