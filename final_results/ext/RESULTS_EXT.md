# RESULTS_EXT.md: the ext run (interim: T4 and L4)

**Status (2026-12-10).** The T4 and L4 pairs are done, and every number below comes from them. The L40S pair has not
started yet: AWS has had no g6e.xlarge capacity in us-east-1b since 2026-12-10 11:55 UTC, and the coordinator retries
every 10 minutes. This file is updated once the L40S is pulled. Until then:
- the L40S rows are missing;
- striped against pipelined 8B hand-offs (L40S only) is missing;
- the calibration results cover the L4 only.

| pair | instances | session | ran (UTC) | code | pull |
|---|---|---|---|---|---|
| T4 | g4dn.xlarge x2 | `ext_t4` | 2026-12-09 03:00 - 18:07 | main c4df91a | `results/ext_raw/` (78 files) |
| L4 | g6.xlarge x2 | `ext_l4` | 2026-12-09 18:18 - 2026-12-10 11:55 | main c4df91a | `results/ext_raw_l4/` (113 files) |

Model: Qwen3-1.7B everywhere, plus Qwen3-8B on the L4 (it fit, so no 8B step was skipped). Controller budget:
`acc_tol` 0.05, i.e. 5 points of F1 or accuracy.

## How these numbers were checked

1. **`kvnet.verify`** over both pulls: 0 problems, 2 warnings (`analysis/verify.txt`). Every planned file is there,
   complete and from the right model. Both warnings are the known `uncommitted_changes: true` in the session
   manifests: `scripts/aws.sh sync` leaves out the tracked PDFs, so the hosts' checkouts look dirty. The code that ran
   is exactly c4df91a.
2. **An independent recomputation** (`analysis/crosscheck.py`, plain Python, no `kvnet` import) re-derives the
   headline numbers from the raw JSONL and compares them with `results/ext/live/*.csv`. 52 of 52 checks pass
   (`analysis/crosscheck.md`). It checks:
   - every row's GPU and model;
   - no duplicate rows;
   - every controller row ran the method it chose;
   - each document and GSM8K controller run's mean time, quality and picks;
   - the allowed set and the best fixed baseline;
   - the changing schedule;
   - the drift check.
3. **The netem fix (PR #72) holds.** Busy unshaped document links now deliver what idle ones do:

   | pair | idle | busy |
   |---|---|---|
   | T4 | 14.3 Gbps | 12.0 Gbps |
   | L4 | 9.7 Gbps | 9.6 Gbps |

   These are medians over transfers of 1 MB and up (crosscheck section 4). In the final run, the busy runs were
   capped at 2-4 Gbps.
4. **The T4 drift check:** 50 of 50 GSM8K rows (10 questions x 5 methods) are graded the same as in the final run
   (2026-11-30), with compute 0.95-0.96x then.

## Headlines

- **Documents: the controller is within 0-2% of the best single method where `doc_text` is the right call (links of
  1000 Mbps and below), but it never beats the best fixed method.** It is 6.6-10.5% slower at 2000-8000 Mbps and on
  the L4's unshaped link. There the fastest method within the budget on the held-out documents is `doc_kv_int4`. The
  controller's profile, fit on the other half of the documents, puts int4 just outside the 5-point budget (fit F1:
  0.431 against `notes` 0.497), so it never picks it. It uses `doc_kv_int8` or `doc_text` instead, and gets higher
  F1 than the baseline (0.449 against 0.413 on the T4 at 4000 Mbps). So the gap is the two halves of the documents
  disagreeing about int4's quality, not a timing error. The simulator agrees: against the best method its own profile
  allows, the controller is within +0.7-0.9% (sim grid, MultiFieldQA, own profile, fixed links, 5 points).
- **The changing schedule is where per-message choice pays off.** The schedule has six 12-document segments with a
  different link or receiver load each. Over the 72 documents:

  | pair | controller | `doc_text` | `doc_kv_int8` | `doc_kv` |
  |---|---|---|---|---|
  | T4 | 4.72 s | 5.67 s | 5.58 s | 7.39 s |
  | L4 | 2.74 s | 2.93 s | 4.06 s | 5.87 s |

  On the T4 it is 15-17% faster than every method that keeps full quality (`doc_text`, `doc_kv_int8`; `doc_kv` and
  `notes` are slower still), and on the L4 6.5% faster than the best of them (`doc_text`). Its F1 matches theirs: 0.445 on the T4 and 0.444 on the L4, against 0.440-0.448. Only
  `doc_kv_topk` is faster (3.73 / 2.56 s), at 0.36 F1.
- **GSM8K on the T4: the controller ties the best method at every link.** It picks `kv_drop_critic` on 100 of 100
  questions at unshaped, 1000 and 100 Mbps, and that is the best method within the budget (+0.0%). At 10 Mbps it
  mixes `kv_drop_prompts` and `kv_topk` and is +2.6% (95% CI of the gap -1.4 to +3.2 s, so not significant). With a
  busy receiver: -0.0%.
- **GSM8K on the L4: -24% to -35% against the best method in the budget, but read it with care.** The L4 runs the
  T4's profile, in which `kv_drop_critic` is the most accurate method (0.91 on the T4's held-out questions). On the
  L4, the same 100 questions score:

  | method | L4 accuracy |
  |---|---|
  | `text` | 0.92 |
  | `kv_latent_only` | 0.87 |
  | `kv_drop_prompts` | 0.87 |
  | `kv_drop_critic` | 0.84 |

  That puts `kv_drop_critic` 8 points behind `text`, outside the 5-point budget. So the baseline is the slower
  `kv_latent_only`, and the controller's speed-up comes from a method the L4's own measurement would not allow
  (accuracy 0.84 against 0.87). The two GPUs grade 5-9 of the 100 questions differently for the same method. The
  generations differ, which is expected from different GPU numerics. Whether the L4 really scores `kv_drop_critic`
  lower is borderline:
  - `kv_drop_critic`: 8 of its 9 disagreements favor the T4 (two-sided sign test p ≈ 0.04);
  - `text`: 5 of 5 favor the L4 (p ≈ 0.06);
  - on 100 questions, each accuracy has a standard error of about 3.5 points.

  The comparison sits on the edge of the budget either way.
  At 10 Mbps the controller is +9.2% (CI -0.1 to +5.9 s).
- **Live matches the simulator.** For documents and idle GSM8K, the measured mean is within -3.6% to +6.7% of the
  simulated one, and 73-100% of the picks agree. The exception is busy GSM8K: the simulator predicts 13% (L4) and 29%
  (T4) slower than measured, so its busy-receiver model is pessimistic for long GSM8K answers.
- **Self-calibration on the L4 changes little.** Against the T4's profile as is, it was 1.7 points better on the
  unshaped idle link and 1.0 at 4000 Mbps, and up to 1.3 points worse elsewhere. The simulator says the same: over a changing schedule it
  saves -4 to +1 s and costs 14-25 s.
- **Qwen3-8B on the L4: the cache beats re-reading only on fast links.** On the unshaped link `doc_kv` is faster than
  `doc_text` for 98-100% of documents (by 0.3 s at under 2k tokens, 2.4 s at over 8k). At 4000 Mbps it is barely
  faster, and at 2000 Mbps and below it is slower for every document. `doc_kv_int8` keeps full F1 (0.531 against
  0.529 for `doc_text`).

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

The L4 re-reads a document about twice as fast as the T4 (2.4 s against 4.7 s), but its link is slower (about 9.7
against 14.3 Gbps unshaped). So on the L4 the full cache never beats `doc_text`, even unshaped (2.45 against 2.43
s), while on the T4 it saves 1.2 s. The quantized caches still win on the L4's unshaped link.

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

The held-out F1 each baseline is chosen from (unshaped idle, the 74 held-out documents) is:

| pair | notes | doc_kv_int8 | doc_text | doc_kv | doc_kv_int4 | doc_kv_topk |
|---|---|---|---|---|---|---|
| T4 | 0.453 | 0.449 | 0.443 | 0.443 | 0.413 | 0.363 |
| L4 | 0.460 | 0.451 | 0.443 | 0.443 | 0.418 | 0.361 |

`doc_kv_int4` is 4.0 points below `notes` on the T4 and 4.2 on the L4, so it is allowed. On the fit half it is 6.6
points below `notes` (0.431 against 0.497), so the controller excludes it.

## The changing schedule (documents)

The schedule has six 12-document segments, each with its own link and receiver load. The live controller and every
fixed method run on the same documents. Source: `results/ext/live/dynamic.csv`.

| pair | controller s (picks) | doc_text | doc_kv | doc_kv_int8 | doc_kv_int4 | doc_kv_topk | notes | F1: controller / doc_text / int8 / topk |
|---|---|---|---|---|---|---|---|---|
| T4 | 4.72 (doc_text 30, doc_kv_int8 29, doc_kv 12, notes 1) | 5.67 | 7.39 | 5.58 | 4.93 | 3.73 | 7.25 | 0.445 / 0.440 / 0.447 / 0.356 |
| L4 | 2.74 (doc_text 50, doc_kv_int8 22) | 2.93 | 5.87 | 4.06 | 3.25 | 2.56 | 4.95 | 0.444 / 0.440 / 0.448 / 0.354 |

The worst single segment for a fixed method is 500 Mbps with a busy receiver. There `doc_kv` takes 13.7 s on the T4
and 12.6 s on the L4. The controller takes 5.3 s and 2.6 s, choosing `doc_text` on 11 and 12 of the 12 documents.
The per-segment rows are in `analysis/live_summary.md`.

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
| both | payload MB | 0.0 | 64.4 | 32.7 | 18.1 | 16.1 | 1.6 | 41.9 | 47.1 | 3.9 |

Across the two GPUs, each method answers 5-9 of the same 100 questions differently:

| method | graded differently | right only on the T4 | right only on the L4 |
|---|---|---|---|
| `text` | 5 | 0 | 5 |
| `kv_drop_critic` | 9 | 8 | 1 |
| `kv_latent_only` | 6 | 2 | 4 |
| `kv_drop_prompts` | 7 | 4 | 3 |

The answer text is almost never identical across the GPUs (0-7 of 100). Same model, same seed and prompts, but
different GPU numerics change long sampled generations.

## GSM8K: the controller live

The 100 held-out questions run at each link; with a busy receiver, 40 of them. Idle rows compare the controller's
picks replayed over the bandwidth pass's link model (like for like with the baseline), with the live mean in
parentheses. Busy rows are live against the fixed methods run live next to the stressor; only the methods within the
budget were run there. The L4 runs the T4's profile, as is (one link) and calibrated. Source:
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

The T4's busy baseline was measured for `kv_drop_critic` and `kv_drop_prompts` only. `text` and `kv_drop_planner`,
also in the budget, were not run busy, so they are left out of that baseline.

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
| T4 GSM8K idle, 4 links | -3.6% to -2.5% | 96-100% |
| L4 GSM8K idle, 5 runs | -0.4% to +0.3% | 100% |
| GSM8K busy | T4 -29.2%, L4 -13.0% | 100% |

In every condition both live and the simulator name the same best fixed method. The busy GSM8K runs finish faster
than simulated: the receiver slowdown measured on documents (1.7-2.0x for re-prefill and answering) overstates what
the stressor does to GSM8K's long answer generation.

## Calibration: the T4's profile on the L4, as is and self-calibrated

On documents, against the best fixed method:

| link, receiver | T4's as is | calibrated |
|---|---|---|
| unshaped, idle | +8.3% | +6.6% |
| unshaped, busy | +2.6% | +3.9% |
| 8000 Mbps | +9.5% | +9.5% |
| 4000 Mbps | +8.2% | +7.2% |
| 4000 Mbps, busy | +10.3% | +10.2% |
| 2000 / 1000 / 100 / 10 Mbps | +0.9 / +1.5 / +0.0 / +0.1% | +1.7 / +1.6 / +0.8 / +0.5% |

On GSM8K the only paired condition is 1000 Mbps, where both give -34.3% with the same picks. The documents
calibration took 26 s (8 rows, 2 documents); GSM8K's took 650 s (12 rows, 2 questions).

On documents, the factors show the L4 computing about 2x faster than the T4: sender generation 0.47x, re-prefill 0.46x, answering
0.75-0.79x.

One factor is an artifact: `doc_kv` encode = 26.2x. The calibration uses items 8 and 111. Item 111's `doc_kv`
encode took 0.580 s, against 0.001 s for the same document in the fixed run; the warm-up row, item 0, took 0.148 s.
The first calls at a new size are slow: the fixed run's first three `doc_kv` encodes also took 0.15-0.66 s. The T4
profile predicts a flat 0.011 s, and (0.0011 + 0.580) / 2 against 0.011 is about 26. So the calibrated profile overestimates `doc_kv`'s encode by about 0.3 s, which pushes it
toward `doc_kv_int8`. The effect is small (`doc_kv` was picked on at most 4 of 74 documents uncalibrated), but the
calibration should take the median of warm rows. The code was left unchanged so the L40S runs the same code as the
T4 and L4.

## The simulation grid over the ext document setups

`results/ext/sim_ext/` has four setups: T4 MultiFieldQA, T4 HotpotQA, L4 MultiFieldQA, and L4 8B MultiFieldQA.
Each has 20 random changing schedules plus the first, and 10 per sensitivity variant. Full tables are in
`analysis/sim_ext_summary.md`. At the 5-point budget:

**Fixed links, against the best method the controller's own profile allows** (what choosing per message adds):

| T4 MFQA | T4 HotpotQA | L4 MFQA | L4 8B |
|---|---|---|---|
| +0.9% | +0.3% | +0.7% | +0.4% |

**Changing schedules, the same comparison:**

| T4 MFQA | L4 MFQA |
|---|---|
| -2.6% | -3.5% |

**Against the best method in hindsight,** the results depend on whether the fit and held-out halves agree on which
methods are in the budget:

| setup | vs best in hindsight | why |
|---|---|---|
| T4 MFQA | +5.4% | fit and held-out halves mostly agree |
| L4 MFQA | +0.7% | fit and held-out halves mostly agree |
| T4 HotpotQA | +98% | the fit half allows only `notes` (fit F1 well above the rest), the slowest method; held-out, `doc_text`, `doc_kv` and `doc_kv_int8` are within 5 points |
| L4 8B, at 0 and 2 points | -37% and -41% | quality drops 3.1 and 2.3 points |

**Ablations at 5 points (changing schedules), cost against the controller told the true link and load:**

| setup | full | no online link estimate | static | length-blind | other ablations |
|---|---|---|---|---|---|
| T4 MFQA | +1.1% | +8.6% | +11.1% | +7.1% | +0.0 to +0.9 points more |
| L4 MFQA | +1.3% | +12.4% | +11.7% | +7.1% | +0.0 to +1.6 points more (no load estimate: +1.6) |

**Sensitivity at 5 points:** the result is robust to:
- RTT 50 ms;
- segment length;
- link noise up to 0.3;
- the receiver's load.

At noise 0.5, the controller's lead over the best allowed method shrinks: on the T4 from -1.9% to -0.4%, and on the
L4 from -4.0% to -2.3%.

**Self-calibration, simulated on the L4:** calibrating saves -4.4 to +1.0 s over a schedule and costs 14-25 s. With
the L4's own profile (not available live), the controller would be 0-14% faster than with the T4's.

## Qwen3-8B on the L4

The 8B model fit in the L4's 24 GB: no document ran out of memory. Its host has about 4.5 GB of free RAM, which
stops the hand-off benchmark at 8192 tokens (`bench_ext8b`); 16384 would need about 10.9 GB. Every method at
unshaped, idle (148 documents):

| method | e2e s | F1 | transfer s |
|---|---|---|---|
| doc_text | 7.37 | 0.529 | 0.00 |
| doc_kv | 5.74 | 0.529 | 1.05 |
| doc_kv_int8 | 5.41 | 0.531 | 0.44 |
| doc_kv_int4 | 5.06 | 0.520 | 0.25 |
| doc_kv_topk | 4.64 | 0.435 | 0.22 |
| notes | 11.91 | 0.520 | 0.00 |

The 8-stream striped transfers delivered 8.8-9.8 Gbps unshaped (the L4 link's limit) and 99% of each shaped rate.

The cache (`doc_kv`) against re-reading (`doc_text`), as the mean e2e difference per document with its 95% interval
(below 0: the cache is faster), and the share of documents where the cache is faster:

| link | 0-2k tokens | 2-4k | 4-8k | 8k+ |
|---|---|---|---|---|
| unshaped | -0.33 s (100%) | -0.67 s (100%) | -1.44 s (100%) | -2.43 s (98%) |
| 4000 Mbps | -0.03 s (100%) | -0.10 s (93%) | -0.41 s (96%) | -0.93 s (97%) |
| 2000 Mbps | +0.45 s (0%) | +0.80 s (0%) | +1.46 s (0%) | +2.23 s (0%) |
| 1000 Mbps | +1.41 s (0%) | +2.65 s (0%) | +5.19 s (0%) | +8.59 s (0%) |

For the 8B on the L4, the cache wins at 4 Gbps and above and loses at 2 Gbps and below, more so the longer the
document.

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

1. **L40S not yet run.** There is no L40S row for any table, and striped against pipelined 8B is missing.
2. **The L4 GSM8K "speed-up" uses a method just outside the L4's measured budget.** See the GSM8K headline. The
   GPUs disagree on 5-9 of 100 questions per method, about the size of the 8-point gap, and the sign test is
   borderline (p ≈ 0.04).
3. **The budget is applied to 74 fit documents or 100 questions,** and the fit and held-out halves disagree on
   methods near the 5-point edge (`doc_kv_int4` on MultiFieldQA, everything but `notes` on HotpotQA). Most of the
   controller's document gap against the hindsight baseline comes from this, not from timing estimates.
4. **The calibration's `doc_kv` encode factor (26.2) is a cold-start artifact;** its effect is small.
5. **The busy GSM8K baselines measured only two of the four in-budget methods on the T4.** `text` and
   `kv_drop_planner` were not run busy.
6. **The manifests' `uncommitted_changes: true`** comes from the sync leaving out the PDFs, not from code changes.

## Files

| path | what |
|---|---|
| `results/ext_raw/{a,b}/` | the T4 pull (78 files), add only |
| `results/ext_raw_l4/{a,b}/` | the L4 pull (113 files), add only |
| `results/ext/live/` | `kvnet.analyze.ext` over T4 and L4: `summary.md` and 8 CSVs |
| `results/ext/sim_ext/` | `kvnet.simgrid --ext` over the four ext setups (14,904 rows) |
| `results/ext/verify.txt` | `kvnet.verify` over both pulls |
| `final_results/ext/analysis/` | copies of the three above (`live_summary.md`, `sim_ext_summary.md`, `verify.txt`), the cross-check script and its output |

To reproduce:

```
PAIRS="T4=results/ext_raw L4=results/ext_raw_l4" RESTORE=0 scripts/analyze_ext.sh
python3 -I final_results/ext/analysis/crosscheck.py > final_results/ext/analysis/crosscheck.md
```

`RESTORE=0` was used because the profiles the sessions fit are read from the pulls' `a/` folders; `profiles/` was not
touched. The figures (fig12 onward) have not been regenerated from these outputs yet.
