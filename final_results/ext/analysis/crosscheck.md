## 1. Raw-file integrity (every JSONL row, both hosts)

**T4** (35 JSONL files, 6709 result rows; models: {'Qwen/Qwen3-1.7B': 6709})
- PASS: T4: every row's GPU is Tesla T4 (0 not)
- PASS: T4: 8B rows only in *8b* files, 1.7B elsewhere (0 not)
- PASS: T4: every non-OOM row has a finite positive t_e2e (0 not)
- PASS: T4: no duplicate (item, method, link, load) rows within a file (0 found)
- PASS: T4: every controller row ran the method it chose (0 did not)
  - manifest a: commit c4df91a, uncommitted=True
  - manifest a: commit c4df91a, uncommitted=True
**L4** (57 JSONL files, 9023 result rows; models: {'Qwen/Qwen3-1.7B': 6854, 'Qwen/Qwen3-8B': 2169})
- PASS: L4: every row's GPU is NVIDIA L4 (0 not)
- PASS: L4: 8B rows only in *8b* files, 1.7B elsewhere (0 not)
- PASS: L4: every non-OOM row has a finite positive t_e2e (0 not)
- PASS: L4: no duplicate (item, method, link, load) rows within a file (0 found)
- PASS: L4: every controller row ran the method it chose (0 did not)
  - manifest a: commit c4df91a, uncommitted=True
  - manifest a: commit c4df91a, uncommitted=True

## 2. Documents, live: recomputed from the raw rows

Held-out quality per method = mean F1 of the idle unshaped fixed run on the controller's own documents; allowed = within the controller's acc_tol of the best; baseline = fastest allowed method on the same documents at the same link and load (notes' idle bw-0 run stands in at idle shaped links, as the analysis does).

- PASS: T4 own bw0 none: n=74, controller 3.523 s, F1 0.448, picks {'doc_kv': 13, 'doc_kv_int8': 59, 'doc_text': 2}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int8 3.438 s; vs best +2.5% (live.csv: 3.523 s, doc_kv_int8, +2.5%)
- PASS: T4 own bw0 prefill-loop: n=74, controller 4.736 s, F1 0.448, picks {'doc_kv': 22, 'doc_kv_int8': 52}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int8 4.733 s; vs best +0.1% (live.csv: 4.735 s, doc_kv_int8, +0.1%)
- PASS: T4 own bw1000 none: n=74, controller 4.774 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 4.727 s; vs best +1.0% (live.csv: 4.773 s, doc_text, +1.0%)
- PASS: T4 own bw100 none: n=74, controller 4.767 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 4.747 s; vs best +0.4% (live.csv: 4.766 s, doc_text, +0.4%)
- PASS: T4 own bw10 none: n=74, controller 4.802 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 4.767 s; vs best +0.7% (live.csv: 4.801 s, doc_text, +0.7%)
- PASS: T4 own bw2000 none: n=74, controller 4.705 s, F1 0.447, picks {'doc_text': 57, 'doc_kv_int8': 17}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 4.257 s; vs best +10.5% (live.csv: 4.704 s, doc_kv_int4, +10.5%)
- PASS: T4 own bw4000 none: n=74, controller 4.067 s, F1 0.449, picks {'doc_kv_int8': 71, 'doc_text': 3}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 3.809 s; vs best +6.8% (live.csv: 4.067 s, doc_kv_int4, +6.8%)
- PASS: T4 own bw4000 prefill-loop: n=74, controller 5.413 s, F1 0.449, picks {'doc_kv_int8': 72, 'doc_text': 2}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 5.266 s; vs best +2.8% (live.csv: 5.413 s, doc_kv_int4, +2.8%)
- PASS: L4 T4's, calibrated bw0 none: n=74, controller 2.206 s, F1 0.451, picks {'doc_kv_int8': 71, 'doc_text': 3}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 2.070 s; vs best +6.6% (live.csv: 2.206 s, doc_kv_int4, +6.6%)
- PASS: L4 T4's, calibrated bw0 prefill-loop: n=74, controller 3.057 s, F1 0.451, picks {'doc_kv_int8': 71, 'doc_text': 3}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 2.943 s; vs best +3.9% (live.csv: 3.056 s, doc_kv_int4, +3.9%)
- PASS: L4 T4's, calibrated bw1000 none: n=74, controller 2.470 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 2.432 s; vs best +1.6% (live.csv: 2.469 s, doc_text, +1.6%)
- PASS: L4 T4's, calibrated bw100 none: n=74, controller 2.490 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 2.470 s; vs best +0.8% (live.csv: 2.489 s, doc_text, +0.8%)
- PASS: L4 T4's, calibrated bw10 none: n=74, controller 2.504 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 2.490 s; vs best +0.5% (live.csv: 2.503 s, doc_text, +0.5%)
- PASS: L4 T4's, calibrated bw2000 none: n=74, controller 2.483 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 2.440 s; vs best +1.7% (live.csv: 2.482 s, doc_text, +1.7%)
- PASS: L4 T4's, calibrated bw4000 none: n=74, controller 2.513 s, F1 0.443, picks {'doc_text': 65, 'doc_kv_int8': 9}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 2.345 s; vs best +7.2% (live.csv: 2.513 s, doc_kv_int4, +7.2%)
- PASS: L4 T4's, calibrated bw4000 prefill-loop: n=74, controller 3.549 s, F1 0.451, picks {'doc_text': 18, 'doc_kv_int8': 56}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 3.220 s; vs best +10.2% (live.csv: 3.549 s, doc_kv_int4, +10.2%)
- PASS: L4 T4's, calibrated bw8000 none: n=74, controller 2.316 s, F1 0.450, picks {'doc_text': 26, 'doc_kv_int8': 48}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 2.115 s; vs best +9.5% (live.csv: 2.316 s, doc_kv_int4, +9.5%)
- PASS: L4 T4's bw0 none: n=74, controller 2.242 s, F1 0.450, picks {'doc_kv_int8': 56, 'doc_kv': 1, 'doc_text': 17}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 2.070 s; vs best +8.3% (live.csv: 2.242 s, doc_kv_int4, +8.3%)
- PASS: L4 T4's bw0 prefill-loop: n=74, controller 3.019 s, F1 0.450, picks {'doc_kv_int8': 70, 'doc_kv': 4}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 2.943 s; vs best +2.6% (live.csv: 3.018 s, doc_kv_int4, +2.6%)
- PASS: L4 T4's bw1000 none: n=74, controller 2.469 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 2.432 s; vs best +1.5% (live.csv: 2.468 s, doc_text, +1.5%)
- PASS: L4 T4's bw100 none: n=74, controller 2.470 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 2.470 s; vs best +0.0% (live.csv: 2.470 s, doc_text, +0.0%)
- PASS: L4 T4's bw10 none: n=74, controller 2.493 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 2.490 s; vs best +0.1% (live.csv: 2.492 s, doc_text, +0.1%)
- PASS: L4 T4's bw2000 none: n=74, controller 2.463 s, F1 0.443, picks {'doc_text': 74}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_text 2.440 s; vs best +0.9% (live.csv: 2.462 s, doc_text, +0.9%)
- PASS: L4 T4's bw4000 none: n=74, controller 2.537 s, F1 0.443, picks {'doc_kv_int8': 22, 'doc_text': 52}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 2.345 s; vs best +8.2% (live.csv: 2.537 s, doc_kv_int4, +8.2%)
- PASS: L4 T4's bw4000 prefill-loop: n=74, controller 3.553 s, F1 0.450, picks {'doc_kv_int8': 60, 'doc_text': 14}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 3.220 s; vs best +10.3% (live.csv: 3.553 s, doc_kv_int4, +10.3%)
- PASS: L4 T4's bw8000 none: n=74, controller 2.315 s, F1 0.450, picks {'doc_kv_int8': 52, 'doc_text': 22}; allowed ['doc_kv', 'doc_kv_int4', 'doc_kv_int8', 'doc_text', 'notes']; best doc_kv_int4 2.115 s; vs best +9.5% (live.csv: 2.315 s, doc_kv_int4, +9.5%)

## 3. GSM8K, live: recomputed from the raw rows

Live mean e2e, accuracy and picks per controller run; held-out accuracy per method = the compute pass on odd items, each method on the same items (T4: the final run's pass 101-200 plus extgsm 201-299); busy runs against the live fixed runs next to the stressor.

- PASS: T4 extgsm bw0 none: n=100, live 20.82 s, accuracy 0.910, picks {'kv_drop_critic': 100}; held-out accuracy on 100 items: kv_drop_critic:0.910 kv_drop_planner:0.880 kv_drop_prompts:0.880 text:0.870 kv_topk:0.850 kv_latent_only:0.850 kv_int8:0.780 kv_full:0.760 kv_int4:0.580; allowed ['kv_drop_critic', 'kv_drop_planner', 'kv_drop_prompts', 'text'] (live.csv allowed: text kv_drop_critic kv_drop_planner kv_drop_prompts)
- PASS: T4 extgsm bw0 prefill-loop: n=40, live 32.66 s, accuracy 0.900, picks {'kv_drop_critic': 40}; held-out accuracy on 100 items: kv_drop_critic:0.910 kv_drop_planner:0.880 kv_drop_prompts:0.880 text:0.870 kv_topk:0.850 kv_latent_only:0.850 kv_int8:0.780 kv_full:0.760 kv_int4:0.580; allowed ['kv_drop_critic', 'kv_drop_planner', 'kv_drop_prompts', 'text'] (live.csv allowed: text kv_drop_critic kv_drop_planner kv_drop_prompts)
- PASS: T4 extgsm bw0 prefill-loop busy baseline: kv_drop_critic 32.68 s, controller vs it -0.0% (live.csv kv_drop_critic -0.0%); measured ['kv_drop_critic', 'kv_drop_prompts']
- PASS: T4 extgsm bw10 none: n=100, live 42.45 s, accuracy 0.870, picks {'kv_drop_prompts': 76, 'kv_topk': 24}; held-out accuracy on 100 items: kv_drop_critic:0.910 kv_drop_planner:0.880 kv_drop_prompts:0.880 text:0.870 kv_topk:0.850 kv_latent_only:0.850 kv_int8:0.780 kv_full:0.760 kv_int4:0.580; allowed ['kv_drop_critic', 'kv_drop_planner', 'kv_drop_prompts', 'text'] (live.csv allowed: text kv_drop_critic kv_drop_planner kv_drop_prompts)
- PASS: T4 extgsm bw100 none: n=100, live 24.16 s, accuracy 0.910, picks {'kv_drop_critic': 100}; held-out accuracy on 100 items: kv_drop_critic:0.910 kv_drop_planner:0.880 kv_drop_prompts:0.880 text:0.870 kv_topk:0.850 kv_latent_only:0.850 kv_int8:0.780 kv_full:0.760 kv_int4:0.580; allowed ['kv_drop_critic', 'kv_drop_planner', 'kv_drop_prompts', 'text'] (live.csv allowed: text kv_drop_critic kv_drop_planner kv_drop_prompts)
- PASS: T4 extgsm bw1000 none: n=100, live 21.08 s, accuracy 0.910, picks {'kv_drop_critic': 100}; held-out accuracy on 100 items: kv_drop_critic:0.910 kv_drop_planner:0.880 kv_drop_prompts:0.880 text:0.870 kv_topk:0.850 kv_latent_only:0.850 kv_int8:0.780 kv_full:0.760 kv_int4:0.580; allowed ['kv_drop_critic', 'kv_drop_planner', 'kv_drop_prompts', 'text'] (live.csv allowed: text kv_drop_critic kv_drop_planner kv_drop_prompts)
- PASS: L4 extgsmcal bw0 none: n=100, live 17.97 s, accuracy 0.840, picks {'kv_drop_critic': 100}; held-out accuracy on 100 items: text:0.920 kv_latent_only:0.870 kv_drop_prompts:0.870 kv_drop_planner:0.860 kv_topk:0.840 kv_drop_critic:0.840 kv_full:0.760 kv_int8:0.760 kv_int4:0.550; allowed ['kv_drop_prompts', 'kv_latent_only', 'text'] (live.csv allowed: text kv_latent_only kv_drop_prompts)
- PASS: L4 extgsmcal bw0 prefill-loop: n=40, live 32.13 s, accuracy 0.850, picks {'kv_drop_critic': 40}; held-out accuracy on 100 items: text:0.920 kv_latent_only:0.870 kv_drop_prompts:0.870 kv_drop_planner:0.860 kv_topk:0.840 kv_drop_critic:0.840 kv_full:0.760 kv_int8:0.760 kv_int4:0.550; allowed ['kv_drop_prompts', 'kv_latent_only', 'text'] (live.csv allowed: text kv_latent_only kv_drop_prompts)
- PASS: L4 extgsmcal bw0 prefill-loop busy baseline: kv_drop_prompts 48.52 s, controller vs it -33.8% (live.csv kv_drop_prompts -33.8%); measured ['kv_drop_prompts', 'kv_latent_only']
- PASS: L4 extgsmcal bw10 none: n=100, live 31.60 s, accuracy 0.870, picks {'kv_drop_prompts': 100}; held-out accuracy on 100 items: text:0.920 kv_latent_only:0.870 kv_drop_prompts:0.870 kv_drop_planner:0.860 kv_topk:0.840 kv_drop_critic:0.840 kv_full:0.760 kv_int8:0.760 kv_int4:0.550; allowed ['kv_drop_prompts', 'kv_latent_only', 'text'] (live.csv allowed: text kv_latent_only kv_drop_prompts)
- PASS: L4 extgsmcal bw100 none: n=100, live 21.26 s, accuracy 0.840, picks {'kv_drop_critic': 100}; held-out accuracy on 100 items: text:0.920 kv_latent_only:0.870 kv_drop_prompts:0.870 kv_drop_planner:0.860 kv_topk:0.840 kv_drop_critic:0.840 kv_full:0.760 kv_int8:0.760 kv_int4:0.550; allowed ['kv_drop_prompts', 'kv_latent_only', 'text'] (live.csv allowed: text kv_latent_only kv_drop_prompts)
- PASS: L4 extgsmcal bw1000 none: n=100, live 18.25 s, accuracy 0.840, picks {'kv_drop_critic': 100}; held-out accuracy on 100 items: text:0.920 kv_latent_only:0.870 kv_drop_prompts:0.870 kv_drop_planner:0.860 kv_topk:0.840 kv_drop_critic:0.840 kv_full:0.760 kv_int8:0.760 kv_int4:0.550; allowed ['kv_drop_prompts', 'kv_latent_only', 'text'] (live.csv allowed: text kv_latent_only kv_drop_prompts)
- PASS: L4 extgsmt4 bw1000 none: n=100, live 18.30 s, accuracy 0.840, picks {'kv_drop_critic': 100}; held-out accuracy on 100 items: text:0.920 kv_latent_only:0.870 kv_drop_prompts:0.870 kv_drop_planner:0.860 kv_topk:0.840 kv_drop_critic:0.840 kv_full:0.760 kv_int8:0.760 kv_int4:0.550; allowed ['kv_drop_prompts', 'kv_latent_only', 'text'] (live.csv allowed: text kv_latent_only kv_drop_prompts)

## 4. Unshaped links: what the document transfers delivered (median Gbps, transfers >= 1 MB)

- T4 extlq_bw0.jsonl: median 14.32 Gbps over 596 transfers
- T4 extlq_bw0_prefill-loop.jsonl: median 12.04 Gbps over 300 transfers
- T4 extlqctl_bw0_prefill-loop.jsonl: median 15.18 Gbps over 75 transfers
- L4 extlq_bw0.jsonl: median 9.74 Gbps over 596 transfers
- L4 extlq_bw0_prefill-loop.jsonl: median 9.63 Gbps over 300 transfers
- L4 extlqcal_bw0_prefill-loop.jsonl: median 9.71 Gbps over 72 transfers
- L4 extlqt4_bw0_prefill-loop.jsonl: median 9.74 Gbps over 75 transfers

## 5. The changing schedule: per-method mean seconds over all 72 documents

- PASS: T4: controller 4.72 s over 72 (F1 0.445); fixed: doc_kv_topk 3.73, doc_kv_int4 4.93, doc_kv_int8 5.58, doc_text 5.67, notes 7.25, doc_kv 7.39 (dynamic.csv live: 4.720)
- PASS: L4: controller 2.74 s over 72 (F1 0.444); fixed: doc_kv_topk 2.56, doc_text 2.93, doc_kv_int4 3.25, doc_kv_int8 4.06, notes 4.95, doc_kv 5.87 (dynamic.csv live: 2.741)

## 6. Qwen3-8B on the L4, unshaped idle: per method

- doc_kv: n=148, e2e 5.74 s, F1 0.529, transfer 1.05 s, OOM 0
- doc_kv_int4: n=148, e2e 5.06 s, F1 0.520, transfer 0.25 s, OOM 0
- doc_kv_int8: n=148, e2e 5.41 s, F1 0.531, transfer 0.44 s, OOM 0
- doc_kv_topk: n=148, e2e 4.64 s, F1 0.435, transfer 0.22 s, OOM 0
- doc_text: n=148, e2e 7.37 s, F1 0.529, transfer 0.00 s, OOM 0
- notes: n=148, e2e 11.91 s, F1 0.520, transfer 0.00 s, OOM 0

## 7. T4 GSM8K drift check: today's rows against the final run's (same items, same methods)

- PASS: 50/50 rows graded the same as in the final run

## 8. The L4's calibration factor doc_kv encode = 26.2

- doc_kv: T4 profile encode coefficients [0.011086, 0.0, 0.0]; L4 calibration rows (doc tokens, t_encode s): (1670, 0.1481), (1637, 0.0011), (7368, 0.5803)
- doc_kv_int8: T4 profile encode coefficients [0.002471, 0.02335, 1e-06]; L4 calibration rows (doc tokens, t_encode s): (1670, 0.0566), (1637, 0.0146), (7368, 0.1359)
- measured doc_kv t_encode, mean: T4 12.73 ms, L4 16.26 ms; mean e2e T4 3.51 s, L4 2.45 s

**0 check(s) failed.**
