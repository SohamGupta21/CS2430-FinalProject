# Simulation grid: the controller against the best single method, every setup

Written by `python -m kvnet.simgrid` (20 random changing schedules + the first; 10 per sensitivity variant); every number below is in rows.csv. The baseline for a budget is the best fixed method meeting it on the held-out items (chosen afterwards); the controller only has its fit-half profile. 'vs best fixed' = the controller's total time over that method's - 1 (below 0: faster); 'quality' = its mean accuracy or F1 minus that method's (points x 100).

## Setups

| setup | held out / fit | receiver slowdown (re-prefill, answer) | held-out quality per method |
|---|---|---|---|
| T4 1.7B MultiFieldQA | 74 / 74 | 1.84x, 2.03x | notes 0.453, doc_text 0.443, doc_kv 0.443, doc_kv_noinstr 0.426 |
| T4 0.6B MultiFieldQA | 74 / 74 | 1.84x, 2.03x | notes 0.374, doc_text 0.345, doc_kv 0.345, doc_kv_noinstr 0.342 |
| T4 4B MultiFieldQA | 74 / 74 | 1.84x, 2.03x | notes 0.508, doc_text 0.503, doc_kv 0.503, doc_kv_noinstr 0.507 |
| T4 1.7B HotpotQA | 124 / 126 | 1.84x, 2.03x | notes 0.514, doc_text 0.475, doc_kv 0.475, doc_kv_noinstr 0.467 |
| L4 1.7B MultiFieldQA | 74 / 74 | 1.88x, 1.84x | notes 0.460, doc_text 0.443, doc_kv 0.443, doc_kv_noinstr 0.427 |
| L40S 1.7B MultiFieldQA | 74 / 74 | 1.59x, 1.06x | notes 0.459, doc_text 0.443, doc_kv 0.443, doc_kv_noinstr 0.426 |
| L40S 8B MultiFieldQA | 74 / 74 | 1.59x, 1.06x | notes 0.521, doc_text 0.484, doc_kv 0.484, doc_kv_noinstr 0.492 |
| T4 1.7B GSM8K | 100 / 100 | 1.84x, 2.03x | text 0.870, kv_full 0.760, kv_int8 0.780, kv_int4 0.580, kv_topk 0.850, kv_latent_only 0.850 |
| L40S 8B GSM8K | 50 / 50 | 1.59x, 1.06x | text 0.947, kv_full 0.947, kv_int8 0.967, kv_int4 0.967, kv_topk 0.940, kv_latent_only 0.940 |

Methods the controller may pick per budget (fit half; own profile):

| setup | 0 points | 2 points | 5 points | 10 points |
|---|---|---|---|---|
| T4 1.7B MultiFieldQA | notes | notes | notes, doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr |
| T4 0.6B MultiFieldQA | doc_kv_noinstr | doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr |
| T4 4B MultiFieldQA | doc_kv_noinstr | doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr |
| T4 1.7B HotpotQA | notes | notes | notes | notes, doc_text, doc_kv, doc_kv_noinstr |
| L4 1.7B MultiFieldQA | notes | notes, doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr |
| L40S 1.7B MultiFieldQA | notes | notes, doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr |
| L40S 8B MultiFieldQA | doc_kv_noinstr | doc_text, doc_kv, doc_kv_noinstr | doc_text, doc_kv, doc_kv_noinstr | notes, doc_text, doc_kv, doc_kv_noinstr |
| T4 1.7B GSM8K | kv_topk | text, kv_topk, kv_latent_only | text, kv_full, kv_topk, kv_latent_only | text, kv_full, kv_int8, kv_topk, kv_latent_only |
| L40S 8B GSM8K | text, kv_full, kv_int8, kv_int4, kv_topk, kv_latent_only | text, kv_full, kv_int8, kv_int4, kv_topk, kv_latent_only | text, kv_full, kv_int8, kv_int4, kv_topk, kv_latent_only | text, kv_full, kv_int8, kv_int4, kv_topk, kv_latent_only |

## Full controller vs the best fixed method per budget: fixed links

Over one link and load per world (every held-out item once): mean and worst of 'vs best fixed', the mean quality difference to it, then the mean time over the best fixed method among those the controller's own profile allows (the same quality estimates: what choosing per message adds) and over the told policy (the same controller told the true link and load). Where the two halves disagree on which methods are within the budget (small budgets), the first two columns mostly measure that, not the choice.

| setup | profile | 0 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 2 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 5 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 10 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told |
|---|---|---|---|---|---|
| T4 1.7B MultiFieldQA | own | +0.3%, +0.6% / +0.0 / +0.3% / +0.3% | +61.8%, +125.3% / +1.1 / +0.3% / +0.3% | +0.9%, +2.5% / +0.2 / +0.9% / +0.7% | +0.9%, +2.5% / +0.2 / +0.9% / +0.7% |
| T4 0.6B MultiFieldQA | own | +84.2%, +198.9% / -3.2 / +0.0% / +0.0% | -15.6%, +5.8% / -2.9 / +0.5% / +0.6% | +0.4%, +4.1% / -0.9 / +0.4% / +1.6% | +0.4%, +4.1% / -0.9 / +0.4% / +1.6% |
| T4 4B MultiFieldQA | own | +11.9%, +56.0% / -0.2 / +0.0% / +0.0% | +2.3%, +20.6% / -0.0 / +0.6% / +0.7% | -1.5%, +1.5% / -0.1 / -1.5% / +0.4% | -1.5%, +1.5% / -0.1 / -1.5% / +0.4% |
| T4 1.7B HotpotQA | own | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +89.2%, +171.9% / +3.9 / +0.3% / +0.3% | -0.2%, +1.1% / +0.4 / -0.2% / +0.5% |
| L4 1.7B MultiFieldQA | own | +0.3%, +0.6% / +0.0 / +0.3% / +0.3% | +0.7%, +2.0% / +0.0 / +0.7% / +0.8% | +0.7%, +2.0% / +0.0 / +0.7% / +0.8% | +0.7%, +2.0% / +0.0 / +0.7% / +0.8% |
| L4 1.7B MultiFieldQA | T4's | +0.3%, +0.6% / +0.0 / +0.3% / +0.3% | +89.6%, +150.5% / +1.7 / +0.3% / +0.3% | +0.6%, +2.0% / +0.0 / +0.6% / -3.7% | +0.6%, +2.0% / +0.0 / +0.6% / -3.7% |
| L4 1.7B MultiFieldQA | T4's, calibrated | +0.3%, +0.6% / +0.0 / +0.3% / +0.3% | +89.6%, +150.5% / +1.7 / +0.3% / +0.3% | +13.5%, +21.4% / +0.0 / +13.5% / +13.6% | +13.5%, +21.4% / +0.0 / +13.5% / +13.6% |
| L40S 1.7B MultiFieldQA | own | +0.3%, +0.7% / +0.0 / +0.3% / +0.3% | +0.3%, +0.7% / +0.0 / +0.3% / +0.4% | +0.3%, +0.7% / +0.0 / +0.3% / +0.4% | +0.3%, +0.7% / +0.0 / +0.3% / +0.4% |
| L40S 1.7B MultiFieldQA | T4's | +0.3%, +0.7% / +0.0 / +0.3% / +0.3% | +219.6%, +240.1% / +1.7 / +0.3% / +0.3% | +2.2%, +11.5% / +0.0 / +2.2% / -14.9% | +2.2%, +11.5% / +0.0 / +2.2% / -14.9% |
| L40S 1.7B MultiFieldQA | T4's, calibrated | +0.3%, +0.7% / +0.0 / +0.3% / +0.3% | +219.6%, +240.1% / +1.7 / +0.3% / +0.3% | +24.8%, +38.2% / +0.0 / +24.8% / +24.8% | +24.8%, +38.2% / +0.0 / +24.8% / +24.8% |
| L40S 8B MultiFieldQA | own | +32.6%, +128.8% / -2.9 / +0.0% / +0.0% | -51.2%, -44.8% / -3.8 / +0.6% / +0.6% | +0.6%, +2.6% / +0.0 / +0.6% / +0.6% | +0.6%, +2.6% / +0.0 / +0.6% / +0.6% |
| T4 1.7B GSM8K | own | -37.2%, -12.5% / -2.0 / +0.0% / +0.0% | +0.9%, +8.4% / -0.1 / +0.9% / +0.1% | -7.2%, +8.4% / -4.4 / +1.3% / -0.4% | +1.6%, +8.4% / +0.2 / +1.6% / -0.6% |
| L40S 8B GSM8K | own | -1.3%, +2.1% / -0.4 / +1.0% / +0.0% | -0.8%, +3.8% / -0.1 / +1.0% / +0.0% | +1.0%, +3.8% / +0.3 / +1.0% / +0.0% | +1.0%, +3.8% / +0.3 / +1.0% / +0.0% |

## Full controller vs the best fixed method per budget: changing

Over the first and the random changing schedules: mean and worst of 'vs best fixed', the mean quality difference to it, then the mean time over the best fixed method among those the controller's own profile allows (the same quality estimates: what choosing per message adds) and over the told policy (the same controller told the true link and load). Where the two halves disagree on which methods are within the budget (small budgets), the first two columns mostly measure that, not the choice.

| setup | profile | 0 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 2 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 5 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 10 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told |
|---|---|---|---|---|---|
| T4 1.7B MultiFieldQA | own | +0.3%, +0.4% / +0.0 / +0.3% / +0.3% | +49.6%, +93.4% / +0.8 / +0.3% / +0.3% | -6.1%, +1.2% / +0.0 / -6.1% / +1.2% | -6.1%, +1.2% / +0.0 / -6.1% / +1.2% |
| T4 0.6B MultiFieldQA | own | +79.4%, +151.0% / -3.2 / +0.0% / +0.0% | -16.7%, -7.2% / -3.0 / -5.6% / +1.4% | -6.5%, +0.9% / -0.1 / -6.5% / +3.0% | -6.5%, +0.9% / -0.1 / -6.5% / +3.0% |
| T4 4B MultiFieldQA | own | +9.5%, +39.2% / -0.1 / +0.0% / +0.0% | -3.5%, +0.8% / +0.0 / -3.5% / +0.8% | -5.3%, +0.8% / +0.1 / -5.3% / +1.0% | -5.3%, +0.8% / +0.1 / -5.3% / +1.0% |
| T4 1.7B HotpotQA | own | +0.3%, +0.4% / +0.0 / +0.3% / +0.3% | +0.3%, +0.4% / +0.0 / +0.3% / +0.3% | +69.7%, +129.7% / +3.7 / +0.3% / +0.3% | -8.2%, +0.9% / +0.2 / -8.2% / +1.5% |
| L4 1.7B MultiFieldQA | own | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | -4.2%, +1.4% / +0.0 / -4.2% / +1.9% | -4.2%, +1.4% / +0.0 / -4.2% / +1.9% | -4.2%, +1.4% / +0.0 / -4.2% / +1.9% |
| L4 1.7B MultiFieldQA | T4's | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +77.7%, +102.9% / +1.4 / +0.3% / +0.3% | -4.0%, +2.6% / +0.0 / -4.0% / -3.5% | -4.0%, +2.6% / +0.0 / -4.0% / -3.5% |
| L4 1.7B MultiFieldQA | T4's, calibrated | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +77.7%, +102.9% / +1.4 / +0.3% / +0.3% | +1.7%, +8.8% / +0.0 / +1.7% / +8.1% | +1.7%, +8.8% / +0.0 / +1.7% / +8.1% |
| L40S 1.7B MultiFieldQA | own | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +0.8%, +2.9% / +0.0 / +0.8% / +0.8% | +0.8%, +2.9% / +0.0 / +0.8% / +0.8% | +0.8%, +2.9% / +0.0 / +0.8% / +0.8% |
| L40S 1.7B MultiFieldQA | T4's | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +221.1%, +232.9% / +1.4 / +0.3% / +0.3% | +2.7%, +6.8% / +0.0 / +2.7% / -20.6% | +2.7%, +6.8% / +0.0 / +2.7% / -20.6% |
| L40S 1.7B MultiFieldQA | T4's, calibrated | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +221.1%, +232.9% / +1.4 / +0.3% / +0.3% | +12.4%, +17.8% / +0.0 / +12.4% / +12.4% | +12.4%, +17.8% / +0.0 / +12.4% / +12.4% |
| L40S 8B MultiFieldQA | own | +27.5%, +90.9% / -2.9 / +0.0% / +0.0% | -51.4%, -46.6% / -3.7 / -2.4% / +1.6% | -2.4%, +3.7% / +0.0 / -2.4% / +1.6% | -2.4%, +3.7% / +0.0 / -2.4% / +1.6% |
| T4 1.7B GSM8K | own | -38.9%, -25.0% / -1.8 / +0.0% / +0.0% | -0.8%, +1.3% / -0.1 / -0.8% / +0.2% | -10.5%, +0.6% / -4.6 / -4.8% / -0.0% | -2.1%, +5.3% / +0.1 / -2.0% / +0.6% |
| L40S 8B GSM8K | own | -1.2%, +2.8% / -0.4 / -1.0% / +0.3% | -1.2%, +2.8% / -0.4 / -1.0% / +0.3% | -1.0%, +2.8% / -0.3 / -1.0% / +0.3% | -1.0%, +2.8% / -0.3 / -1.0% / +0.3% |

## Ablations at 0 points (changing schedules, own profile)

Each cell: mean time over the told policy / over the best fixed method the profile allows. Length-blind is the full controller on GSM8K (its profile is length-blind already).

| policy | T4 1.7B MultiFieldQA | T4 0.6B MultiFieldQA | T4 4B MultiFieldQA | T4 1.7B HotpotQA | L4 1.7B MultiFieldQA | L40S 1.7B MultiFieldQA | L40S 8B MultiFieldQA | T4 1.7B GSM8K | L40S 8B GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| full | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / -1.0% |
| no online link | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +7.2% / +5.7% |
| no jump reset | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.8% / -0.5% |
| no re-probing | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / -1.0% |
| no load estimate | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / -1.0% |
| no sender estimate | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / -1.1% |
| length-blind | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +0.0% / +0.0% | +0.0% / +0.0% | +0.3% / -1.0% |
| static | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +7.2% / +5.7% |
| told | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / -1.3% |
| oracle | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | -11.0% / -12.2% |

## Ablations at 2 points (changing schedules, own profile)

Each cell: mean time over the told policy / over the best fixed method the profile allows. Length-blind is the full controller on GSM8K (its profile is length-blind already).

| policy | T4 1.7B MultiFieldQA | T4 0.6B MultiFieldQA | T4 4B MultiFieldQA | T4 1.7B HotpotQA | L4 1.7B MultiFieldQA | L40S 1.7B MultiFieldQA | L40S 8B MultiFieldQA | T4 1.7B GSM8K | L40S 8B GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| full | +0.3% / +0.3% | +1.4% / -5.6% | +0.8% / -3.5% | +0.3% / +0.3% | +1.9% / -4.2% | +0.8% / +0.8% | +1.6% / -2.4% | +0.2% / -0.8% | +0.3% / -1.0% |
| no online link | +0.0% / +0.0% | +20.4% / +12.1% | +6.4% / +1.7% | +0.0% / +0.0% | +25.6% / +18.2% | +5.2% / +5.1% | +32.5% / +27.3% | +1.1% / +0.1% | +7.2% / +5.7% |
| no jump reset | +0.3% / +0.3% | +3.5% / -3.7% | +1.6% / -2.8% | +0.3% / +0.3% | +3.1% / -3.0% | +1.0% / +0.9% | +3.0% / -1.1% | +0.7% / -0.3% | +0.8% / -0.5% |
| no re-probing | +0.0% / +0.0% | +4.0% / -3.3% | +1.9% / -2.5% | +0.0% / +0.0% | +4.3% / -2.0% | +0.7% / +0.7% | +3.4% / -0.8% | +0.2% / -0.8% | +0.3% / -1.0% |
| no load estimate | +0.3% / +0.3% | +2.3% / -4.8% | +1.5% / -2.8% | +0.3% / +0.3% | +2.0% / -4.1% | +0.4% / +0.4% | +2.3% / -1.8% | +0.4% / -0.6% | +0.3% / -1.0% |
| no sender estimate | +0.3% / +0.3% | +1.5% / -5.6% | +0.8% / -3.5% | +0.3% / +0.3% | +1.9% / -4.2% | +1.2% / +1.2% | +1.7% / -2.3% | +0.2% / -0.8% | +0.3% / -1.1% |
| length-blind | +0.3% / +0.3% | +6.7% / -0.7% | +3.5% / -1.0% | +0.3% / +0.3% | +5.7% / -0.6% | +3.8% / +3.7% | +5.2% / +1.0% | +0.2% / -0.8% | +0.3% / -1.0% |
| static | +0.0% / +0.0% | +22.2% / +13.7% | +6.4% / +1.6% | +0.0% / +0.0% | +28.2% / +20.7% | +3.8% / +3.8% | +35.3% / +29.9% | +1.5% / +0.5% | +7.2% / +5.7% |
| told | +0.0% / +0.0% | +0.0% / -6.9% | +0.0% / -4.2% | +0.0% / +0.0% | +0.0% / -6.0% | +0.0% / -0.1% | +0.0% / -4.0% | +0.0% / -1.0% | +0.0% / -1.3% |
| oracle | +0.0% / +0.0% | -0.8% / -7.6% | -0.2% / -4.4% | +0.0% / +0.0% | -3.2% / -9.0% | -0.5% / -0.6% | -0.5% / -4.5% | -16.1% / -17.0% | -11.0% / -12.2% |

## Ablations at 5 points (changing schedules, own profile)

Each cell: mean time over the told policy / over the best fixed method the profile allows. Length-blind is the full controller on GSM8K (its profile is length-blind already).

| policy | T4 1.7B MultiFieldQA | T4 0.6B MultiFieldQA | T4 4B MultiFieldQA | T4 1.7B HotpotQA | L4 1.7B MultiFieldQA | L40S 1.7B MultiFieldQA | L40S 8B MultiFieldQA | T4 1.7B GSM8K | L40S 8B GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| full | +1.2% / -6.1% | +3.0% / -6.5% | +1.0% / -5.3% | +0.3% / +0.3% | +1.9% / -4.2% | +0.8% / +0.8% | +1.6% / -2.4% | -0.0% / -4.8% | +0.3% / -1.0% |
| no online link | +13.6% / +5.1% | +23.4% / +11.8% | +8.3% / +1.2% | +0.0% / +0.0% | +25.6% / +18.2% | +5.2% / +5.1% | +32.5% / +27.3% | +10.2% / +4.7% | +7.2% / +5.7% |
| no jump reset | +2.8% / -4.7% | +5.4% / -4.3% | +1.9% / -4.4% | +0.3% / +0.3% | +3.1% / -3.0% | +1.0% / +0.9% | +3.0% / -1.1% | +1.2% / -3.7% | +0.8% / -0.5% |
| no re-probing | +3.6% / -4.0% | +5.0% / -4.7% | +2.5% / -3.9% | +0.0% / +0.0% | +4.3% / -2.0% | +0.7% / +0.7% | +3.4% / -0.8% | -0.0% / -4.8% | +0.3% / -1.0% |
| no load estimate | +2.2% / -5.1% | +4.9% / -4.7% | +2.7% / -3.7% | +0.3% / +0.3% | +2.0% / -4.1% | +0.4% / +0.4% | +2.3% / -1.8% | +1.8% / -3.1% | +0.3% / -1.0% |
| no sender estimate | +1.4% / -5.9% | +2.1% / -7.2% | +0.8% / -5.4% | +0.3% / +0.3% | +1.9% / -4.2% | +1.2% / +1.2% | +1.7% / -2.3% | +0.0% / -4.8% | +0.3% / -1.1% |
| length-blind | +4.8% / -2.8% | +6.4% / -3.3% | +4.9% / -1.8% | +0.3% / +0.3% | +5.7% / -0.6% | +3.8% / +3.7% | +5.2% / +1.0% | -0.0% / -4.8% | +0.3% / -1.0% |
| static | +15.1% / +6.4% | +24.7% / +13.1% | +7.9% / +0.7% | +0.0% / +0.0% | +28.2% / +20.7% | +3.8% / +3.8% | +35.3% / +29.9% | +11.8% / +6.2% | +7.2% / +5.7% |
| told | +0.0% / -7.2% | +0.0% / -9.1% | +0.0% / -6.2% | +0.0% / +0.0% | +0.0% / -6.0% | +0.0% / -0.1% | +0.0% / -4.0% | +0.0% / -4.8% | +0.0% / -1.3% |
| oracle | -4.5% / -11.3% | -10.4% / -18.6% | -6.0% / -11.7% | +0.0% / +0.0% | -3.2% / -9.0% | -0.5% / -0.6% | -0.5% / -4.5% | -20.0% / -23.8% | -11.0% / -12.2% |

## Ablations at 10 points (changing schedules, own profile)

Each cell: mean time over the told policy / over the best fixed method the profile allows. Length-blind is the full controller on GSM8K (its profile is length-blind already).

| policy | T4 1.7B MultiFieldQA | T4 0.6B MultiFieldQA | T4 4B MultiFieldQA | T4 1.7B HotpotQA | L4 1.7B MultiFieldQA | L40S 1.7B MultiFieldQA | L40S 8B MultiFieldQA | T4 1.7B GSM8K | L40S 8B GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| full | +1.2% / -6.1% | +3.0% / -6.5% | +1.0% / -5.3% | +1.5% / -8.2% | +1.9% / -4.2% | +0.8% / +0.8% | +1.6% / -2.4% | +0.6% / -2.0% | +0.3% / -1.0% |
| no online link | +13.6% / +5.1% | +23.4% / +11.8% | +8.3% / +1.2% | +17.8% / +5.8% | +25.6% / +18.2% | +5.2% / +5.1% | +32.5% / +27.3% | +12.4% / +9.1% | +7.2% / +5.7% |
| no jump reset | +2.8% / -4.7% | +5.4% / -4.3% | +1.9% / -4.4% | +3.4% / -6.6% | +3.1% / -3.0% | +1.0% / +0.9% | +3.0% / -1.1% | +1.5% / -1.2% | +0.8% / -0.5% |
| no re-probing | +3.6% / -4.0% | +5.0% / -4.7% | +2.5% / -3.9% | +4.6% / -5.5% | +4.3% / -2.0% | +0.7% / +0.7% | +3.4% / -0.8% | +0.6% / -2.0% | +0.3% / -1.0% |
| no load estimate | +2.2% / -5.1% | +4.9% / -4.7% | +2.7% / -3.7% | +4.2% / -5.7% | +2.0% / -4.1% | +0.4% / +0.4% | +2.3% / -1.8% | +2.4% / -0.3% | +0.3% / -1.0% |
| no sender estimate | +1.4% / -5.9% | +2.1% / -7.2% | +0.8% / -5.4% | +1.7% / -8.0% | +1.9% / -4.2% | +1.2% / +1.2% | +1.7% / -2.3% | +0.6% / -2.0% | +0.3% / -1.1% |
| length-blind | +4.8% / -2.8% | +6.4% / -3.3% | +4.9% / -1.8% | +5.4% / -4.7% | +5.7% / -0.6% | +3.8% / +3.7% | +5.2% / +1.0% | +0.6% / -2.0% | +0.3% / -1.0% |
| static | +15.1% / +6.4% | +24.7% / +13.1% | +7.9% / +0.7% | +18.6% / +6.4% | +28.2% / +20.7% | +3.8% / +3.8% | +35.3% / +29.9% | +13.4% / +10.1% | +7.2% / +5.7% |
| told | +0.0% / -7.2% | +0.0% / -9.1% | +0.0% / -6.2% | +0.0% / -9.5% | +0.0% / -6.0% | +0.0% / -0.1% | +0.0% / -4.0% | +0.0% / -2.6% | +0.0% / -1.3% |
| oracle | -4.5% / -11.3% | -10.4% / -18.6% | -6.0% / -11.7% | -4.2% / -13.3% | -3.2% / -9.0% | -0.5% / -0.6% | -3.3% / -7.1% | -21.9% / -24.0% | -11.0% / -12.2% |

## Self-calibration (changing schedules, full controller)

Mean seconds per message with the T4's profile as is, rescaled by a calibration at connect (kvnet.controller.calibrated: its fit-half documents in every allowed format) before and after paying the calibration's own time, and with the setup's own profile; the calibration's seconds; and what calibrating saved over a whole schedule (T4's minus calibrated, before paying for it) next to what it cost.

| setup | budget | T4's | calibrated | calibrated, paying for it | own | calibration (s) | saved over a schedule (s) |
|---|---|---|---|---|---|---|---|
| L4 1.7B MultiFieldQA | 0 points | 5.317 | 5.317 | 5.317 | 5.317 | 0.0 | 0.0 |
| L4 1.7B MultiFieldQA | 2 points | 5.317 | 5.317 | 5.317 | 2.888 | 0.0 | 0.0 |
| L4 1.7B MultiFieldQA | 5 points | 2.892 | 2.890 | 3.063 | 2.888 | 24.8 | 0.2 |
| L4 1.7B MultiFieldQA | 10 points | 2.892 | 2.890 | 3.063 | 2.888 | 24.8 | 0.2 |
| L40S 1.7B MultiFieldQA | 0 points | 4.182 | 4.182 | 4.182 | 4.182 | 0.0 | 0.0 |
| L40S 1.7B MultiFieldQA | 2 points | 4.182 | 4.182 | 4.182 | 1.313 | 0.0 | 0.0 |
| L40S 1.7B MultiFieldQA | 5 points | 1.339 | 1.315 | 1.465 | 1.313 | 21.6 | 3.4 |
| L40S 1.7B MultiFieldQA | 10 points | 1.339 | 1.315 | 1.465 | 1.313 | 21.6 | 3.4 |

## Sensitivity at 5 points (full controller, own profile, random changing schedules)

Each cell: mean time over the best fixed method the profile allows / over the told policy. RTT 50 ms keeps the goodputs (a real 50 ms path caps one TCP stream well below them); the load variants replace the GPU's measured slowdown.

| variant | T4 1.7B MultiFieldQA | T4 0.6B MultiFieldQA | T4 4B MultiFieldQA | T4 1.7B HotpotQA | L4 1.7B MultiFieldQA | L40S 1.7B MultiFieldQA | L40S 8B MultiFieldQA | T4 1.7B GSM8K | L40S 8B GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| base | -9.1% / +0.3% | -7.0% / +4.4% | -6.5% / +2.0% | +0.3% / +0.3% | -5.1% / +1.3% | +0.6% / +0.6% | -2.0% / +1.4% | -6.7% / -0.3% | -1.6% / +0.1% |
| RTT 50 ms | -9.0% / +0.4% | -6.7% / +4.6% | -6.5% / +1.9% | +0.3% / +0.3% | -5.1% / +1.3% | +0.5% / +0.6% | -1.6% / +1.7% | -6.7% / -0.3% | -1.6% / +0.1% |
| segments 5-10 | -7.5% / +3.5% | -7.9% / +6.2% | -6.9% / +3.1% | +0.3% / +0.3% | -3.3% / +3.4% | +3.2% / +3.2% | +1.0% / +4.8% | -3.9% / +1.3% | -1.2% / +0.3% |
| segments 50-100 | -9.7% / +0.6% | -7.9% / +3.9% | -7.6% / +1.2% | +0.3% / +0.3% | -5.5% / +1.0% | +0.5% / +0.5% | -2.4% / +1.2% | -6.8% / -0.1% | -1.7% / +0.2% |
| noise 0 | -8.9% / +0.7% | -7.1% / +4.3% | -7.1% / +1.4% | +0.3% / +0.3% | -5.0% / +1.4% | +0.5% / +0.5% | -1.9% / +1.4% | -6.0% / +0.4% | -1.6% / +0.1% |
| noise 0.3 | -8.1% / +1.1% | -6.9% / +4.8% | -6.5% / +1.9% | +0.3% / +0.3% | -5.1% / +1.5% | +0.7% / +0.7% | -1.8% / +1.7% | -6.8% / -0.2% | -1.3% / +0.4% |
| noise 0.5 | -6.9% / +2.0% | -6.4% / +5.5% | -5.3% / +3.2% | +0.3% / +0.3% | -4.5% / +2.4% | +0.5% / +0.5% | -1.0% / +2.7% | -6.1% / +0.8% | +0.1% / +1.8% |
| load: T4's 1.9x | -9.2% / +0.5% | -7.4% / +4.3% | -6.4% / +1.9% | +0.3% / +0.3% | -5.1% / +1.4% | +0.6% / +0.6% | -2.7% / +1.3% | -6.6% / -0.3% | +0.6% / -0.0% |
| no load changes | -8.8% / +1.3% | -5.1% / +1.0% | -7.8% / +1.2% | +0.3% / +0.3% | -2.3% / +1.4% | +0.4% / +0.4% | -0.3% / +1.4% | -7.0% / -0.7% | -1.4% / +0.3% |
