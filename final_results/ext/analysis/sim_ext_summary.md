# Simulation grid: the controller against the best single method, every setup

Written by `python -m kvnet.simgrid` (20 random changing schedules + the first; 10 per sensitivity variant); every number below is in rows.csv. The baseline for a budget is the best fixed method meeting it on the held-out items (chosen afterwards); the controller only has its fit-half profile. 'vs best fixed' = the controller's total time over that method's - 1 (below 0: faster); 'quality' = its mean accuracy or F1 minus that method's (points x 100).

## Setups

| setup | held out / fit | receiver slowdown (re-prefill, answer) | held-out quality per method |
|---|---|---|---|
| T4 1.7B MultiFieldQA, every method | 74 / 74 | 1.84x, 2.03x | notes 0.453, doc_text 0.443, doc_kv 0.443, doc_kv_int8 0.449, doc_kv_int4 0.413, doc_kv_topk 0.363 |
| T4 1.7B HotpotQA, every method | 124 / 126 | 1.84x, 2.03x | notes 0.514, doc_text 0.475, doc_kv 0.475, doc_kv_int8 0.484, doc_kv_int4 0.355, doc_kv_topk 0.367 |
| L4 1.7B MultiFieldQA, every method | 74 / 74 | 1.88x, 1.84x | notes 0.460, doc_text 0.443, doc_kv 0.443, doc_kv_int8 0.451, doc_kv_int4 0.418, doc_kv_topk 0.361 |
| L4 8B MultiFieldQA, every method | 74 / 74 | 1.88x, 1.84x | notes 0.519, doc_text 0.487, doc_kv 0.487, doc_kv_int8 0.497, doc_kv_int4 0.495, doc_kv_topk 0.406 |
| L40S 1.7B MultiFieldQA, every method | 74 / 74 | 1.59x, 1.06x | notes 0.459, doc_text 0.443, doc_kv 0.443, doc_kv_int8 0.449, doc_kv_int4 0.417, doc_kv_topk 0.361 |
| L40S 8B MultiFieldQA, every method | 74 / 74 | 1.59x, 1.06x | notes 0.521, doc_text 0.484, doc_kv 0.484, doc_kv_int8 0.486, doc_kv_int4 0.500, doc_kv_topk 0.405 |

Methods the controller may pick per budget (fit half; own profile):

| setup | 0 points | 2 points | 5 points | 10 points |
|---|---|---|---|---|
| T4 1.7B MultiFieldQA, every method | notes | notes, doc_kv_int8 | notes, doc_text, doc_kv, doc_kv_int8 | notes, doc_text, doc_kv, doc_kv_int8, doc_kv_int4 |
| T4 1.7B HotpotQA, every method | notes | notes | notes | notes, doc_text, doc_kv, doc_kv_int8, doc_kv_topk |
| L4 1.7B MultiFieldQA, every method | notes | notes, doc_text, doc_kv, doc_kv_int8 | notes, doc_text, doc_kv, doc_kv_int8, doc_kv_int4 | notes, doc_text, doc_kv, doc_kv_int8, doc_kv_int4 |
| L4 8B MultiFieldQA, every method | doc_text, doc_kv | doc_text, doc_kv, doc_kv_int8 | doc_text, doc_kv, doc_kv_int8, doc_kv_int4 | notes, doc_text, doc_kv, doc_kv_int8, doc_kv_int4 |
| L40S 1.7B MultiFieldQA, every method | notes | notes, doc_text, doc_kv, doc_kv_int8 | notes, doc_text, doc_kv, doc_kv_int8, doc_kv_int4 | notes, doc_text, doc_kv, doc_kv_int8, doc_kv_int4 |
| L40S 8B MultiFieldQA, every method | doc_text, doc_kv | doc_text, doc_kv, doc_kv_int8 | notes, doc_text, doc_kv, doc_kv_int8, doc_kv_int4 | notes, doc_text, doc_kv, doc_kv_int8, doc_kv_int4 |

## Full controller vs the best fixed method per budget: fixed links

Over one link and load per world (every held-out item once): mean and worst of 'vs best fixed', the mean quality difference to it, then the mean time over the best fixed method among those the controller's own profile allows (the same quality estimates: what choosing per message adds) and over the told policy (the same controller told the true link and load). Where the two halves disagree on which methods are within the budget (small budgets), the first two columns mostly measure that, not the choice.

| setup | profile | 0 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 2 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 5 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 10 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told |
|---|---|---|---|---|---|
| T4 1.7B MultiFieldQA, every method | own | +0.3%, +0.6% / +0.0 / +0.3% / +0.3% | +4.2%, +39.8% / +0.4 / +0.2% / +0.0% | +5.4%, +16.3% / +2.3 / +0.9% / +1.0% | +25.7%, +30.6% / +6.3 / +0.1% / +0.7% |
| T4 1.7B HotpotQA, every method | own | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +98.1%, +168.0% / +3.4 / +0.3% / +0.3% | -19.6%, -7.3% / -9.9 / +0.1% / +0.3% |
| L4 1.7B MultiFieldQA, every method | own | +0.3%, +0.6% / +0.0 / +0.3% / +0.3% | +0.9%, +2.1% / -0.1 / +0.9% / +0.9% | +0.7%, +2.4% / -0.0 / +0.7% / +0.9% | +20.7%, +29.0% / +5.8 / +0.7% / +0.9% |
| L4 1.7B MultiFieldQA, every method | T4's | +0.3%, +0.6% / +0.0 / +0.3% / +0.3% | +18.3%, +99.9% / +0.6 / +0.1% / -0.1% | +5.3%, +14.5% / +2.1 / +1.2% / -3.0% | +21.4%, +29.6% / +6.3 / +1.3% / -1.6% |
| L4 1.7B MultiFieldQA, every method | T4's, calibrated | +0.3%, +0.6% / +0.0 / +0.3% / +0.3% | +27.1%, +122.3% / +0.4 / +7.2% / +5.9% | +17.0%, +23.8% / +2.0 / +12.4% / +12.1% | +37.4%, +43.8% / +5.3 / +14.9% / +14.9% |
| L4 8B MultiFieldQA, every method | own | -37.5%, -11.5% / -3.1 / +0.7% / +0.6% | -41.2%, -14.6% / -2.3 / +0.6% / +0.6% | +0.4%, +2.4% / +0.0 / +0.4% / +0.3% | +0.4%, +2.4% / +0.0 / +0.4% / +0.3% |
| L40S 1.7B MultiFieldQA, every method | own | +0.3%, +0.7% / +0.0 / +0.3% / +0.3% | +0.6%, +1.2% / -0.0 / +0.6% / +0.6% | +0.6%, +6.5% / -0.4 / +0.6% / +0.8% | +9.3%, +26.0% / +3.0 / +0.6% / +0.8% |
| L40S 1.7B MultiFieldQA, every method | T4's | +0.3%, +0.7% / +0.0 / +0.3% / +0.3% | +75.4%, +230.1% / +0.8 / +0.3% / -0.1% | +3.6%, +10.9% / +0.9 / +3.1% / -20.3% | +14.7%, +33.0% / +4.3 / +5.7% / -15.9% |
| L40S 1.7B MultiFieldQA, every method | T4's, calibrated | +0.3%, +0.7% / +0.0 / +0.3% / +0.3% | +93.6%, +281.9% / +0.6 / +10.2% / +8.0% | +22.6%, +31.9% / +0.7 / +21.9% / +21.6% | +38.6%, +49.7% / +2.9 / +28.1% / +27.5% |
| L40S 8B MultiFieldQA, every method | own | -49.5%, -43.7% / -3.8 / +0.6% / +0.6% | -51.8%, -43.6% / -3.7 / +0.6% / +0.6% | +0.8%, +2.0% / -0.2 / +0.8% / +0.7% | +0.8%, +2.0% / -0.2 / +0.8% / +0.7% |

## Full controller vs the best fixed method per budget: changing

Over the first and the random changing schedules: mean and worst of 'vs best fixed', the mean quality difference to it, then the mean time over the best fixed method among those the controller's own profile allows (the same quality estimates: what choosing per message adds) and over the told policy (the same controller told the true link and load). Where the two halves disagree on which methods are within the budget (small budgets), the first two columns mostly measure that, not the choice.

| setup | profile | 0 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 2 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 5 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told | 10 points: vs best fixed (mean, worst) / quality / vs best allowed / vs told |
|---|---|---|---|---|---|
| T4 1.7B MultiFieldQA, every method | own | +0.3%, +0.4% / +0.0 / +0.3% / +0.3% | +0.6%, +10.3% / -0.0 / +0.1% / -0.1% | +2.8%, +8.1% / +2.8 / -2.6% / +1.1% | +25.2%, +27.7% / +6.6 / -1.8% / +0.7% |
| T4 1.7B HotpotQA, every method | own | +0.3%, +0.4% / +0.0 / +0.3% / +0.3% | +0.3%, +0.4% / +0.0 / +0.3% / +0.3% | +88.9%, +136.3% / +2.9 / +0.3% / +0.3% | -22.8%, -16.8% / -10.0 / +0.1% / +0.3% |
| L4 1.7B MultiFieldQA, every method | own | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | -4.5%, +0.9% / -0.0 / -4.5% / +1.5% | -3.5%, +0.7% / +0.5 / -3.5% / +1.3% | +18.0%, +27.5% / +6.4 / -3.5% / +1.3% |
| L4 1.7B MultiFieldQA, every method | T4's | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +10.5%, +53.2% / +0.4 / -0.7% / +0.2% | +1.9%, +8.6% / +2.3 / -3.9% / -1.6% | +18.6%, +28.5% / +6.8 / -3.1% / -1.0% |
| L4 1.7B MultiFieldQA, every method | T4's, calibrated | +0.3%, +0.5% / +0.0 / +0.3% / +0.3% | +14.8%, +64.9% / +0.4 / +3.1% / +3.1% | +7.2%, +14.2% / +2.4 / +1.1% / +7.1% | +26.3%, +39.8% / +5.9 / +3.3% / +8.0% |
| L4 8B MultiFieldQA, every method | own | -39.2%, -29.7% / -3.1 / -5.4% / +1.3% | -43.0%, -34.8% / -2.3 / -1.7% / +0.9% | +0.2%, +0.8% / +0.0 / +0.2% / +0.2% | +0.2%, +0.8% / +0.0 / +0.2% / +0.2% |
| L40S 1.7B MultiFieldQA, every method | own | +0.3%, +0.4% / +0.0 / +0.3% / +0.3% | +0.8%, +4.3% / +0.0 / +0.8% / +1.1% | +0.5%, +5.8% / -0.6 / +0.5% / +1.5% | +4.0%, +20.1% / +1.8 / +0.5% / +1.5% |
| L40S 1.7B MultiFieldQA, every method | T4's | +0.3%, +0.4% / +0.0 / +0.3% / +0.3% | +70.1%, +166.6% / +0.6 / -1.2% / +0.4% | +2.8%, +6.3% / +0.0 / +2.8% / -21.9% | +6.6%, +24.9% / +1.9 / +3.0% / -16.5% |
| L40S 1.7B MultiFieldQA, every method | T4's, calibrated | +0.3%, +0.4% / +0.0 / +0.3% / +0.3% | +79.2%, +193.0% / +0.6 / +3.9% / +3.9% | +11.2%, +13.9% / +0.1 / +11.2% / +11.3% | +18.8%, +40.0% / +1.6 / +14.7% / +15.0% |
| L40S 8B MultiFieldQA, every method | own | -49.7%, -46.9% / -3.7 / -1.1% / +1.3% | -52.1%, -47.5% / -3.7 / -3.7% / +1.9% | -4.1%, +1.4% / +0.1 / -4.1% / +1.2% | -4.1%, +1.4% / +0.1 / -4.1% / +1.2% |

## Ablations at 0 points (changing schedules, own profile)

Each cell: mean time over the told policy / over the best fixed method the profile allows. Length-blind is the full controller on GSM8K (its profile is length-blind already).

| policy | T4 1.7B MultiFieldQA, every method | T4 1.7B HotpotQA, every method | L4 1.7B MultiFieldQA, every method | L4 8B MultiFieldQA, every method | L40S 1.7B MultiFieldQA, every method | L40S 8B MultiFieldQA, every method |
|---|---|---|---|---|---|---|
| full | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +1.3% / -5.4% | +0.3% / +0.3% | +1.3% / -1.1% |
| no online link | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +10.4% / +2.7% | +0.0% / +0.0% | +24.6% / +21.6% |
| no jump reset | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +2.4% / -4.4% | +0.3% / +0.3% | +2.1% / -0.3% |
| no re-probing | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +3.3% / -3.7% | +0.0% / +0.0% | +2.3% / -0.2% |
| no load estimate | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +2.9% / -3.9% | +0.3% / +0.3% | +1.5% / -0.9% |
| no sender estimate | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +1.2% / -5.5% | +0.3% / +0.3% | +1.2% / -1.3% |
| length-blind | +0.3% / +0.3% | +0.3% / +0.3% | +0.3% / +0.3% | +3.5% / -3.4% | +0.3% / +0.3% | +5.3% / +2.7% |
| static | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +10.3% / +2.6% | +0.0% / +0.0% | +35.1% / +31.9% |
| told | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / -6.6% | +0.0% / +0.0% | +0.0% / -2.4% |
| oracle | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | -0.1% / -6.7% | +0.0% / +0.0% | -0.4% / -2.8% |

## Ablations at 2 points (changing schedules, own profile)

Each cell: mean time over the told policy / over the best fixed method the profile allows. Length-blind is the full controller on GSM8K (its profile is length-blind already).

| policy | T4 1.7B MultiFieldQA, every method | T4 1.7B HotpotQA, every method | L4 1.7B MultiFieldQA, every method | L4 8B MultiFieldQA, every method | L40S 1.7B MultiFieldQA, every method | L40S 8B MultiFieldQA, every method |
|---|---|---|---|---|---|---|
| full | -0.1% / +0.1% | +0.3% / +0.3% | +1.5% / -4.5% | +0.9% / -1.7% | +1.1% / +0.8% | +1.9% / -3.7% |
| no online link | -0.1% / +0.0% | +0.0% / +0.0% | +13.4% / +6.6% | +3.6% / +0.9% | +12.4% / +12.0% | +18.3% / +11.8% |
| no jump reset | -0.1% / +0.1% | +0.3% / +0.3% | +2.8% / -3.3% | +1.4% / -1.2% | +1.7% / +1.4% | +3.4% / -2.3% |
| no re-probing | -0.1% / +0.1% | +0.0% / +0.0% | +3.6% / -2.6% | +1.7% / -0.9% | +0.8% / +0.5% | +4.4% / -1.4% |
| no load estimate | +0.0% / +0.2% | +0.3% / +0.3% | +3.2% / -2.8% | +0.8% / -1.8% | +0.8% / +0.4% | +2.0% / -3.5% |
| no sender estimate | +0.2% / +0.3% | +0.3% / +0.3% | +1.5% / -4.5% | +0.7% / -1.9% | +1.0% / +0.7% | +1.9% / -3.7% |
| length-blind | -0.1% / +0.1% | +0.3% / +0.3% | +6.2% / -0.1% | +4.8% / +2.1% | +4.4% / +4.0% | +7.3% / +1.4% |
| static | +0.2% / +0.4% | +0.0% / +0.0% | +22.7% / +15.4% | +9.5% / +6.4% | +5.8% / +5.4% | +19.6% / +13.1% |
| told | +0.0% / +0.2% | +0.0% / +0.0% | +0.0% / -5.9% | +0.0% / -2.5% | +0.0% / -0.3% | +0.0% / -5.5% |
| oracle | -4.6% / -4.4% | +0.0% / +0.0% | -3.3% / -8.9% | -1.1% / -3.6% | -0.6% / -0.9% | -0.0% / -5.5% |

## Ablations at 5 points (changing schedules, own profile)

Each cell: mean time over the told policy / over the best fixed method the profile allows. Length-blind is the full controller on GSM8K (its profile is length-blind already).

| policy | T4 1.7B MultiFieldQA, every method | T4 1.7B HotpotQA, every method | L4 1.7B MultiFieldQA, every method | L4 8B MultiFieldQA, every method | L40S 1.7B MultiFieldQA, every method | L40S 8B MultiFieldQA, every method |
|---|---|---|---|---|---|---|
| full | +1.1% / -2.6% | +0.3% / +0.3% | +1.3% / -3.5% | +0.2% / +0.2% | +1.5% / +0.5% | +1.2% / -4.1% |
| no online link | +8.6% / +4.3% | +0.0% / +0.0% | +12.4% / +6.6% | +0.2% / +0.2% | +19.7% / +18.4% | +9.7% / +3.7% |
| no jump reset | +2.0% / -1.8% | +0.3% / +0.3% | +2.2% / -2.7% | +0.3% / +0.3% | +2.5% / +1.4% | +2.1% / -3.3% |
| no re-probing | +1.9% / -2.0% | +0.0% / +0.0% | +1.7% / -3.2% | +0.2% / +0.2% | +1.3% / +0.2% | +2.8% / -2.7% |
| no load estimate | +1.8% / -2.0% | +0.3% / +0.3% | +2.9% / -2.0% | +0.4% / +0.4% | +0.7% / -0.3% | +2.7% / -2.7% |
| no sender estimate | +1.1% / -2.7% | +0.3% / +0.3% | +1.3% / -3.5% | +0.2% / +0.2% | +1.7% / +0.6% | +1.2% / -4.1% |
| length-blind | +7.1% / +3.1% | +0.3% / +0.3% | +7.1% / +2.0% | +7.5% / +7.6% | +4.8% / +3.7% | +6.2% / +0.6% |
| static | +11.1% / +6.6% | +0.0% / +0.0% | +11.7% / +6.0% | +0.1% / +0.2% | +17.2% / +16.0% | +9.5% / +3.4% |
| told | +0.0% / -3.7% | +0.0% / +0.0% | +0.0% / -4.7% | +0.0% / +0.0% | +0.0% / -1.0% | +0.0% / -5.3% |
| oracle | -3.6% / -7.2% | +0.0% / +0.0% | -6.2% / -10.7% | -0.8% / -0.8% | -5.1% / -6.1% | -3.3% / -8.4% |

## Ablations at 10 points (changing schedules, own profile)

Each cell: mean time over the told policy / over the best fixed method the profile allows. Length-blind is the full controller on GSM8K (its profile is length-blind already).

| policy | T4 1.7B MultiFieldQA, every method | T4 1.7B HotpotQA, every method | L4 1.7B MultiFieldQA, every method | L4 8B MultiFieldQA, every method | L40S 1.7B MultiFieldQA, every method | L40S 8B MultiFieldQA, every method |
|---|---|---|---|---|---|---|
| full | +0.7% / -1.8% | +0.3% / +0.1% | +1.3% / -3.5% | +0.2% / +0.2% | +1.5% / +0.5% | +1.2% / -4.1% |
| no online link | +4.5% / +1.9% | +0.3% / +0.2% | +12.4% / +6.6% | +0.2% / +0.2% | +19.7% / +18.4% | +9.7% / +3.7% |
| no jump reset | +1.1% / -1.5% | +0.2% / +0.1% | +2.2% / -2.7% | +0.3% / +0.3% | +2.5% / +1.4% | +2.1% / -3.3% |
| no re-probing | +0.8% / -1.8% | +0.3% / +0.1% | +1.7% / -3.2% | +0.2% / +0.2% | +1.3% / +0.2% | +2.8% / -2.7% |
| no load estimate | +1.5% / -1.0% | +0.5% / +0.3% | +2.9% / -2.0% | +0.4% / +0.4% | +0.7% / -0.3% | +2.7% / -2.7% |
| no sender estimate | +0.7% / -1.9% | +0.3% / +0.1% | +1.3% / -3.5% | +0.2% / +0.2% | +1.7% / +0.6% | +1.2% / -4.1% |
| length-blind | +6.4% / +3.7% | +9.0% / +8.8% | +7.1% / +2.0% | +7.5% / +7.6% | +4.8% / +3.7% | +6.2% / +0.6% |
| static | +9.6% / +6.7% | +0.7% / +0.6% | +11.7% / +6.0% | +0.1% / +0.2% | +17.2% / +16.0% | +9.5% / +3.4% |
| told | +0.0% / -2.5% | +0.0% / -0.1% | +0.0% / -4.7% | +0.0% / +0.0% | +0.0% / -1.0% | +0.0% / -5.3% |
| oracle | -5.9% / -8.2% | -1.3% / -1.4% | -6.2% / -10.7% | -2.0% / -1.9% | -5.1% / -6.1% | -3.3% / -8.4% |

## Self-calibration (changing schedules, full controller)

Mean seconds per message with the T4's profile as is, rescaled by a calibration at connect (kvnet.controller.calibrated: its fit-half documents in every allowed format) before and after paying the calibration's own time, and with the setup's own profile; the calibration's seconds; and what calibrating saved over a whole schedule (T4's minus calibrated, before paying for it) next to what it cost.

| setup | budget | T4's | calibrated | calibrated, paying for it | own | calibration (s) | saved over a schedule (s) |
|---|---|---|---|---|---|---|---|
| L4 1.7B MultiFieldQA, every method | 0 points | 5.129 | 5.129 | 5.129 | 5.129 | 0.0 | 0.0 |
| L4 1.7B MultiFieldQA, every method | 2 points | 3.233 | 3.264 | 3.359 | 2.789 | 13.7 | -4.4 |
| L4 1.7B MultiFieldQA, every method | 5 points | 2.806 | 2.799 | 2.950 | 2.658 | 21.7 | 1.0 |
| L4 1.7B MultiFieldQA, every method | 10 points | 2.670 | 2.673 | 2.844 | 2.658 | 24.6 | -0.4 |
| L40S 1.7B MultiFieldQA, every method | 0 points | 3.995 | 3.995 | 3.995 | 3.995 | 0.0 | 0.0 |
| L40S 1.7B MultiFieldQA, every method | 2 points | 2.196 | 2.232 | 2.313 | 1.303 | 11.6 | -5.3 |
| L40S 1.7B MultiFieldQA, every method | 5 points | 1.328 | 1.307 | 1.437 | 1.298 | 18.7 | 3.0 |
| L40S 1.7B MultiFieldQA, every method | 10 points | 1.331 | 1.334 | 1.481 | 1.298 | 21.3 | -0.4 |

## Sensitivity at 5 points (full controller, own profile, random changing schedules)

Each cell: mean time over the best fixed method the profile allows / over the told policy. RTT 50 ms keeps the goodputs (a real 50 ms path caps one TCP stream well below them); the load variants replace the GPU's measured slowdown.

| variant | T4 1.7B MultiFieldQA, every method | T4 1.7B HotpotQA, every method | L4 1.7B MultiFieldQA, every method | L4 8B MultiFieldQA, every method | L40S 1.7B MultiFieldQA, every method | L40S 8B MultiFieldQA, every method |
|---|---|---|---|---|---|---|
| base | -1.9% / +1.1% | +0.3% / +0.3% | -4.0% / +1.3% | +0.6% / +0.6% | +0.3% / +1.2% | -6.2% / +1.3% |
| RTT 50 ms | -2.0% / +0.9% | +0.3% / +0.3% | -3.6% / +1.7% | +0.6% / +0.6% | +0.3% / +1.2% | -6.2% / +1.2% |
| segments 5-10 | -0.6% / +3.0% | +0.3% / +0.3% | -2.6% / +3.5% | +0.8% / +0.8% | +2.0% / +4.1% | -4.8% / +3.3% |
| segments 50-100 | -2.3% / +0.7% | +0.3% / +0.3% | -4.8% / +0.9% | +0.5% / +0.5% | +0.2% / +0.8% | -6.8% / +1.0% |
| noise 0 | -2.0% / +1.0% | +0.3% / +0.3% | -4.2% / +1.2% | +0.6% / +0.6% | +0.3% / +1.2% | -6.5% / +1.2% |
| noise 0.3 | -1.7% / +1.2% | +0.3% / +0.3% | -3.1% / +2.1% | +0.8% / +0.9% | +0.3% / +1.3% | -5.7% / +1.6% |
| noise 0.5 | -0.4% / +2.4% | +0.3% / +0.3% | -2.3% / +2.7% | +1.3% / +1.3% | +0.5% / +1.6% | -4.5% / +2.5% |
| load: T4's 1.9x | -1.8% / +0.8% | +0.3% / +0.3% | -3.9% / +1.4% | +0.6% / +0.6% | -0.5% / +0.8% | -4.7% / +1.7% |
| no load changes | -5.6% / +1.3% | +0.3% / +0.3% | -5.5% / +1.7% | +0.5% / +0.5% | +0.8% / +1.0% | -7.3% / +1.4% |
