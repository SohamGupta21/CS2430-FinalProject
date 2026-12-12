# The ext runs: every method, both tasks, per GPU pair

Written by `python -m kvnet.analyze.ext` from T4 (results/ext_raw), L4 (results/ext_raw_l4), L40S (results/ext_raw_l40s); every number below is in a CSV next to this file. GPUs in the rows: L4, L40S, T4.


## The controller live against the best single method within its budget

Per pair, task, profile and condition: the controller's mean seconds per message (GSM8K idle: its picks replayed on the compute pass, like for like; live e2e beside it) against the fastest method whose held-out quality is within the budget of the best's, on the same items (n paired). vs best fixed = total time over that method's - 1 (below 0: the controller is faster); gap = mean seconds per message with its 95% bootstrap interval; quality = the controller's mean F1 or accuracy and the best fixed method's on those items. 'not measured' lists allowed methods without a fixed run at that condition (left out of the baseline). delivered = what the link gave the controller's transfers and the baseline's (median Gbps, transfers of 1 MB and up; GSM8K idle: the baseline's is the bandwidth pass's fit, the replay's link): the two should match.

| pair | task | model | profile | link | receiver | n / paired | picks | controller s | best fixed (s) | vs best fixed | gap s (95% CI) | quality: controller / best | oracle s | delivered Gbps: controller / baseline | not measured |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T4 | documents | Qwen3-1.7B | own | unshaped, RTT 2 ms | none | 74 / 74 | doc_kv_int8:59 doc_kv:13 doc_text:2 | 3.52 | doc_kv_int8 3.44 | +2.5% | +0.09 (+0.03 to +0.18) | 0.448 / 0.449 | 3.25 | 12.87 / 14.32 | - |
| T4 | documents | Qwen3-1.7B | own | unshaped, RTT 2 ms | prefill-loop | 74 / 74 | doc_kv_int8:52 doc_kv:22 | 4.74 | doc_kv_int8 4.73 | +0.1% | +0.00 (-0.04 to +0.06) | 0.448 / 0.449 | 4.46 | 15.19 / 12.04 | notes |
| T4 | documents | Qwen3-1.7B | own | 10 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 4.80 | doc_text 4.77 | +0.7% | +0.03 (+0.02 to +0.05) | 0.443 / 0.443 | 4.52 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| T4 | documents | Qwen3-1.7B | own | 100 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 4.77 | doc_text 4.75 | +0.4% | +0.02 (+0.01 to +0.03) | 0.443 / 0.443 | 4.50 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| T4 | documents | Qwen3-1.7B | own | 1000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 4.77 | doc_text 4.73 | +1.0% | +0.05 (+0.03 to +0.07) | 0.443 / 0.443 | 4.45 | - / 0.99 | - |
| T4 | documents | Qwen3-1.7B | own | 2000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:57 doc_kv_int8:17 | 4.70 | doc_kv_int4 4.26 | +10.5% | +0.45 (+0.31 to +0.60) | 0.447 / 0.413 | 4.08 | 1.98 / 1.98 | - |
| T4 | documents | Qwen3-1.7B | own | 4000 Mbps, RTT 2 ms | none | 74 / 74 | doc_kv_int8:71 doc_text:3 | 4.07 | doc_kv_int4 3.81 | +6.8% | +0.26 (+0.12 to +0.39) | 0.449 / 0.413 | 3.65 | 3.97 / 3.96 | - |
| T4 | documents | Qwen3-1.7B | own | 4000 Mbps, RTT 2 ms | prefill-loop | 74 / 74 | doc_kv_int8:72 doc_text:2 | 5.41 | doc_kv_int4 5.27 | +2.8% | +0.15 (-0.12 to +0.40) | 0.449 / 0.413 | 4.88 | 3.97 / 3.96 | notes |
| T4 | GSM8K | Qwen3-1.7B | own | unshaped, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 21.76 (live 20.82) | kv_drop_critic 21.76 | +0.0% | +0.00 (+0.00 to +0.00) | 0.910 / 0.910 | 18.42 | 3.49 / 3.43 | - |
| T4 | GSM8K | Qwen3-1.7B | own | unshaped, RTT 2 ms | prefill-loop | 40 / 40 | kv_drop_critic:40 | 32.66 | kv_drop_critic 32.68 | -0.0% | -0.01 (-0.03 to +0.01) | 0.900 / 0.900 | 29.03 | 3.49 / 4.51 | text kv_drop_planner |
| T4 | GSM8K | Qwen3-1.7B | own | 10 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_prompts:76 kv_topk:24 | 44.01 (live 42.45) | kv_drop_prompts 42.91 | +2.6% | +1.10 (-1.38 to +3.23) | 0.870 / 0.880 | 36.00 | 0.01 / 0.01 | - |
| T4 | GSM8K | Qwen3-1.7B | own | 100 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 25.08 (live 24.16) | kv_drop_critic 25.08 | +0.0% | +0.00 (+0.00 to +0.00) | 0.910 / 0.910 | 21.64 | 0.10 / 0.10 | - |
| T4 | GSM8K | Qwen3-1.7B | own | 1000 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 22.03 (live 21.08) | kv_drop_critic 22.03 | +0.0% | +0.00 (+0.00 to +0.00) | 0.910 / 0.910 | 18.69 | 0.91 / 0.91 | - |
| L4 | documents | Qwen3-1.7B | T4's | unshaped, RTT 2 ms | none | 74 / 74 | doc_kv_int8:56 doc_text:17 doc_kv:1 | 2.24 | doc_kv_int4 2.07 | +8.3% | +0.17 (+0.07 to +0.27) | 0.450 / 0.418 | 1.97 | 9.73 / 9.74 | - |
| L4 | documents | Qwen3-1.7B | T4's | unshaped, RTT 2 ms | prefill-loop | 74 / 74 | doc_kv_int8:70 doc_kv:4 | 3.02 | doc_kv_int4 2.94 | +2.6% | +0.08 (-0.12 to +0.25) | 0.450 / 0.418 | 2.72 | 9.75 / 9.63 | notes |
| L4 | documents | Qwen3-1.7B | T4's | 10 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.49 | doc_text 2.49 | +0.1% | +0.00 (-0.01 to +0.02) | 0.443 / 0.443 | 2.43 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L4 | documents | Qwen3-1.7B | T4's | 100 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.47 | doc_text 2.47 | +0.0% | +0.00 (-0.01 to +0.01) | 0.443 / 0.443 | 2.41 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L4 | documents | Qwen3-1.7B | T4's | 1000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.47 | doc_text 2.43 | +1.5% | +0.04 (+0.03 to +0.05) | 0.443 / 0.443 | 2.37 | - / 0.99 | - |
| L4 | documents | Qwen3-1.7B | T4's | 2000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.46 | doc_text 2.44 | +0.9% | +0.02 (+0.02 to +0.03) | 0.443 / 0.443 | 2.35 | - / 1.98 | - |
| L4 | documents | Qwen3-1.7B | T4's | 4000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:52 doc_kv_int8:22 | 2.54 | doc_kv_int4 2.34 | +8.2% | +0.19 (+0.09 to +0.29) | 0.443 / 0.418 | 2.22 | 3.97 / 3.97 | - |
| L4 | documents | Qwen3-1.7B | T4's | 4000 Mbps, RTT 2 ms | prefill-loop | 74 / 74 | doc_kv_int8:60 doc_text:14 | 3.55 | doc_kv_int4 3.22 | +10.3% | +0.33 (+0.14 to +0.51) | 0.450 / 0.418 | 3.07 | 3.97 / 3.97 | notes |
| L4 | documents | Qwen3-1.7B | T4's | 8000 Mbps, RTT 2 ms | none | 74 / 74 | doc_kv_int8:52 doc_text:22 | 2.32 | doc_kv_int4 2.11 | +9.5% | +0.20 (+0.10 to +0.29) | 0.450 / 0.418 | 2.02 | 7.88 / 7.87 | - |
| L4 | documents | Qwen3-1.7B | T4's, calibrated | unshaped, RTT 2 ms | none | 74 / 74 | doc_kv_int8:71 doc_text:3 | 2.21 | doc_kv_int4 2.07 | +6.6% | +0.14 (+0.03 to +0.23) | 0.451 / 0.418 | 1.97 | 9.73 / 9.74 | - |
| L4 | documents | Qwen3-1.7B | T4's, calibrated | unshaped, RTT 2 ms | prefill-loop | 74 / 74 | doc_kv_int8:71 doc_text:3 | 3.06 | doc_kv_int4 2.94 | +3.9% | +0.11 (-0.09 to +0.30) | 0.451 / 0.418 | 2.72 | 9.72 / 9.63 | notes |
| L4 | documents | Qwen3-1.7B | T4's, calibrated | 10 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.50 | doc_text 2.49 | +0.5% | +0.01 (+0.00 to +0.03) | 0.443 / 0.443 | 2.43 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L4 | documents | Qwen3-1.7B | T4's, calibrated | 100 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.49 | doc_text 2.47 | +0.8% | +0.02 (+0.01 to +0.03) | 0.443 / 0.443 | 2.41 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L4 | documents | Qwen3-1.7B | T4's, calibrated | 1000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.47 | doc_text 2.43 | +1.6% | +0.04 (+0.03 to +0.05) | 0.443 / 0.443 | 2.37 | - / 0.99 | - |
| L4 | documents | Qwen3-1.7B | T4's, calibrated | 2000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.48 | doc_text 2.44 | +1.7% | +0.04 (+0.03 to +0.05) | 0.443 / 0.443 | 2.35 | - / 1.98 | - |
| L4 | documents | Qwen3-1.7B | T4's, calibrated | 4000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:65 doc_kv_int8:9 | 2.51 | doc_kv_int4 2.34 | +7.2% | +0.17 (+0.06 to +0.27) | 0.443 / 0.418 | 2.22 | 3.97 / 3.97 | - |
| L4 | documents | Qwen3-1.7B | T4's, calibrated | 4000 Mbps, RTT 2 ms | prefill-loop | 74 / 74 | doc_kv_int8:56 doc_text:18 | 3.55 | doc_kv_int4 3.22 | +10.2% | +0.33 (+0.14 to +0.50) | 0.451 / 0.418 | 3.07 | 3.97 / 3.97 | notes |
| L4 | documents | Qwen3-1.7B | T4's, calibrated | 8000 Mbps, RTT 2 ms | none | 74 / 74 | doc_kv_int8:48 doc_text:26 | 2.32 | doc_kv_int4 2.11 | +9.5% | +0.20 (+0.10 to +0.29) | 0.450 / 0.418 | 2.02 | 7.85 / 7.87 | - |
| L4 | GSM8K | Qwen3-1.7B | T4's | 1000 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 18.24 (live 18.30) | kv_latent_only 27.78 | -34.3% | -9.53 (-12.09 to -6.67) | 0.840 / 0.870 | 24.16 | 0.93 / 0.93 | - |
| L4 | GSM8K | Qwen3-1.7B | T4's, calibrated | unshaped, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 17.97 (live 17.97) | kv_latent_only 27.77 | -35.3% | -9.79 (-12.35 to -6.92) | 0.840 / 0.870 | 24.14 | 3.80 / 3.67 | - |
| L4 | GSM8K | Qwen3-1.7B | T4's, calibrated | unshaped, RTT 2 ms | prefill-loop | 40 / 40 | kv_drop_critic:40 | 32.13 | kv_drop_prompts 48.52 | -33.8% | -16.38 (-25.28 to -9.02) | 0.850 / 0.850 | 43.95 | 3.79 / 3.87 | text |
| L4 | GSM8K | Qwen3-1.7B | T4's, calibrated | 10 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_prompts:100 | 31.72 (live 31.60) | kv_latent_only 29.06 | +9.2% | +2.66 (-0.13 to +5.92) | 0.870 / 0.870 | 26.28 | 0.01 / 0.01 | - |
| L4 | GSM8K | Qwen3-1.7B | T4's, calibrated | 100 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 21.29 (live 21.26) | kv_latent_only 27.89 | -23.7% | -6.61 (-9.18 to -3.77) | 0.840 / 0.870 | 24.37 | 0.10 / 0.10 | - |
| L4 | GSM8K | Qwen3-1.7B | T4's, calibrated | 1000 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 18.24 (live 18.25) | kv_latent_only 27.78 | -34.3% | -9.53 (-12.09 to -6.67) | 0.840 / 0.870 | 24.16 | 0.93 / 0.93 | - |
| L40S | documents | Qwen3-1.7B | T4's | unshaped, RTT 2 ms | none | 74 / 74 | doc_text:52 doc_kv:12 doc_kv_int8:10 | 1.32 | doc_text 1.23 | +6.8% | +0.08 (+0.03 to +0.16) | 0.443 / 0.443 | 1.12 | 17.16 / 15.64 | - |
| L40S | documents | Qwen3-1.7B | T4's | unshaped, RTT 2 ms | prefill-loop | 74 / 74 | doc_text:48 doc_kv:18 doc_kv_int8:8 | 1.45 | doc_kv_int4 1.29 | +12.3% | +0.16 (+0.05 to +0.28) | 0.443 / 0.417 | 1.19 | 18.42 / 18.15 | notes |
| L40S | documents | Qwen3-1.7B | T4's | 10 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.25 | doc_text 1.24 | +0.7% | +0.01 (+0.00 to +0.02) | 0.443 / 0.443 | 1.24 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L40S | documents | Qwen3-1.7B | T4's | 100 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.23 | doc_text 1.22 | +0.6% | +0.01 (+0.00 to +0.01) | 0.443 / 0.443 | 1.22 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L40S | documents | Qwen3-1.7B | T4's | 1000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.23 | doc_text 1.23 | +0.5% | +0.01 (-0.00 to +0.02) | 0.443 / 0.443 | 1.22 | - / 0.99 | - |
| L40S | documents | Qwen3-1.7B | T4's | 2000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.24 | doc_text 1.23 | +1.0% | +0.01 (+0.01 to +0.02) | 0.443 / 0.443 | 1.21 | - / 1.98 | - |
| L40S | documents | Qwen3-1.7B | T4's | 4000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:70 doc_kv_int8:4 | 1.28 | doc_text 1.23 | +4.6% | +0.06 (+0.02 to +0.11) | 0.443 / 0.443 | 1.18 | 3.97 / 3.97 | - |
| L40S | documents | Qwen3-1.7B | T4's | 8000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:54 doc_kv_int8:20 | 1.31 | doc_text 1.23 | +6.5% | +0.08 (+0.05 to +0.12) | 0.443 / 0.443 | 1.15 | 7.92 / 7.93 | - |
| L40S | documents | Qwen3-1.7B | T4's | 8000 Mbps, RTT 2 ms | prefill-loop | 74 / 74 | doc_text:54 doc_kv_int8:20 | 1.46 | doc_text 1.40 | +4.3% | +0.06 (+0.03 to +0.09) | 0.443 / 0.443 | 1.29 | 7.92 / 7.93 | notes |
| L40S | documents | Qwen3-1.7B | T4's | 16000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:52 doc_kv:12 doc_kv_int8:10 | 1.27 | doc_text 1.23 | +4.0% | +0.05 (+0.03 to +0.07) | 0.443 / 0.443 | 1.12 | 15.69 / 15.69 | - |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | unshaped, RTT 2 ms | none | 74 / 74 | doc_kv_int8:38 doc_text:36 | 1.26 | doc_text 1.23 | +2.4% | +0.03 (+0.01 to +0.05) | 0.446 / 0.443 | 1.12 | 18.90 / 15.64 | - |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | unshaped, RTT 2 ms | prefill-loop | 74 / 74 | doc_text:57 doc_kv_int8:17 | 1.40 | doc_kv_int4 1.29 | +8.6% | +0.11 (+0.01 to +0.21) | 0.444 / 0.417 | 1.19 | 19.61 / 18.15 | notes |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | 10 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.27 | doc_text 1.24 | +2.3% | +0.03 (+0.02 to +0.04) | 0.443 / 0.443 | 1.24 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | 100 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.23 | doc_text 1.22 | +1.1% | +0.01 (+0.01 to +0.02) | 0.443 / 0.443 | 1.22 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | 1000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.24 | doc_text 1.23 | +1.6% | +0.02 (+0.01 to +0.03) | 0.443 / 0.443 | 1.22 | - / 0.99 | - |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | 2000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.23 | doc_text 1.23 | +0.6% | +0.01 (+0.00 to +0.01) | 0.443 / 0.443 | 1.21 | - / 1.98 | - |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | 4000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.23 | doc_text 1.23 | +0.6% | +0.01 (+0.00 to +0.01) | 0.443 / 0.443 | 1.18 | - / 3.97 | - |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | 8000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 1.24 | doc_text 1.23 | +1.1% | +0.01 (+0.01 to +0.02) | 0.443 / 0.443 | 1.15 | - / 7.93 | - |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | 8000 Mbps, RTT 2 ms | prefill-loop | 74 / 74 | doc_text:73 doc_kv_int8:1 | 1.42 | doc_text 1.40 | +1.5% | +0.02 (+0.01 to +0.04) | 0.443 / 0.443 | 1.29 | 7.93 / 7.93 | notes |
| L40S | documents | Qwen3-1.7B | T4's, calibrated | 16000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:51 doc_kv_int8:23 | 1.27 | doc_text 1.23 | +3.7% | +0.05 (+0.02 to +0.08) | 0.447 / 0.443 | 1.12 | 15.77 / 15.69 | - |
| L40S | documents | Qwen3-8B | own | unshaped, RTT 2 ms | none | 74 / 74 | doc_kv_int4:71 doc_text:3 | 2.01 | doc_kv_int4 1.93 | +4.6% | +0.09 (+0.05 to +0.14) | 0.500 / 0.500 | 1.91 | 18.28 / 19.38 | - |
| L40S | documents | Qwen3-8B | own | 10 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.65 | doc_text 2.62 | +1.0% | +0.03 (+0.01 to +0.04) | 0.484 / 0.484 | 2.56 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L40S | documents | Qwen3-8B | own | 100 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.61 | doc_text 2.59 | +1.0% | +0.03 (+0.02 to +0.03) | 0.484 / 0.484 | 2.53 | - / - | doc_kv doc_kv_int8 doc_kv_int4 |
| L40S | documents | Qwen3-8B | own | 2000 Mbps, RTT 2 ms | none | 74 / 74 | doc_text:74 | 2.60 | doc_text 2.56 | +1.5% | +0.04 (+0.03 to +0.05) | 0.484 / 0.484 | 2.45 | - / 1.98 | - |
| L40S | documents | Qwen3-8B | own | 4000 Mbps, RTT 2 ms | none | 74 / 74 | doc_kv_int4:62 doc_text:12 | 2.45 | doc_kv_int4 2.40 | +2.1% | +0.05 (+0.03 to +0.07) | 0.499 / 0.500 | 2.33 | 3.97 / 3.97 | - |
| L40S | documents | Qwen3-8B | own | 8000 Mbps, RTT 2 ms | none | 74 / 74 | doc_kv_int4:70 doc_text:4 | 2.15 | doc_kv_int4 2.09 | +2.9% | +0.06 (+0.03 to +0.10) | 0.498 / 0.500 | 2.07 | 7.93 / 7.93 | - |
| L40S | documents | Qwen3-8B | own | 16000 Mbps, RTT 2 ms | none | 74 / 74 | doc_kv_int4:71 doc_text:3 | 2.00 | doc_kv_int4 1.95 | +2.7% | +0.05 (+0.03 to +0.09) | 0.500 / 0.500 | 1.93 | 15.77 / 15.71 | - |
| L40S | GSM8K | Qwen3-1.7B | T4's | 1000 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 15.68 (live 15.66) | kv_drop_critic 15.68 | +0.0% | +0.00 (+0.00 to +0.00) | 0.870 / 0.870 | 13.97 | 0.93 / 0.93 | - |
| L40S | GSM8K | Qwen3-1.7B | T4's, calibrated | unshaped, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 15.38 (live 15.10) | kv_drop_critic 15.38 | +0.0% | +0.00 (+0.00 to +0.00) | 0.870 / 0.870 | 13.71 | 4.83 / 5.82 | - |
| L40S | GSM8K | Qwen3-1.7B | T4's, calibrated | unshaped, RTT 2 ms | prefill-loop | 40 / 40 | kv_drop_critic:40 | 18.53 | kv_drop_critic 18.85 | -1.7% | -0.32 (-0.42 to -0.24) | 0.875 / 0.875 | 16.87 | 6.04 / 8.94 | text |
| L40S | GSM8K | Qwen3-1.7B | T4's, calibrated | 10 Mbps, RTT 2 ms | none | 100 / 100 | kv_latent_only:100 | 28.28 (live 27.59) | kv_latent_only 28.28 | +0.0% | +0.00 (+0.00 to +0.00) | 0.860 / 0.860 | 24.17 | 0.01 / 0.01 | - |
| L40S | GSM8K | Qwen3-1.7B | T4's, calibrated | 100 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 18.72 (live 18.35) | kv_drop_critic 18.72 | +0.0% | +0.00 (+0.00 to +0.00) | 0.870 / 0.870 | 16.42 | 0.10 / 0.10 | - |
| L40S | GSM8K | Qwen3-1.7B | T4's, calibrated | 1000 Mbps, RTT 2 ms | none | 100 / 100 | kv_drop_critic:100 | 15.68 (live 15.38) | kv_drop_critic 15.68 | +0.0% | +0.00 (+0.00 to +0.00) | 0.870 / 0.870 | 13.97 | 0.93 / 0.93 | - |

## Live against simulated, under each run's own conditions

The simulator (kvnet.dynsim, the full controller as live) on the same items in the same order, at the goodput the run's own transfers delivered (MIN_BYTES and up), the GPU's measured receiver slowdown when busy, and the profile the run used (rescaled by its calibration's factors). live / sim = the measured mean over the simulated - 1; pick agreement = the share of messages where both picked the same method; vs best fixed: each against its own baseline (live: live.csv; sim: the fastest allowed method through the simulated world).

| pair | task | profile | link | receiver | n | live s | sim s | live / sim | pick agreement | vs best fixed: live / sim | best fixed: live / sim | sim link, load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T4 | GSM8K Qwen3-1.7B | own | unshaped | none | 100 | 20.82 | 21.59 | -3.6% | 100% | +0.0% / +0.0% | kv_drop_critic / kv_drop_critic | 3.43 Gbps, 1 |
| T4 | GSM8K Qwen3-1.7B | own | unshaped | prefill-loop | 40 | 32.66 | 46.11 | -29.2% | 100% | -0.0% / +0.0% | kv_drop_critic / kv_drop_critic | 3.43 Gbps, 1.86/1.99 |
| T4 | GSM8K Qwen3-1.7B | own | 10 Mbps | none | 100 | 42.45 | 43.52 | -2.5% | 96% | +2.6% / +2.4% | kv_drop_prompts / kv_drop_prompts | 0.01 Gbps, 1 |
| T4 | GSM8K Qwen3-1.7B | own | 100 Mbps | none | 100 | 24.16 | 24.90 | -3.0% | 100% | +0.0% / +0.0% | kv_drop_critic / kv_drop_critic | 0.10 Gbps, 1 |
| T4 | GSM8K Qwen3-1.7B | own | 1000 Mbps | none | 100 | 21.08 | 21.86 | -3.6% | 100% | +0.0% / +0.0% | kv_drop_critic / kv_drop_critic | 0.91 Gbps, 1 |
| T4 | documents Qwen3-1.7B | own | unshaped | none | 74 | 3.52 | 3.51 | +0.4% | 95% | +2.5% / +1.4% | doc_kv_int8 / doc_kv_int8 | 12.87 Gbps, 1 |
| T4 | documents Qwen3-1.7B | own | unshaped | prefill-loop | 74 | 4.74 | 4.61 | +2.6% | 92% | +0.1% / +0.1% | doc_kv_int8 / doc_kv_int8 | 15.19 Gbps, 1.86/1.99 |
| T4 | documents Qwen3-1.7B | own | 10 Mbps | none | 74 | 4.80 | 4.80 | +0.1% | 100% | +0.7% / +0.7% | doc_text / doc_text | 0.01 Gbps, 1 |
| T4 | documents Qwen3-1.7B | own | 100 Mbps | none | 74 | 4.77 | 4.76 | +0.1% | 100% | +0.4% / +0.3% | doc_text / doc_text | 0.10 Gbps, 1 |
| T4 | documents Qwen3-1.7B | own | 1000 Mbps | none | 74 | 4.77 | 4.77 | +0.0% | 100% | +1.0% / +0.6% | doc_text / doc_text | 0.99 Gbps, 1 |
| T4 | documents Qwen3-1.7B | own | 2000 Mbps | none | 74 | 4.70 | 4.70 | -0.0% | 99% | +10.5% / +10.4% | doc_kv_int4 / doc_kv_int4 | 1.98 Gbps, 1 |
| T4 | documents Qwen3-1.7B | own | 4000 Mbps | none | 74 | 4.07 | 4.06 | +0.1% | 100% | +6.8% / +7.0% | doc_kv_int4 / doc_kv_int4 | 3.97 Gbps, 1 |
| T4 | documents Qwen3-1.7B | own | 4000 Mbps | prefill-loop | 74 | 5.41 | 5.24 | +3.4% | 97% | +2.8% / +1.9% | doc_kv_int4 / doc_kv_int4 | 3.97 Gbps, 1.86/1.99 |
| L4 | GSM8K Qwen3-1.7B | T4's | 1000 Mbps | none | 100 | 18.30 | 18.25 | +0.3% | 100% | -34.3% / -34.3% | kv_latent_only / kv_latent_only | 0.93 Gbps, 1 |
| L4 | GSM8K Qwen3-1.7B | T4's, calibrated | unshaped | none | 100 | 17.97 | 17.98 | -0.0% | 100% | -35.3% / -35.3% | kv_latent_only / kv_latent_only | 3.67 Gbps, 1 |
| L4 | GSM8K Qwen3-1.7B | T4's, calibrated | unshaped | prefill-loop | 40 | 32.13 | 36.92 | -13.0% | 100% | -33.8% / -34.1% | kv_drop_prompts / kv_drop_prompts | 3.67 Gbps, 1.89/1.74 |
| L4 | GSM8K Qwen3-1.7B | T4's, calibrated | 10 Mbps | none | 100 | 31.60 | 31.72 | -0.4% | 100% | +9.2% / +9.2% | kv_latent_only / kv_latent_only | 0.01 Gbps, 1 |
| L4 | GSM8K Qwen3-1.7B | T4's, calibrated | 100 Mbps | none | 100 | 21.26 | 21.29 | -0.1% | 100% | -23.7% / -23.7% | kv_latent_only / kv_latent_only | 0.10 Gbps, 1 |
| L4 | GSM8K Qwen3-1.7B | T4's, calibrated | 1000 Mbps | none | 100 | 18.25 | 18.25 | +0.0% | 100% | -34.3% / -34.3% | kv_latent_only / kv_latent_only | 0.93 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's | unshaped | none | 74 | 2.24 | 2.22 | +0.9% | 99% | +8.3% / +7.4% | doc_kv_int4 / doc_kv_int4 | 9.73 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's | unshaped | prefill-loop | 74 | 3.02 | 2.84 | +6.4% | 97% | +2.6% / +3.5% | doc_kv_int4 / doc_kv_int4 | 9.75 Gbps, 1.89/1.74 |
| L4 | documents Qwen3-1.7B | T4's | 10 Mbps | none | 74 | 2.49 | 2.49 | +0.1% | 100% | +0.1% / +0.7% | doc_text / doc_text | 0.01 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's | 100 Mbps | none | 74 | 2.47 | 2.46 | +0.4% | 100% | +0.0% / +0.4% | doc_text / doc_text | 0.10 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's | 1000 Mbps | none | 74 | 2.47 | 2.47 | +0.1% | 100% | +1.5% / +0.6% | doc_text / doc_text | 0.99 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's | 2000 Mbps | none | 74 | 2.46 | 2.46 | +0.2% | 100% | +0.9% / +0.3% | doc_text / doc_text | 1.98 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's | 4000 Mbps | none | 74 | 2.54 | 2.48 | +2.3% | 78% | +8.2% / +5.7% | doc_kv_int4 / doc_kv_int4 | 3.97 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's | 4000 Mbps | prefill-loop | 74 | 3.55 | 3.38 | +5.2% | 95% | +10.3% / +11.9% | doc_kv_int4 / doc_kv_int4 | 3.97 Gbps, 1.89/1.74 |
| L4 | documents Qwen3-1.7B | T4's | 8000 Mbps | none | 74 | 2.32 | 2.30 | +0.8% | 100% | +9.5% / +8.7% | doc_kv_int4 / doc_kv_int4 | 7.88 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's, calibrated | unshaped | none | 74 | 2.21 | 2.20 | +0.4% | 100% | +6.6% / +6.2% | doc_kv_int4 / doc_kv_int4 | 9.73 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's, calibrated | unshaped | prefill-loop | 74 | 3.06 | 2.86 | +6.7% | 92% | +3.9% / +4.4% | doc_kv_int4 / doc_kv_int4 | 9.72 Gbps, 1.89/1.74 |
| L4 | documents Qwen3-1.7B | T4's, calibrated | 10 Mbps | none | 74 | 2.50 | 2.49 | +0.6% | 100% | +0.5% / +0.7% | doc_text / doc_text | 0.01 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's, calibrated | 100 Mbps | none | 74 | 2.49 | 2.46 | +1.2% | 100% | +0.8% / +0.4% | doc_text / doc_text | 0.10 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's, calibrated | 1000 Mbps | none | 74 | 2.47 | 2.47 | +0.2% | 100% | +1.6% / +0.6% | doc_text / doc_text | 0.99 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's, calibrated | 2000 Mbps | none | 74 | 2.48 | 2.46 | +1.0% | 100% | +1.7% / +0.3% | doc_text / doc_text | 1.98 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's, calibrated | 4000 Mbps | none | 74 | 2.51 | 2.49 | +0.8% | 88% | +7.2% / +6.3% | doc_kv_int4 / doc_kv_int4 | 3.97 Gbps, 1 |
| L4 | documents Qwen3-1.7B | T4's, calibrated | 4000 Mbps | prefill-loop | 74 | 3.55 | 3.37 | +5.3% | 96% | +10.2% / +11.6% | doc_kv_int4 / doc_kv_int4 | 3.97 Gbps, 1.89/1.74 |
| L4 | documents Qwen3-1.7B | T4's, calibrated | 8000 Mbps | none | 74 | 2.32 | 2.28 | +1.5% | 73% | +9.5% / +7.9% | doc_kv_int4 / doc_kv_int4 | 7.85 Gbps, 1 |
| L40S | GSM8K Qwen3-1.7B | T4's | 1000 Mbps | none | 100 | 15.66 | 15.68 | -0.2% | 100% | +0.0% / +0.0% | kv_drop_critic / kv_drop_critic | 0.93 Gbps, 1 |
| L40S | GSM8K Qwen3-1.7B | T4's, calibrated | unshaped | none | 100 | 15.10 | 15.38 | -1.8% | 100% | +0.0% / +0.0% | kv_drop_critic / kv_drop_critic | 5.82 Gbps, 1 |
| L40S | GSM8K Qwen3-1.7B | T4's, calibrated | unshaped | prefill-loop | 40 | 18.53 | 19.43 | -4.7% | 100% | -1.7% / +0.0% | kv_drop_critic / kv_drop_critic | 5.82 Gbps, 1.61/1.06 |
| L40S | GSM8K Qwen3-1.7B | T4's, calibrated | 10 Mbps | none | 100 | 27.59 | 28.28 | -2.4% | 100% | +0.0% / +0.0% | kv_latent_only / kv_latent_only | 0.01 Gbps, 1 |
| L40S | GSM8K Qwen3-1.7B | T4's, calibrated | 100 Mbps | none | 100 | 18.35 | 18.73 | -2.0% | 100% | +0.0% / +0.0% | kv_drop_critic / kv_drop_critic | 0.10 Gbps, 1 |
| L40S | GSM8K Qwen3-1.7B | T4's, calibrated | 1000 Mbps | none | 100 | 15.38 | 15.68 | -1.9% | 100% | +0.0% / +0.0% | kv_drop_critic / kv_drop_critic | 0.93 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's | unshaped | none | 74 | 1.32 | 1.29 | +2.4% | 91% | +6.8% / +5.1% | doc_text / doc_text | 17.16 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's | unshaped | prefill-loop | 74 | 1.45 | 1.42 | +2.0% | 81% | +12.3% / +11.6% | doc_kv_int4 / doc_kv_int4 | 18.42 Gbps, 1.61/1.06 |
| L40S | documents Qwen3-1.7B | T4's | 10 Mbps | none | 74 | 1.25 | 1.26 | -0.7% | 100% | +0.7% / +0.9% | doc_text / doc_text | 0.01 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's | 100 Mbps | none | 74 | 1.23 | 1.23 | -0.3% | 100% | +0.6% / +0.4% | doc_text / doc_text | 0.10 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's | 1000 Mbps | none | 74 | 1.23 | 1.23 | +0.0% | 100% | +0.5% / +0.6% | doc_text / doc_text | 0.99 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's | 2000 Mbps | none | 74 | 1.24 | 1.23 | +0.8% | 100% | +1.0% / +0.3% | doc_text / doc_text | 1.98 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's | 4000 Mbps | none | 74 | 1.28 | 1.26 | +1.8% | 100% | +4.6% / +3.0% | doc_text / doc_text | 3.97 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's | 8000 Mbps | none | 74 | 1.31 | 1.29 | +1.3% | 100% | +6.5% / +5.3% | doc_text / doc_text | 7.92 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's | 8000 Mbps | prefill-loop | 74 | 1.46 | 1.44 | +1.5% | 100% | +4.3% / +3.1% | doc_text / doc_text | 7.92 Gbps, 1.61/1.06 |
| L40S | documents Qwen3-1.7B | T4's | 16000 Mbps | none | 74 | 1.27 | 1.26 | +0.8% | 100% | +4.0% / +3.2% | doc_text / doc_text | 15.69 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | unshaped | none | 74 | 1.26 | 1.26 | +0.0% | 92% | +2.4% / +3.2% | doc_text / doc_text | 18.90 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | unshaped | prefill-loop | 74 | 1.40 | 1.33 | +5.5% | 36% | +8.6% / +4.8% | doc_kv_int4 / doc_kv_int4 | 19.61 Gbps, 1.61/1.06 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | 10 Mbps | none | 74 | 1.27 | 1.26 | +0.9% | 100% | +2.3% / +0.9% | doc_text / doc_text | 0.01 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | 100 Mbps | none | 74 | 1.23 | 1.23 | +0.1% | 100% | +1.1% / +0.4% | doc_text / doc_text | 0.10 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | 1000 Mbps | none | 74 | 1.24 | 1.23 | +1.0% | 100% | +1.6% / +0.6% | doc_text / doc_text | 0.99 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | 2000 Mbps | none | 74 | 1.23 | 1.23 | +0.4% | 100% | +0.6% / +0.3% | doc_text / doc_text | 1.98 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | 4000 Mbps | none | 74 | 1.23 | 1.23 | +0.4% | 100% | +0.6% / +0.4% | doc_text / doc_text | 3.97 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | 8000 Mbps | none | 74 | 1.24 | 1.23 | +1.0% | 100% | +1.1% / +0.2% | doc_text / doc_text | 7.93 Gbps, 1 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | 8000 Mbps | prefill-loop | 74 | 1.42 | 1.43 | -0.0% | 85% | +1.5% / +1.9% | doc_text / doc_text | 7.93 Gbps, 1.61/1.06 |
| L40S | documents Qwen3-1.7B | T4's, calibrated | 16000 Mbps | none | 74 | 1.27 | 1.27 | +0.3% | 93% | +3.7% / +3.5% | doc_text / doc_text | 15.77 Gbps, 1 |
| L40S | documents Qwen3-8B | own | unshaped | none | 74 | 2.01 | 1.94 | +3.7% | 99% | +4.6% / +0.9% | doc_kv_int4 / doc_kv_int4 | 18.28 Gbps, 1 |
| L40S | documents Qwen3-8B | own | 10 Mbps | none | 74 | 2.65 | 2.61 | +1.3% | 100% | +1.0% / +0.8% | doc_text / doc_text | 0.01 Gbps, 1 |
| L40S | documents Qwen3-8B | own | 100 Mbps | none | 74 | 2.61 | 2.58 | +1.2% | 100% | +1.0% / +0.4% | doc_text / doc_text | 0.10 Gbps, 1 |
| L40S | documents Qwen3-8B | own | 2000 Mbps | none | 74 | 2.60 | 2.58 | +0.8% | 100% | +1.5% / +0.4% | doc_text / doc_text | 1.98 Gbps, 1 |
| L40S | documents Qwen3-8B | own | 4000 Mbps | none | 74 | 2.45 | 2.41 | +1.5% | 93% | +2.1% / +0.6% | doc_kv_int4 / doc_kv_int4 | 3.97 Gbps, 1 |
| L40S | documents Qwen3-8B | own | 8000 Mbps | none | 74 | 2.15 | 2.11 | +1.9% | 96% | +2.9% / +0.7% | doc_kv_int4 / doc_kv_int4 | 7.93 Gbps, 1 |
| L40S | documents Qwen3-8B | own | 16000 Mbps | none | 74 | 2.00 | 1.96 | +1.9% | 99% | +2.7% / +0.8% | doc_kv_int4 / doc_kv_int4 | 15.77 Gbps, 1 |

## Calibration: the T4's profile as is against self-calibrated (L4, L40S)

Per condition, each run against the best fixed method (live.csv). The calibration (once per session and task, at its first controller run, reused after): its items, rows, the hand-offs' seconds (t_items, what the simulator charges) and its factors (format -> part -> observed / the T4 profile's prediction).

| pair | task | link | receiver | T4's: vs best fixed, picks | calibrated: vs best fixed, picks | best fixed |
|---|---|---|---|---|---|---|
| L4 | documents | unshaped | none | +8.3%, doc_kv_int8:56 doc_text:17 doc_kv:1 | +6.6%, doc_kv_int8:71 doc_text:3 | doc_kv_int4 |
| L4 | documents | unshaped | prefill-loop | +2.6%, doc_kv_int8:70 doc_kv:4 | +3.9%, doc_kv_int8:71 doc_text:3 | doc_kv_int4 |
| L4 | documents | 10 Mbps | none | +0.1%, doc_text:74 | +0.5%, doc_text:74 | doc_text |
| L4 | documents | 100 Mbps | none | +0.0%, doc_text:74 | +0.8%, doc_text:74 | doc_text |
| L4 | documents | 1000 Mbps | none | +1.5%, doc_text:74 | +1.6%, doc_text:74 | doc_text |
| L4 | documents | 2000 Mbps | none | +0.9%, doc_text:74 | +1.7%, doc_text:74 | doc_text |
| L4 | documents | 4000 Mbps | none | +8.2%, doc_text:52 doc_kv_int8:22 | +7.2%, doc_text:65 doc_kv_int8:9 | doc_kv_int4 |
| L4 | documents | 4000 Mbps | prefill-loop | +10.3%, doc_kv_int8:60 doc_text:14 | +10.2%, doc_kv_int8:56 doc_text:18 | doc_kv_int4 |
| L4 | documents | 8000 Mbps | none | +9.5%, doc_kv_int8:52 doc_text:22 | +9.5%, doc_kv_int8:48 doc_text:26 | doc_kv_int4 |
| L4 | GSM8K | unshaped | none | -, - | -35.3%, kv_drop_critic:100 | kv_latent_only |
| L4 | GSM8K | unshaped | prefill-loop | -, - | -33.8%, kv_drop_critic:40 | kv_drop_prompts |
| L4 | GSM8K | 10 Mbps | none | -, - | +9.2%, kv_drop_prompts:100 | kv_latent_only |
| L4 | GSM8K | 100 Mbps | none | -, - | -23.7%, kv_drop_critic:100 | kv_latent_only |
| L4 | GSM8K | 1000 Mbps | none | -34.3%, kv_drop_critic:100 | -34.3%, kv_drop_critic:100 | kv_latent_only |
| L40S | documents | unshaped | none | +6.8%, doc_text:52 doc_kv:12 doc_kv_int8:10 | +2.4%, doc_kv_int8:38 doc_text:36 | doc_text |
| L40S | documents | unshaped | prefill-loop | +12.3%, doc_text:48 doc_kv:18 doc_kv_int8:8 | +8.6%, doc_text:57 doc_kv_int8:17 | doc_kv_int4 |
| L40S | documents | 10 Mbps | none | +0.7%, doc_text:74 | +2.3%, doc_text:74 | doc_text |
| L40S | documents | 100 Mbps | none | +0.6%, doc_text:74 | +1.1%, doc_text:74 | doc_text |
| L40S | documents | 1000 Mbps | none | +0.5%, doc_text:74 | +1.6%, doc_text:74 | doc_text |
| L40S | documents | 2000 Mbps | none | +1.0%, doc_text:74 | +0.6%, doc_text:74 | doc_text |
| L40S | documents | 4000 Mbps | none | +4.6%, doc_text:70 doc_kv_int8:4 | +0.6%, doc_text:74 | doc_text |
| L40S | documents | 8000 Mbps | none | +6.5%, doc_text:54 doc_kv_int8:20 | +1.1%, doc_text:74 | doc_text |
| L40S | documents | 8000 Mbps | prefill-loop | +4.3%, doc_text:54 doc_kv_int8:20 | +1.5%, doc_text:73 doc_kv_int8:1 | doc_text |
| L40S | documents | 16000 Mbps | none | +4.0%, doc_text:52 doc_kv:12 doc_kv_int8:10 | +3.7%, doc_text:51 doc_kv_int8:23 | doc_text |
| L40S | GSM8K | unshaped | none | -, - | +0.0%, kv_drop_critic:100 | kv_drop_critic |
| L40S | GSM8K | unshaped | prefill-loop | -, - | -1.7%, kv_drop_critic:40 | kv_drop_critic |
| L40S | GSM8K | 10 Mbps | none | -, - | +0.0%, kv_latent_only:100 | kv_latent_only |
| L40S | GSM8K | 100 Mbps | none | -, - | +0.0%, kv_drop_critic:100 | kv_drop_critic |
| L40S | GSM8K | 1000 Mbps | none | +0.0%, kv_drop_critic:100 | +0.0%, kv_drop_critic:100 | kv_drop_critic |

| pair | task | items | rows | t_items s | wall s | factors |
|---|---|---|---|---|---|---|
| L4 | documents | 8 111 | 8 | 21.2 | 26.3 | {"doc_text": {"sender_gen": 0.474, "recv_prefill": 0.459, "recv_answer": 0.793}, "doc_kv": {"sender_gen": 0.474, "encode": 26.223, "decode": 0.72, "recv_answer": 0.766}, "doc_kv_int8": {"sender_gen": 0.474, "encode": 0.699, "decode": 0.632, "recv_answer": 0.752}, "notes": {"sender_gen": 0.89, "recv_answer": 0.918}} |
| L4 | GSM8K | 102 104 | 12 | 384.8 | 649.6 | {"text": {"sender_gen": 0.684, "recv_answer": 0.78}, "kv_full": {"sender_gen": 0.773, "encode": 0.688, "decode": 0.777, "recv_answer": 0.78}, "kv_topk": {"sender_gen": 0.773, "encode": 0.321, "decode": 0.598, "recv_answer": 0.78}, "kv_latent_only": {"sender_gen": 0.773, "encode": 0.253, "decode": 0.638, "recv_answer": 0.778}, "kv_drop_critic": {"sender_gen": 0.773, "encode": 0.305, "decode": 0.885, "recv_answer": 0.78}, "kv_drop_prompts": {"sender_gen": 0.773, "encode": 0.261, "decode": 0.592, "recv_answer": 0.777}} |
| L40S | documents | 8 111 | 8 | 17.6 | 22.3 | {"doc_text": {"sender_gen": 0.134, "recv_prefill": 0.119, "recv_answer": 0.747}, "doc_kv": {"sender_gen": 0.134, "encode": 26.113, "decode": 0.373, "recv_answer": 0.692}, "doc_kv_int8": {"sender_gen": 0.134, "encode": 0.308, "decode": 0.337, "recv_answer": 0.7}, "notes": {"sender_gen": 0.768, "recv_answer": 0.87}} |
| L40S | GSM8K | 102 104 | 12 | 481.9 | 841.1 | {"text": {"sender_gen": 0.595, "recv_answer": 0.733}, "kv_full": {"sender_gen": 0.734, "encode": 0.678, "decode": 0.768, "recv_answer": 0.731}, "kv_topk": {"sender_gen": 0.734, "encode": 0.321, "decode": 0.338, "recv_answer": 0.731}, "kv_latent_only": {"sender_gen": 0.734, "encode": 0.26, "decode": 0.549, "recv_answer": 0.723}, "kv_drop_critic": {"sender_gen": 0.734, "encode": 0.294, "decode": 0.866, "recv_answer": 0.729}, "kv_drop_prompts": {"sender_gen": 0.734, "encode": 0.267, "decode": 0.517, "recv_answer": 0.724}} |

## Qwen3-8B

Every method at bw 0 per GPU (out-of-memory share: messages the GPU could not fit); the goodput of each method's transfers per link (median, transfers of 1 MB and up; stripes: TCP streams); the cache (doc_kv) against re-reading (doc_text) per document length and link (mean e2e difference per document with its 95% interval, below 0: the cache is faster; the share of documents where it is); then, on the L40S, the pipelined transport against the striped one (PIPELINE=off) on the same documents.

| pair | method | n | out of memory | e2e s | F1 | transfer s |
|---|---|---|---|---|---|---|
| L4 | doc_kv | 148 | 0% | 5.74 | 0.529 | 1.05 |
| L4 | doc_kv_int4 | 148 | 0% | 5.06 | 0.520 | 0.25 |
| L4 | doc_kv_int8 | 148 | 0% | 5.41 | 0.531 | 0.44 |
| L4 | doc_kv_topk | 148 | 0% | 4.64 | 0.435 | 0.22 |
| L4 | doc_text | 148 | 0% | 7.37 | 0.529 | 0.00 |
| L4 | notes | 148 | 0% | 11.91 | 0.520 | 0.00 |
| L40S | doc_kv | 148 | 0% | 2.37 | 0.526 | 0.47 |
| L40S | doc_kv_int4 | 148 | 0% | 1.88 | 0.522 | 0.13 |
| L40S | doc_kv_int8 | 148 | 0% | 2.07 | 0.527 | 0.23 |
| L40S | doc_kv_topk | 148 | 0% | 1.85 | 0.433 | 0.11 |
| L40S | doc_text | 148 | 0% | 2.48 | 0.526 | 0.00 |
| L40S | notes | 148 | 0% | 5.33 | 0.522 | 0.00 |

| pair | link | method | stripes | goodput Gbps |
|---|---|---|---|---|
| L4 | unshaped | doc_kv | 8 | 8.81 |
| L4 | unshaped | doc_kv_int4 | 8 | 9.78 |
| L4 | unshaped | doc_kv_int8 | 8 | 9.78 |
| L4 | unshaped | doc_kv_topk | 8 | 9.78 |
| L4 | 1000 Mbps | doc_kv | 8 | 0.99 |
| L4 | 1000 Mbps | doc_kv_int4 | 8 | 0.99 |
| L4 | 1000 Mbps | doc_kv_int8 | 8 | 0.99 |
| L4 | 1000 Mbps | doc_kv_topk | 8 | 0.99 |
| L4 | 2000 Mbps | doc_kv | 8 | 1.98 |
| L4 | 2000 Mbps | doc_kv_int4 | 8 | 1.98 |
| L4 | 2000 Mbps | doc_kv_int8 | 8 | 1.98 |
| L4 | 2000 Mbps | doc_kv_topk | 8 | 1.98 |
| L4 | 4000 Mbps | doc_kv | 8 | 3.97 |
| L4 | 4000 Mbps | doc_kv_int4 | 8 | 3.97 |
| L4 | 4000 Mbps | doc_kv_int8 | 8 | 3.97 |
| L4 | 4000 Mbps | doc_kv_topk | 8 | 3.97 |
| L40S | unshaped | doc_kv | 8 | 19.40 |
| L40S | unshaped | doc_kv_int4 | 8 | 19.37 |
| L40S | unshaped | doc_kv_int8 | 8 | 19.39 |
| L40S | unshaped | doc_kv_topk | 8 | 19.29 |
| L40S | 2000 Mbps | doc_kv | 8 | 1.99 |
| L40S | 2000 Mbps | doc_kv_int4 | 8 | 1.98 |
| L40S | 2000 Mbps | doc_kv_int8 | 8 | 1.98 |
| L40S | 2000 Mbps | doc_kv_topk | 8 | 1.98 |
| L40S | 4000 Mbps | doc_kv | 8 | 3.97 |
| L40S | 4000 Mbps | doc_kv_int4 | 8 | 3.97 |
| L40S | 4000 Mbps | doc_kv_int8 | 8 | 3.97 |
| L40S | 4000 Mbps | doc_kv_topk | 8 | 3.97 |
| L40S | 8000 Mbps | doc_kv | 8 | 7.94 |
| L40S | 8000 Mbps | doc_kv_int4 | 8 | 7.93 |
| L40S | 8000 Mbps | doc_kv_int8 | 8 | 7.93 |
| L40S | 8000 Mbps | doc_kv_topk | 8 | 7.93 |
| L40S | 16000 Mbps | doc_kv | 8 | 15.74 |
| L40S | 16000 Mbps | doc_kv_int4 | 8 | 15.70 |
| L40S | 16000 Mbps | doc_kv_int8 | 8 | 15.70 |
| L40S | 16000 Mbps | doc_kv_topk | 8 | 15.71 |

| pair | link | document tokens | n | re-read s | cache s | cache - re-read s (95% CI) | cache faster |
|---|---|---|---|---|---|---|---|
| L4 | unshaped | 0-2k | 8 | 2.86 | 2.53 | -0.33 (-0.36 to -0.29) | 100% |
| L4 | unshaped | 2-4k | 30 | 3.16 | 2.49 | -0.67 (-0.72 to -0.61) | 100% |
| L4 | unshaped | 4-8k | 48 | 6.47 | 5.03 | -1.44 (-1.53 to -1.33) | 100% |
| L4 | unshaped | 8k+ | 62 | 10.69 | 8.26 | -2.43 (-2.64 to -2.16) | 98% |
| L4 | 1000 Mbps | 0-2k | 4 | 3.28 | 4.68 | +1.41 (+1.20 to +1.62) | 0% |
| L4 | 1000 Mbps | 2-4k | 15 | 3.34 | 5.99 | +2.65 (+2.38 to +2.92) | 0% |
| L4 | 1000 Mbps | 4-8k | 24 | 6.49 | 11.68 | +5.19 (+4.79 to +5.61) | 0% |
| L4 | 1000 Mbps | 8k+ | 31 | 10.79 | 19.38 | +8.59 (+8.00 to +9.26) | 0% |
| L4 | 2000 Mbps | 0-2k | 4 | 3.28 | 3.73 | +0.45 (+0.39 to +0.52) | 0% |
| L4 | 2000 Mbps | 2-4k | 15 | 3.35 | 4.16 | +0.80 (+0.71 to +0.93) | 0% |
| L4 | 2000 Mbps | 4-8k | 24 | 6.53 | 7.99 | +1.46 (+1.33 to +1.63) | 0% |
| L4 | 2000 Mbps | 8k+ | 31 | 10.85 | 13.08 | +2.23 (+2.06 to +2.48) | 0% |
| L4 | 4000 Mbps | 0-2k | 4 | 3.28 | 3.25 | -0.03 (-0.05 to -0.02) | 100% |
| L4 | 4000 Mbps | 2-4k | 15 | 3.37 | 3.27 | -0.10 (-0.18 to +0.05) | 93% |
| L4 | 4000 Mbps | 4-8k | 24 | 6.55 | 6.15 | -0.41 (-0.49 to -0.29) | 96% |
| L4 | 4000 Mbps | 8k+ | 31 | 10.91 | 9.98 | -0.93 (-1.13 to -0.67) | 97% |
| L40S | unshaped | 0-2k | 8 | 1.24 | 1.23 | -0.01 (-0.02 to +0.01) | 50% |
| L40S | unshaped | 2-4k | 30 | 1.13 | 1.14 | +0.00 (-0.02 to +0.05) | 70% |
| L40S | unshaped | 4-8k | 48 | 2.22 | 2.12 | -0.10 (-0.13 to -0.04) | 98% |
| L40S | unshaped | 8k+ | 62 | 3.50 | 3.31 | -0.19 (-0.31 to -0.00) | 97% |
| L40S | 2000 Mbps | 0-2k | 4 | 1.49 | 2.35 | +0.86 (+0.73 to +0.99) | 0% |
| L40S | 2000 Mbps | 2-4k | 15 | 1.32 | 2.99 | +1.67 (+1.49 to +1.86) | 0% |
| L40S | 2000 Mbps | 4-8k | 24 | 2.26 | 5.50 | +3.25 (+2.98 to +3.53) | 0% |
| L40S | 2000 Mbps | 8k+ | 31 | 3.54 | 8.97 | +5.44 (+5.03 to +5.91) | 0% |
| L40S | 4000 Mbps | 0-2k | 4 | 1.49 | 1.87 | +0.38 (+0.33 to +0.44) | 0% |
| L40S | 4000 Mbps | 2-4k | 15 | 1.32 | 2.07 | +0.75 (+0.66 to +0.88) | 0% |
| L40S | 4000 Mbps | 4-8k | 24 | 2.25 | 3.66 | +1.41 (+1.27 to +1.57) | 0% |
| L40S | 4000 Mbps | 8k+ | 31 | 3.53 | 5.81 | +2.28 (+2.08 to +2.56) | 0% |
| L40S | 8000 Mbps | 0-2k | 4 | 1.48 | 1.64 | +0.15 (+0.13 to +0.17) | 0% |
| L40S | 8000 Mbps | 2-4k | 15 | 1.32 | 1.61 | +0.29 (+0.24 to +0.38) | 0% |
| L40S | 8000 Mbps | 4-8k | 24 | 2.25 | 2.72 | +0.47 (+0.40 to +0.59) | 0% |
| L40S | 8000 Mbps | 8k+ | 31 | 3.52 | 4.24 | +0.72 (+0.60 to +0.93) | 0% |
| L40S | 16000 Mbps | 0-2k | 4 | 1.49 | 1.52 | +0.03 (+0.02 to +0.04) | 0% |
| L40S | 16000 Mbps | 2-4k | 15 | 1.33 | 1.43 | +0.10 (+0.02 to +0.25) | 13% |
| L40S | 16000 Mbps | 4-8k | 24 | 2.26 | 2.31 | +0.06 (-0.04 to +0.24) | 79% |
| L40S | 16000 Mbps | 8k+ | 31 | 3.55 | 3.54 | -0.00 (-0.17 to +0.31) | 97% |

| pair | method | n | transfer s: striped / pipelined | e2e s: striped / pipelined | pipelined vs striped |
|---|---|---|---|---|---|
| L40S | doc_kv | 74 | 0.47 / 0.50 | 2.46 / 2.37 | -4.0% |
| L40S | doc_text | 74 | 0.00 / 0.00 | 2.57 / 2.58 | +0.2% |

## T4 GSM8K drift check

The final run's rows of the same questions and methods (10 held-out questions) against today's: compute seconds today over then (median), answers graded the same, accuracy now / then.

| method | n | compute now / then | same grade | accuracy now / then |
|---|---|---|---|---|
| kv_drop_critic | 10 | 0.95x | 100% | 0.90 / 0.90 |
| kv_drop_prompts | 10 | 0.96x | 100% | 0.80 / 0.80 |
| kv_full | 10 | 0.96x | 100% | 0.70 / 0.70 |
| kv_latent_only | 10 | 0.96x | 100% | 0.80 / 0.80 |
| kv_topk | 10 | 0.96x | 100% | 0.70 / 0.70 |

## The changing schedule (documents)

Per segment and in all: mean seconds per message of the live controller and of every method in the fixed pass, same documents and conditions; quality = mean F1.

| pair | segment | conditions | n | live s (picks) | doc_kv | doc_kv_int4 | doc_kv_int8 | doc_kv_topk | doc_text | notes | live F1 | doc_kv F1 | doc_kv_int4 F1 | doc_kv_int8 F1 | doc_kv_topk F1 | doc_text F1 | notes F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T4 | 0 | unshaped, none | 12 | 2.64 (doc_kv:10 doc_kv_int8:2) | 3.06 | 2.41 | 2.65 | 2.01 | 3.37 | 6.49 | 0.435 | 0.435 | 0.388 | 0.434 | 0.384 | 0.435 | 0.455 |
| T4 | 1 | 2000 Mbps, none | 12 | 3.62 (doc_text:7 doc_kv_int8:4 doc_kv:1) | 4.83 | 3.05 | 3.77 | 2.67 | 3.56 | 4.49 | 0.532 | 0.532 | 0.476 | 0.532 | 0.460 | 0.532 | 0.486 |
| T4 | 2 | 500 Mbps, prefill-loop | 12 | 5.27 (doc_text:11 notes:1) | 13.66 | 6.16 | 8.40 | 5.01 | 5.12 | 5.48 | 0.429 | 0.392 | 0.282 | 0.436 | 0.270 | 0.392 | 0.424 |
| T4 | 3 | 4000 Mbps, none | 12 | 4.21 (doc_kv_int8:11 doc_text:1) | 4.78 | 3.86 | 4.14 | 2.82 | 4.88 | 6.59 | 0.371 | 0.391 | 0.422 | 0.371 | 0.272 | 0.391 | 0.404 |
| T4 | 4 | 1000 Mbps, none | 12 | 5.29 (doc_text:11 doc_kv_int8:1) | 10.60 | 5.93 | 7.18 | 4.81 | 5.12 | 8.37 | 0.454 | 0.440 | 0.402 | 0.458 | 0.350 | 0.440 | 0.455 |
| T4 | 5 | unshaped, prefill-loop | 12 | 7.30 (doc_kv_int8:11 doc_kv:1) | 7.44 | 8.19 | 7.35 | 5.06 | 11.95 | 12.10 | 0.448 | 0.448 | 0.488 | 0.448 | 0.399 | 0.448 | 0.482 |
| T4 | all | - | 72 | 4.72 (doc_text:30 doc_kv_int8:29 doc_kv:12 notes:1) | 7.39 | 4.93 | 5.58 | 3.73 | 5.67 | 7.25 | 0.445 | 0.440 | 0.410 | 0.447 | 0.356 | 0.440 | 0.451 |
| L4 | 0 | unshaped, none | 12 | 1.86 (doc_kv_int8:7 doc_text:5) | 2.19 | 1.50 | 1.72 | 1.30 | 1.87 | 4.70 | 0.434 | 0.435 | 0.406 | 0.434 | 0.380 | 0.435 | 0.478 |
| L4 | 1 | 2000 Mbps, none | 12 | 1.96 (doc_text:11 doc_kv_int8:1) | 3.90 | 2.09 | 2.77 | 1.79 | 1.88 | 3.21 | 0.532 | 0.532 | 0.489 | 0.532 | 0.462 | 0.532 | 0.504 |
| L4 | 2 | 500 Mbps, prefill-loop | 12 | 2.64 (doc_text:12) | 12.56 | 4.91 | 7.31 | 4.10 | 2.65 | 3.79 | 0.392 | 0.392 | 0.282 | 0.431 | 0.262 | 0.392 | 0.424 |
| L4 | 3 | 8000 Mbps, none | 12 | 2.62 (doc_text:11 doc_kv_int8:1) | 2.68 | 2.23 | 2.40 | 1.57 | 2.62 | 4.44 | 0.396 | 0.396 | 0.406 | 0.384 | 0.277 | 0.396 | 0.404 |
| L4 | 4 | 1000 Mbps, none | 12 | 2.95 (doc_text:11 doc_kv_int8:1) | 9.24 | 4.37 | 5.78 | 3.58 | 2.69 | 5.81 | 0.454 | 0.440 | 0.396 | 0.454 | 0.348 | 0.440 | 0.453 |
| L4 | 5 | unshaped, prefill-loop | 12 | 4.41 (doc_kv_int8:12) | 4.65 | 4.39 | 4.37 | 3.00 | 5.86 | 7.75 | 0.454 | 0.448 | 0.506 | 0.454 | 0.398 | 0.448 | 0.482 |
| L4 | all | - | 72 | 2.74 (doc_text:50 doc_kv_int8:22) | 5.87 | 3.25 | 4.06 | 2.56 | 2.93 | 4.95 | 0.444 | 0.440 | 0.414 | 0.448 | 0.354 | 0.440 | 0.458 |
| L40S | 0 | unshaped, none | 12 | 1.08 (doc_text:12) | 1.53 | 0.96 | 1.13 | 0.87 | 1.08 | 4.10 | 0.435 | 0.435 | 0.406 | 0.434 | 0.379 | 0.435 | 0.473 |
| L40S | 1 | 8000 Mbps, none | 12 | 1.00 (doc_text:12) | 1.50 | 1.00 | 1.24 | 0.86 | 1.00 | 2.65 | 0.532 | 0.532 | 0.487 | 0.532 | 0.462 | 0.532 | 0.504 |
| L40S | 2 | 1000 Mbps, prefill-loop | 12 | 0.92 (doc_text:12) | 6.19 | 2.34 | 3.55 | 2.04 | 0.90 | 3.01 | 0.392 | 0.392 | 0.282 | 0.431 | 0.262 | 0.392 | 0.424 |
| L40S | 3 | 16000 Mbps, none | 12 | 1.45 (doc_text:12) | 1.74 | 1.40 | 1.52 | 0.91 | 1.46 | 3.65 | 0.391 | 0.391 | 0.406 | 0.384 | 0.276 | 0.391 | 0.404 |
| L40S | 4 | 2000 Mbps, none | 12 | 1.38 (doc_text:12) | 4.83 | 2.47 | 3.12 | 1.98 | 1.36 | 4.83 | 0.440 | 0.440 | 0.386 | 0.440 | 0.348 | 0.440 | 0.453 |
| L40S | 5 | unshaped, prefill-loop | 12 | 1.93 (doc_kv_int8:7 doc_text:5) | 2.08 | 1.89 | 1.86 | 1.50 | 1.95 | 5.72 | 0.454 | 0.448 | 0.499 | 0.454 | 0.401 | 0.448 | 0.482 |
| L40S | all | - | 72 | 1.29 (doc_text:65 doc_kv_int8:7) | 2.98 | 1.68 | 2.07 | 1.36 | 1.29 | 3.99 | 0.441 | 0.440 | 0.411 | 0.446 | 0.355 | 0.440 | 0.457 |

## The final run's unshaped links: what they delivered

Read only, from the final run's pulls: every document run at bw 0 ('unshaped'), per file, controller or fixed, receiver and segment, the median goodput of its transfers of 1 MB and up, and that over the pair's first idle unshaped run's (lqfull_bw0); the bandwidth pass's fit at bw 0 below. Before PR #72, scripts/netem.sh set to bw 0 right after a rate cap kept the cap, so an unshaped run that followed a shaped one ran at that rate (a cap's delivered rate is ~99% of it: 1.98 Gbps = 2000 Mbps).

| pair | file | who | receiver | segment | n | delivered Gbps | of the idle unshaped run |
|---|---|---|---|---|---|---|---|
| T4 | hotpot_bw0.jsonl | fixed | none | - | 500 | 12.65 | 1.15 |
| T4 | lqctl_bw0_none.jsonl | controller | none | - | 72 | 15.15 | 1.37 |
| T4 | lqctl_bw0_prefill-loop.jsonl | controller | prefill-loop | - | 67 | 3.96 | 0.36 |
| T4 | lqdyn2_cost.jsonl | controller | prefill-loop | 3 | 10 | 2.97 | 0.27 |
| T4 | lqdyn2_fixed.jsonl | fixed | none | 1 | 14 | 1.98 | 0.18 |
| T4 | lqdyn2_fixed.jsonl | fixed | prefill-loop | 3 | 14 | 2.97 | 0.27 |
| T4 | lqdyn_fixed.jsonl | fixed | none | 0 | 14 | 12.74 | 1.16 |
| T4 | lqdyn_fixed.jsonl | fixed | none | 4 | 14 | 2.97 | 0.27 |
| T4 | lqfull06b_bw0.jsonl | fixed | none | - | 296 | 18.16 | 1.65 |
| T4 | lqfull4b_bw0.jsonl | fixed | none | - | 296 | 10.61 | 0.96 |
| T4 | lqfull_bw0.jsonl | fixed | none | - | 296 | 11.03 | 1.00 |
| T4 | lqfull_bw0_prefill-loop.jsonl | fixed | prefill-loop | - | 148 | 1.98 | 0.18 |
| T4 | bw.jsonl | bandwidth pass fit, RTT 2 ms | none | - | 21 | 2.02 | 0.18 |
| T4 | bw.jsonl | bandwidth pass fit, RTT 50 ms | none | - | 21 | 2.04 | 0.19 |
| L4 | lqctl_bw0_none.jsonl | controller | none | - | 40 | 8.67 | 0.96 |
| L4 | lqctl_bw0_prefill-loop.jsonl | controller | prefill-loop | - | 11 | 3.97 | 0.44 |
| L4 | lqfull_bw0.jsonl | fixed | none | - | 296 | 9.03 | 1.00 |
| L4 | lqfull_bw0_prefill-loop.jsonl | fixed | prefill-loop | - | 148 | 1.98 | 0.22 |
| L40S | lqctl_bw0_none.jsonl | controller | none | - | 20 | 9.99 | 1.00 |
| L40S | lqctl_bw0_prefill-loop.jsonl | controller | prefill-loop | - | 20 | 7.69 | 0.77 |
| L40S | lqfull8b_bw0.jsonl | fixed | none | - | 296 | 10.98 | 1.10 |
| L40S | lqfull_bw0.jsonl | fixed | none | - | 296 | 10.00 | 1.00 |
| L40S | lqfull_bw0_prefill-loop.jsonl | fixed | prefill-loop | - | 148 | 3.97 | 0.40 |

The final run's live documents with a busy receiver, unshaped (its RESULTS.md, 'Documents, live'): the controller and its fixed baselines ran at different caps. The controller's cache picks' mean transfer seconds against the fixed doc_kv's on the same documents, and that difference spread over every message of the run: the part of the live gap the links alone explain (final_busy.csv).

| pair | cache picks / messages | delivered Gbps: controller / fixed | transfer s: controller / fixed doc_kv | difference per message (s) |
|---|---|---|---|---|
| T4 | 67 / 74 | 3.96 / 1.98 | 1.74 / 3.47 | 1.57 |
| L4 | 11 / 74 | 3.97 / 1.98 | 2.76 / 5.52 | 0.41 |
| L40S | 20 / 74 | 7.69 / 3.97 | 0.60 / 1.15 | 0.15 |
