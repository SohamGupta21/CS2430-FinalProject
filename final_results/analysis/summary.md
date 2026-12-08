# Results

Qwen3-1.7B, 2x T4, GSM8K test items 101-300 (200 items finished by every format; each run's warmup item 0 dropped).

kvnet.verify on the raw files: 1 problem(s), 0 warning(s) (verify.txt): sections over the files it lists are incomplete.

## Per-format summary (medians)

| format | acc (95% CI) | payload | sender gen | encode | decode | judger | compute total |
|---|---|---|---|---|---|---|---|
| text | 0.86 (0.81-0.91) | 0.00 MB | 51.8 s | 0 ms | 0 ms | 12.4 s | 64.2 s |
| kv_full | 0.81 (0.74-0.85) | 61.82 MB | 1.3 s | 108 ms | 64 ms | 16.2 s | 17.8 s |
| kv_int8 | 0.80 (0.74-0.85) | 31.39 MB | 1.3 s | 422 ms | 236 ms | 16.9 s | 19.0 s |
| kv_int4 | 0.59 (0.53-0.66) | 17.39 MB | 1.3 s | 384 ms | 234 ms | 17.3 s | 19.3 s |
| kv_topk | 0.86 (0.81-0.91) | 15.48 MB | 1.3 s | 104 ms | 9 ms | 21.0 s | 22.4 s |
| kv_latent_only | 0.86 (0.81-0.90) | 1.61 MB | 1.3 s | 64 ms | 3 ms | 25.5 s | 26.9 s |

## Measured link (tc netem, a->b)

| set bw | rtt | latency term | goodput |
|---|---|---|---|
| unshaped | 2 ms | 1.1 ms | 2018 Mbps |
| unshaped | 50 ms | 55.3 ms | 2041 Mbps |
| 10 Mbps | 2 ms | 2.6 ms | 10 Mbps |
| 10 Mbps | 50 ms | 49.6 ms | 10 Mbps |
| 25 Mbps | 2 ms | 1.0 ms | 25 Mbps |
| 25 Mbps | 50 ms | 49.3 ms | 25 Mbps |
| 50 Mbps | 2 ms | 1.1 ms | 49 Mbps |
| 50 Mbps | 50 ms | 49.2 ms | 49 Mbps |
| 100 Mbps | 2 ms | 1.0 ms | 98 Mbps |
| 100 Mbps | 50 ms | 49.2 ms | 98 Mbps |
| 250 Mbps | 2 ms | 1.0 ms | 243 Mbps |
| 250 Mbps | 50 ms | 50.2 ms | 242 Mbps |
| 500 Mbps | 2 ms | 0.7 ms | 474 Mbps |
| 500 Mbps | 50 ms | 51.5 ms | 475 Mbps |
| 1000 Mbps | 2 ms | 1.1 ms | 908 Mbps |
| 1000 Mbps | 50 ms | 53.5 ms | 913 Mbps |
| 2500 Mbps | 2 ms | 1.1 ms | 2015 Mbps |
| 2500 Mbps | 50 ms | 55.3 ms | 2046 Mbps |

## Crossover vs text (ideal link: transfer = bytes*8/bw)

KV format f beats text above bw* = 8(B_f - B_text) / (C_text - C_f).

| format | median payload | compute saved vs text | bw* |
|---|---|---|---|
| kv_full | 61.82 MB | 48.0 s | 10.3 Mbps |
| kv_int8 | 31.39 MB | 47.3 s | 5.3 Mbps |
| kv_int4 | 17.39 MB | 46.5 s | 3.0 Mbps |
| kv_topk | 15.48 MB | 42.8 s | 2.9 Mbps |
| kv_latent_only | 1.61 MB | 35.0 s | 0.4 Mbps |

## Jev fidelity signal

AUC of Jev P(needs full fidelity) for predicting a wrong answer (all items):

| format | AUC | error rate |
|---|---|---|
| text | 0.77 | 0.14 |
| kv_full | 0.73 | 0.20 |
| kv_int8 | 0.71 | 0.20 |
| kv_int4 | 0.62 | 0.41 |
| kv_topk | 0.78 | 0.14 |
| kv_latent_only | 0.78 | 0.14 |

Jev latency: median 115 ms (charged to every jev@ decision).

## Controller replay (profile: 100 even items; eval: 100 odd items)

cost@tol keeps formats within tol of the best profiled accuracy, then picks the fastest predicted. Allowed: cost@0: kv_drop_prompts; cost@0.1: text, kv_full, kv_int8, kv_topk, kv_latent_only, kv_drop_critic, kv_drop_planner, kv_drop_prompts; cost@0.2: text, kv_full, kv_int8, kv_topk, kv_latent_only, kv_drop_critic, kv_drop_planner, kv_drop_prompts; cost@1: text, kv_full, kv_int8, kv_int4, kv_topk, kv_latent_only, kv_drop_critic, kv_drop_planner, kv_drop_prompts.

| rtt | bw | policy | mean e2e | accuracy | mean MB | picks |
|---|---|---|---|---|---|---|
| 2 | 10 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 2 | 10 | fixed:kv_full | 77.3 s | 0.76 | 64.4 |  |
| 2 | 10 | fixed:kv_int8 | 51.9 s | 0.78 | 32.7 |  |
| 2 | 10 | cost@0 | 42.1 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 2 | 10 | cost@0.1 | 42.8 s | 0.86 | 5.7 | {'kv_topk': 20, 'kv_latent_only': 7, 'kv_drop_prompts': 73} |
| 2 | 10 | cost@0.2 | 42.8 s | 0.86 | 5.7 | {'kv_topk': 20, 'kv_latent_only': 7, 'kv_drop_prompts': 73} |
| 2 | 10 | cost@1 | 43.8 s | 0.70 | 11.1 | {'kv_int4': 59, 'kv_latent_only': 7, 'kv_drop_prompts': 34} |
| 2 | 10 | jev@top20% | 44.3 s | 0.71 | 10.0 | {'kv_int4': 50, 'kv_latent_only': 6, 'kv_drop_prompts': 44} |
| 2 | 10 | random@top20% | 43.2 s | 0.73 | 9.6 | {'kv_int4': 46, 'kv_latent_only': 5, 'kv_drop_prompts': 49} |
| 2 | 10 | jev@top40% | 44.8 s | 0.73 | 9.4 | {'kv_int4': 45, 'kv_latent_only': 2, 'kv_drop_prompts': 53} |
| 2 | 10 | random@top40% | 43.3 s | 0.80 | 7.3 | {'kv_int4': 28, 'kv_latent_only': 4, 'kv_drop_prompts': 68} |
| 2 | 10 | oracle | 31.6 s | 0.94 | 8.1 | {'kv_int8': 3, 'kv_int4': 6, 'kv_topk': 6, 'kv_latent_only': 50, 'kv_drop_critic': 4, 'kv_drop_planner': 2, 'kv_drop_prompts': 29} |
| 2 | 25 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 2 | 25 | fixed:kv_full | 46.2 s | 0.76 | 64.4 |  |
| 2 | 25 | fixed:kv_int8 | 36.1 s | 0.78 | 32.7 |  |
| 2 | 25 | cost@0 | 40.2 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 2 | 25 | cost@0.1 | 37.0 s | 0.85 | 16.1 | {'kv_topk': 100} |
| 2 | 25 | cost@0.2 | 37.0 s | 0.85 | 16.1 | {'kv_topk': 100} |
| 2 | 25 | cost@1 | 33.2 s | 0.58 | 18.1 | {'kv_int4': 100} |
| 2 | 25 | jev@top20% | 36.4 s | 0.67 | 14.0 | {'kv_int4': 73, 'kv_drop_prompts': 27} |
| 2 | 25 | random@top20% | 34.4 s | 0.67 | 14.2 | {'kv_int4': 73, 'kv_drop_prompts': 27} |
| 2 | 25 | jev@top40% | 38.2 s | 0.72 | 10.8 | {'kv_int4': 53, 'kv_drop_prompts': 47} |
| 2 | 25 | random@top40% | 35.3 s | 0.72 | 11.4 | {'kv_int4': 53, 'kv_drop_prompts': 47} |
| 2 | 25 | oracle | 26.6 s | 0.94 | 15.9 | {'kv_int8': 5, 'kv_int4': 13, 'kv_topk': 15, 'kv_latent_only': 28, 'kv_drop_critic': 15, 'kv_drop_planner': 3, 'kv_drop_prompts': 21} |
| 2 | 50 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 2 | 50 | fixed:kv_full | 35.8 s | 0.76 | 64.4 |  |
| 2 | 50 | fixed:kv_int8 | 30.8 s | 0.78 | 32.7 |  |
| 2 | 50 | cost@0 | 39.6 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 2 | 50 | cost@0.1 | 27.5 s | 0.92 | 37.7 | {'kv_topk': 13, 'kv_drop_critic': 87} |
| 2 | 50 | cost@0.2 | 27.5 s | 0.92 | 37.7 | {'kv_topk': 13, 'kv_drop_critic': 87} |
| 2 | 50 | cost@1 | 30.3 s | 0.58 | 18.1 | {'kv_int4': 100} |
| 2 | 50 | jev@top20% | 34.2 s | 0.67 | 14.0 | {'kv_int4': 73, 'kv_drop_prompts': 27} |
| 2 | 50 | random@top20% | 32.1 s | 0.67 | 14.2 | {'kv_int4': 73, 'kv_drop_prompts': 27} |
| 2 | 50 | jev@top40% | 36.5 s | 0.72 | 10.8 | {'kv_int4': 53, 'kv_drop_prompts': 47} |
| 2 | 50 | random@top40% | 33.4 s | 0.72 | 11.4 | {'kv_int4': 53, 'kv_drop_prompts': 47} |
| 2 | 50 | oracle | 23.2 s | 0.94 | 29.7 | {'kv_full': 1, 'kv_int8': 7, 'kv_int4': 11, 'kv_topk': 14, 'kv_latent_only': 10, 'kv_drop_critic': 40, 'kv_drop_planner': 10, 'kv_drop_prompts': 7} |
| 2 | 100 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 2 | 100 | fixed:kv_full | 30.6 s | 0.76 | 64.4 |  |
| 2 | 100 | fixed:kv_int8 | 28.2 s | 0.78 | 32.7 |  |
| 2 | 100 | cost@0 | 39.3 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 2 | 100 | cost@0.1 | 24.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 100 | cost@0.2 | 24.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 100 | cost@1 | 27.5 s | 0.76 | 31.5 | {'kv_int4': 38, 'kv_drop_critic': 62} |
| 2 | 100 | jev@top20% | 31.3 s | 0.84 | 25.2 | {'kv_int4': 21, 'kv_drop_critic': 52, 'kv_drop_prompts': 27} |
| 2 | 100 | random@top20% | 29.8 s | 0.82 | 24.8 | {'kv_int4': 24, 'kv_drop_critic': 49, 'kv_drop_prompts': 27} |
| 2 | 100 | jev@top40% | 33.9 s | 0.88 | 20.8 | {'kv_int4': 6, 'kv_drop_critic': 47, 'kv_drop_prompts': 47} |
| 2 | 100 | random@top40% | 31.1 s | 0.80 | 17.9 | {'kv_int4': 23, 'kv_drop_critic': 30, 'kv_drop_prompts': 47} |
| 2 | 100 | oracle | 20.5 s | 0.94 | 36.1 | {'kv_full': 3, 'kv_int8': 7, 'kv_int4': 8, 'kv_topk': 14, 'kv_latent_only': 3, 'kv_drop_critic': 53, 'kv_drop_planner': 12} |
| 2 | 250 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 2 | 250 | fixed:kv_full | 27.5 s | 0.76 | 64.4 |  |
| 2 | 250 | fixed:kv_int8 | 26.6 s | 0.78 | 32.7 |  |
| 2 | 250 | cost@0 | 39.1 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 2 | 250 | cost@0.1 | 22.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 250 | cost@0.2 | 22.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 250 | cost@1 | 22.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 250 | jev@top20% | 30.3 s | 0.91 | 31.0 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 2 | 250 | random@top20% | 26.9 s | 0.90 | 31.5 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 2 | 250 | jev@top40% | 32.9 s | 0.90 | 22.5 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 2 | 250 | random@top40% | 28.1 s | 0.92 | 24.1 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 2 | 250 | oracle | 18.7 s | 0.94 | 39.6 | {'kv_full': 8, 'kv_int8': 5, 'kv_int4': 4, 'kv_topk': 10, 'kv_latent_only': 3, 'kv_drop_critic': 54, 'kv_drop_planner': 16} |
| 2 | 500 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 2 | 500 | fixed:kv_full | 26.4 s | 0.76 | 64.4 |  |
| 2 | 500 | fixed:kv_int8 | 26.1 s | 0.78 | 32.7 |  |
| 2 | 500 | cost@0 | 39.0 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 2 | 500 | cost@0.1 | 22.0 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 500 | cost@0.2 | 22.0 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 500 | cost@1 | 22.0 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 500 | jev@top20% | 29.8 s | 0.91 | 31.0 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 2 | 500 | random@top20% | 26.4 s | 0.90 | 31.5 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 2 | 500 | jev@top40% | 32.5 s | 0.90 | 22.5 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 2 | 500 | random@top40% | 27.8 s | 0.92 | 24.1 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 2 | 500 | oracle | 18.1 s | 0.94 | 41.0 | {'kv_full': 8, 'kv_int8': 5, 'kv_int4': 4, 'kv_topk': 8, 'kv_latent_only': 1, 'kv_drop_critic': 56, 'kv_drop_planner': 18} |
| 2 | 1000 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 2 | 1000 | fixed:kv_full | 25.9 s | 0.76 | 64.4 |  |
| 2 | 1000 | fixed:kv_int8 | 25.8 s | 0.78 | 32.7 |  |
| 2 | 1000 | cost@0 | 39.0 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 2 | 1000 | cost@0.1 | 21.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 1000 | cost@0.2 | 21.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 1000 | cost@1 | 21.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 1000 | jev@top20% | 29.6 s | 0.91 | 31.0 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 2 | 1000 | random@top20% | 26.1 s | 0.90 | 31.5 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 2 | 1000 | jev@top40% | 32.4 s | 0.90 | 22.5 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 2 | 1000 | random@top40% | 27.6 s | 0.92 | 24.1 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 2 | 1000 | oracle | 17.7 s | 0.94 | 42.1 | {'kv_full': 11, 'kv_int8': 5, 'kv_int4': 3, 'kv_topk': 8, 'kv_drop_critic': 55, 'kv_drop_planner': 18} |
| 2 | 2500 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 2 | 2500 | fixed:kv_full | 25.6 s | 0.76 | 64.4 |  |
| 2 | 2500 | fixed:kv_int8 | 25.7 s | 0.78 | 32.7 |  |
| 2 | 2500 | cost@0 | 39.0 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 2 | 2500 | cost@0.1 | 21.5 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 2500 | cost@0.2 | 21.5 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 2500 | cost@1 | 21.5 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 2 | 2500 | jev@top20% | 29.4 s | 0.91 | 31.0 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 2 | 2500 | random@top20% | 26.0 s | 0.90 | 31.5 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 2 | 2500 | jev@top40% | 32.3 s | 0.90 | 22.5 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 2 | 2500 | random@top40% | 27.4 s | 0.92 | 24.1 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 2 | 2500 | oracle | 17.5 s | 0.94 | 42.1 | {'kv_full': 11, 'kv_int8': 5, 'kv_int4': 3, 'kv_topk': 8, 'kv_drop_critic': 55, 'kv_drop_planner': 18} |
| 50 | 10 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 50 | 10 | fixed:kv_full | 77.3 s | 0.76 | 64.4 |  |
| 50 | 10 | fixed:kv_int8 | 52.0 s | 0.78 | 32.7 |  |
| 50 | 10 | cost@0 | 42.1 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 50 | 10 | cost@0.1 | 42.9 s | 0.86 | 5.7 | {'kv_topk': 20, 'kv_latent_only': 7, 'kv_drop_prompts': 73} |
| 50 | 10 | cost@0.2 | 42.9 s | 0.86 | 5.7 | {'kv_topk': 20, 'kv_latent_only': 7, 'kv_drop_prompts': 73} |
| 50 | 10 | cost@1 | 43.8 s | 0.70 | 11.1 | {'kv_int4': 59, 'kv_latent_only': 7, 'kv_drop_prompts': 34} |
| 50 | 10 | jev@top20% | 44.3 s | 0.71 | 10.0 | {'kv_int4': 50, 'kv_latent_only': 6, 'kv_drop_prompts': 44} |
| 50 | 10 | random@top20% | 43.3 s | 0.73 | 9.6 | {'kv_int4': 46, 'kv_latent_only': 5, 'kv_drop_prompts': 49} |
| 50 | 10 | jev@top40% | 44.8 s | 0.73 | 9.4 | {'kv_int4': 45, 'kv_latent_only': 2, 'kv_drop_prompts': 53} |
| 50 | 10 | random@top40% | 43.3 s | 0.80 | 7.3 | {'kv_int4': 28, 'kv_latent_only': 4, 'kv_drop_prompts': 68} |
| 50 | 10 | oracle | 31.6 s | 0.94 | 8.1 | {'kv_int8': 3, 'kv_int4': 6, 'kv_topk': 6, 'kv_latent_only': 50, 'kv_drop_critic': 4, 'kv_drop_planner': 2, 'kv_drop_prompts': 29} |
| 50 | 25 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 50 | 25 | fixed:kv_full | 46.2 s | 0.76 | 64.4 |  |
| 50 | 25 | fixed:kv_int8 | 36.2 s | 0.78 | 32.7 |  |
| 50 | 25 | cost@0 | 40.2 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 50 | 25 | cost@0.1 | 37.0 s | 0.85 | 16.1 | {'kv_topk': 100} |
| 50 | 25 | cost@0.2 | 37.0 s | 0.85 | 16.1 | {'kv_topk': 100} |
| 50 | 25 | cost@1 | 33.2 s | 0.58 | 18.1 | {'kv_int4': 100} |
| 50 | 25 | jev@top20% | 36.5 s | 0.67 | 14.0 | {'kv_int4': 73, 'kv_drop_prompts': 27} |
| 50 | 25 | random@top20% | 34.5 s | 0.67 | 14.2 | {'kv_int4': 73, 'kv_drop_prompts': 27} |
| 50 | 25 | jev@top40% | 38.3 s | 0.72 | 10.8 | {'kv_int4': 53, 'kv_drop_prompts': 47} |
| 50 | 25 | random@top40% | 35.3 s | 0.72 | 11.4 | {'kv_int4': 53, 'kv_drop_prompts': 47} |
| 50 | 25 | oracle | 26.7 s | 0.94 | 15.9 | {'kv_int8': 5, 'kv_int4': 13, 'kv_topk': 15, 'kv_latent_only': 28, 'kv_drop_critic': 15, 'kv_drop_planner': 3, 'kv_drop_prompts': 21} |
| 50 | 50 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 50 | 50 | fixed:kv_full | 35.8 s | 0.76 | 64.4 |  |
| 50 | 50 | fixed:kv_int8 | 30.9 s | 0.78 | 32.7 |  |
| 50 | 50 | cost@0 | 39.6 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 50 | 50 | cost@0.1 | 27.5 s | 0.92 | 37.7 | {'kv_topk': 13, 'kv_drop_critic': 87} |
| 50 | 50 | cost@0.2 | 27.5 s | 0.92 | 37.7 | {'kv_topk': 13, 'kv_drop_critic': 87} |
| 50 | 50 | cost@1 | 30.3 s | 0.58 | 18.1 | {'kv_int4': 100} |
| 50 | 50 | jev@top20% | 34.2 s | 0.67 | 14.0 | {'kv_int4': 73, 'kv_drop_prompts': 27} |
| 50 | 50 | random@top20% | 32.2 s | 0.67 | 14.2 | {'kv_int4': 73, 'kv_drop_prompts': 27} |
| 50 | 50 | jev@top40% | 36.5 s | 0.72 | 10.8 | {'kv_int4': 53, 'kv_drop_prompts': 47} |
| 50 | 50 | random@top40% | 33.5 s | 0.72 | 11.4 | {'kv_int4': 53, 'kv_drop_prompts': 47} |
| 50 | 50 | oracle | 23.3 s | 0.94 | 29.7 | {'kv_full': 1, 'kv_int8': 7, 'kv_int4': 11, 'kv_topk': 14, 'kv_latent_only': 10, 'kv_drop_critic': 40, 'kv_drop_planner': 10, 'kv_drop_prompts': 7} |
| 50 | 100 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 50 | 100 | fixed:kv_full | 30.6 s | 0.76 | 64.4 |  |
| 50 | 100 | fixed:kv_int8 | 28.3 s | 0.78 | 32.7 |  |
| 50 | 100 | cost@0 | 39.3 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 50 | 100 | cost@0.1 | 24.8 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 100 | cost@0.2 | 24.8 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 100 | cost@1 | 27.5 s | 0.76 | 31.5 | {'kv_int4': 38, 'kv_drop_critic': 62} |
| 50 | 100 | jev@top20% | 31.4 s | 0.84 | 25.2 | {'kv_int4': 21, 'kv_drop_critic': 52, 'kv_drop_prompts': 27} |
| 50 | 100 | random@top20% | 29.8 s | 0.82 | 24.8 | {'kv_int4': 24, 'kv_drop_critic': 49, 'kv_drop_prompts': 27} |
| 50 | 100 | jev@top40% | 34.0 s | 0.88 | 20.8 | {'kv_int4': 6, 'kv_drop_critic': 47, 'kv_drop_prompts': 47} |
| 50 | 100 | random@top40% | 31.1 s | 0.80 | 17.9 | {'kv_int4': 23, 'kv_drop_critic': 30, 'kv_drop_prompts': 47} |
| 50 | 100 | oracle | 20.6 s | 0.94 | 36.1 | {'kv_full': 3, 'kv_int8': 7, 'kv_int4': 8, 'kv_topk': 14, 'kv_latent_only': 3, 'kv_drop_critic': 53, 'kv_drop_planner': 12} |
| 50 | 250 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 50 | 250 | fixed:kv_full | 27.5 s | 0.76 | 64.4 |  |
| 50 | 250 | fixed:kv_int8 | 26.7 s | 0.78 | 32.7 |  |
| 50 | 250 | cost@0 | 39.1 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 50 | 250 | cost@0.1 | 22.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 250 | cost@0.2 | 22.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 250 | cost@1 | 22.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 250 | jev@top20% | 30.4 s | 0.91 | 31.0 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 50 | 250 | random@top20% | 26.9 s | 0.90 | 31.5 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 50 | 250 | jev@top40% | 33.0 s | 0.90 | 22.5 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 50 | 250 | random@top40% | 28.2 s | 0.92 | 24.1 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 50 | 250 | oracle | 18.8 s | 0.94 | 39.6 | {'kv_full': 8, 'kv_int8': 5, 'kv_int4': 4, 'kv_topk': 10, 'kv_latent_only': 3, 'kv_drop_critic': 54, 'kv_drop_planner': 16} |
| 50 | 500 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 50 | 500 | fixed:kv_full | 26.5 s | 0.76 | 64.4 |  |
| 50 | 500 | fixed:kv_int8 | 26.1 s | 0.78 | 32.7 |  |
| 50 | 500 | cost@0 | 39.1 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 50 | 500 | cost@0.1 | 22.1 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 500 | cost@0.2 | 22.1 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 500 | cost@1 | 22.1 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 500 | jev@top20% | 29.9 s | 0.91 | 31.0 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 50 | 500 | random@top20% | 26.4 s | 0.90 | 31.5 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 50 | 500 | jev@top40% | 32.6 s | 0.90 | 22.5 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 50 | 500 | random@top40% | 27.8 s | 0.92 | 24.1 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 50 | 500 | oracle | 18.1 s | 0.94 | 41.0 | {'kv_full': 8, 'kv_int8': 5, 'kv_int4': 4, 'kv_topk': 8, 'kv_latent_only': 1, 'kv_drop_critic': 56, 'kv_drop_planner': 18} |
| 50 | 1000 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 50 | 1000 | fixed:kv_full | 26.0 s | 0.76 | 64.4 |  |
| 50 | 1000 | fixed:kv_int8 | 25.9 s | 0.78 | 32.7 |  |
| 50 | 1000 | cost@0 | 39.0 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 50 | 1000 | cost@0.1 | 21.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 1000 | cost@0.2 | 21.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 1000 | cost@1 | 21.7 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 1000 | jev@top20% | 29.6 s | 0.91 | 31.0 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 50 | 1000 | random@top20% | 26.2 s | 0.90 | 31.5 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 50 | 1000 | jev@top40% | 32.4 s | 0.90 | 22.5 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 50 | 1000 | random@top40% | 27.6 s | 0.92 | 24.1 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 50 | 1000 | oracle | 17.8 s | 0.94 | 42.1 | {'kv_full': 11, 'kv_int8': 5, 'kv_int4': 3, 'kv_topk': 8, 'kv_drop_critic': 55, 'kv_drop_planner': 18} |
| 50 | 2500 | fixed:text | 72.9 s | 0.87 | 0.0 |  |
| 50 | 2500 | fixed:kv_full | 25.7 s | 0.76 | 64.4 |  |
| 50 | 2500 | fixed:kv_int8 | 25.7 s | 0.78 | 32.7 |  |
| 50 | 2500 | cost@0 | 39.0 s | 0.88 | 3.9 | {'kv_drop_prompts': 100} |
| 50 | 2500 | cost@0.1 | 21.5 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 2500 | cost@0.2 | 21.5 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 2500 | cost@1 | 21.5 s | 0.91 | 41.9 | {'kv_drop_critic': 100} |
| 50 | 2500 | jev@top20% | 29.5 s | 0.91 | 31.0 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 50 | 2500 | random@top20% | 26.0 s | 0.90 | 31.5 | {'kv_drop_critic': 73, 'kv_drop_prompts': 27} |
| 50 | 2500 | jev@top40% | 32.3 s | 0.90 | 22.5 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 50 | 2500 | random@top40% | 27.5 s | 0.92 | 24.1 | {'kv_drop_critic': 53, 'kv_drop_prompts': 47} |
| 50 | 2500 | oracle | 17.6 s | 0.94 | 42.1 | {'kv_full': 11, 'kv_int8': 5, 'kv_int4': 3, 'kv_topk': 8, 'kv_drop_critic': 55, 'kv_drop_planner': 18} |

## Jev vs random routing of the same number of items (held-out items, RTT 2 ms)

Jev sends the items it scores above the training items' top-q quantile to the most accurate format (cost@0) and the rest to the fastest (cost@1); random sends the same number of items, drawn 2000 times. P(random at least as accurate / fast) = share of random draws with accuracy >= Jev's / mean e2e <= Jev's (its call time included). Jev beats chance only where both are small.

| bw | q | items routed | Jev: accuracy, e2e | random: accuracy (5-95%) | random: e2e (5-95%) | P(random at least as accurate) | P(random at least as fast) |
|---|---|---|---|---|---|---|---|
| 10 | 20% | 27 | 0.71, 44.3 s | 0.75 (0.72-0.78) | 43.3 s (42.3-44.6) | 1.00 | 0.90 |
| 10 | 40% | 47 | 0.73, 44.8 s | 0.78 (0.75-0.82) | 43.0 s (41.7-44.3) | 1.00 | 0.99 |
| 25 | 20% | 27 | 0.67, 36.4 s | 0.66 (0.63-0.70) | 35.1 s (32.9-37.3) | 0.45 | 0.84 |
| 25 | 40% | 47 | 0.72, 38.2 s | 0.72 (0.68-0.76) | 36.5 s (34.1-39.0) | 0.60 | 0.87 |
| 50 | 20% | 27 | 0.67, 34.2 s | 0.66 (0.63-0.70) | 32.8 s (30.6-35.0) | 0.45 | 0.85 |
| 50 | 40% | 47 | 0.72, 36.5 s | 0.72 (0.68-0.76) | 34.6 s (32.2-37.1) | 0.60 | 0.88 |
| 100 | 20% | 27 | 0.84, 31.3 s | 0.79 (0.77-0.82) | 30.6 s (28.4-32.9) | 0.01 | 0.70 |
| 100 | 40% | 47 | 0.88, 33.9 s | 0.82 (0.79-0.85) | 33.0 s (30.5-35.6) | 0.00 | 0.73 |
| 250 | 20% | 27 | 0.91, 30.3 s | 0.90 (0.88-0.92) | 27.1 s (24.7-29.6) | 0.42 | 0.98 |
| 250 | 40% | 47 | 0.90, 32.9 s | 0.90 (0.87-0.92) | 30.4 s (27.8-33.1) | 0.51 | 0.94 |
| 500 | 20% | 27 | 0.91, 29.8 s | 0.90 (0.88-0.92) | 26.6 s (24.1-29.0) | 0.42 | 0.99 |
| 500 | 40% | 47 | 0.90, 32.5 s | 0.90 (0.87-0.92) | 30.0 s (27.4-32.7) | 0.51 | 0.94 |
| 1000 | 20% | 27 | 0.91, 29.6 s | 0.90 (0.88-0.92) | 26.3 s (23.9-28.8) | 0.42 | 0.99 |
| 1000 | 40% | 47 | 0.90, 32.4 s | 0.90 (0.87-0.92) | 29.8 s (27.2-32.5) | 0.51 | 0.94 |
| 2500 | 20% | 27 | 0.91, 29.4 s | 0.90 (0.88-0.92) | 26.2 s (23.7-28.6) | 0.42 | 0.99 |
| 2500 | 40% | 47 | 0.90, 32.3 s | 0.90 (0.87-0.92) | 29.7 s (27.1-32.4) | 0.51 | 0.94 |

## Validation: measured e2e vs compute-pass + link model

| fmt | bw | n | measured mean | predicted mean | error (95% CI) | measured xfer | predicted xfer |
|---|---|---|---|---|---|---|---|
| chain_kv_int8 | 0 | 10 | 65.5 s | 66.0 s | +1% (+1% to +1%) | 0.25 s | 0.42 s |
| chain_text | 0 | 10 | 63.0 s | 63.3 s | +0% (+0% to +1%) | 0.00 s | 0.00 s |
| kv_full | 25 | 10 | 41.3 s | 41.9 s | +1% (+1% to +2%) | 21.19 s | 21.19 s |
| kv_full | 1000 | 10 | 21.1 s | 21.2 s | +1% (+1% to +1%) | 0.58 s | 0.58 s |
| kv_int8 | 25 | 10 | 35.6 s | 36.3 s | +2% (+2% to +2%) | 10.76 s | 10.76 s |
| kv_int8 | 1000 | 10 | 25.6 s | 25.9 s | +1% (+1% to +1%) | 0.29 s | 0.29 s |
| text | 25 | 10 | 60.1 s | 61.7 s | +3% (+2% to +3%) | 0.00 s | 0.00 s |
| text | 1000 | 10 | 60.4 s | 61.7 s | +2% (+2% to +2%) | 0.00 s | 0.00 s |

10 spot rows went over a different transport than their compute pass and are left out here (KV-of-text shows them measured across machines).

## KV-of-text: same reasoning, token vs KV hand-off (100 items, medians)

The sender agents write text into one shared cache. `chain_text` ships its token ids and the Judger re-prefills them; `chain_kv*` ship the cache itself.

| format | acc (95% CI) | identical output | same final answer | tokens | payload | encode | decode | re-prefill | sender gen | judger |
|---|---|---|---|---|---|---|---|---|---|---|
| chain_text | 0.86 (0.78-0.91) | 1.00 | 1.00 | 1870 | 0.01 MB | 0 ms | 0 ms | 305 ms | 50.8 s | 10.7 s |
| chain_kv | 0.85 (0.77-0.91) | 0.86 | 0.97 | 1870 | 214.52 MB | 338 ms | 217 ms | 0 ms | 50.8 s | 10.9 s |
| chain_kv_int8 | 0.85 (0.77-0.91) | 0.39 | 0.98 | 1870 | 108.94 MB | 1453 ms | 820 ms | 0 ms | 50.8 s | 10.8 s |

KV beats tokens above bw* = 8 (B_kv - B_text) / (P - (E + D)): P = re-prefill the KV saves, E + D = encode + decode, the hand-off floor at infinite bandwidth (ideal link).

| format | floor E + D | re-prefill saved | bw* |
|---|---|---|---|
| chain_kv | 556 ms | 305 ms | never: floor > re-prefill |
| chain_kv_int8 | 2273 ms | 305 ms | never: floor > re-prefill |

Median hand-off time (encode + transfer + decode + re-prefill) on the measured link:

| rtt | goodput | chain_text | chain_kv | chain_kv_int8 | fastest |
|---|---|---|---|---|---|
| 2 | 10 Mbps | 314 ms | 173604 ms | 90150 ms | chain_text |
| 2 | 25 Mbps | 309 ms | 69876 ms | 37475 ms | chain_text |
| 2 | 49 Mbps | 308 ms | 35298 ms | 19916 ms | chain_text |
| 2 | 98 Mbps | 307 ms | 18009 ms | 11137 ms | chain_text |
| 2 | 243 Mbps | 307 ms | 7634 ms | 5868 ms | chain_text |
| 2 | 474 Mbps | 306 ms | 4177 ms | 4112 ms | chain_text |
| 2 | 908 Mbps | 307 ms | 2447 ms | 3234 ms | chain_text |
| 2 | 2015 Mbps | 307 ms | 1409 ms | 2707 ms | chain_text |
| 2 | 2018 Mbps | 307 ms | 1408 ms | 2706 ms | chain_text |
| 50 | 10 Mbps | 361 ms | 173655 ms | 90199 ms | chain_text |
| 50 | 25 Mbps | 357 ms | 69925 ms | 37524 ms | chain_text |
| 50 | 49 Mbps | 356 ms | 35348 ms | 19965 ms | chain_text |
| 50 | 98 Mbps | 355 ms | 18059 ms | 11186 ms | chain_text |
| 50 | 242 Mbps | 356 ms | 7684 ms | 5918 ms | chain_text |
| 50 | 475 Mbps | 357 ms | 4223 ms | 4161 ms | chain_text |
| 50 | 913 Mbps | 359 ms | 2490 ms | 3281 ms | chain_text |
| 50 | 2041 Mbps | 361 ms | 1453 ms | 2756 ms | chain_text |
| 50 | 2046 Mbps | 361 ms | 1451 ms | 2755 ms | chain_text |

Measured across machines (real a -> b runs: one sender generation per item, handed off each way; medians over items every format finished):

| link | format | transport | items | encode | transfer | decode | re-prefill | hand-off | speedup vs chain_text (95% CI over items) | same final answer as chain_text |
|---|---|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | chain_text | codec | 10 | 0 ms | 2 ms | 0 ms | 267 ms | 270 ms | 1.00x (1.00-1.00) | 1.00 |
| unshaped, RTT 2 ms | chain_kv | fast x8 | 10 | 1 ms | 101 ms | 4 ms | 0 ms | 106 ms | 2.56x (2.19-2.75) | 0.90 |
| unshaped, RTT 2 ms | chain_kv_int8 | codec | 10 | 1254 ms | 220 ms | 708 ms | 0 ms | 2182 ms | 0.12x (0.12-0.13) | 0.80 |

## Accuracy audit: answers without \boxed{}

Without \boxed{} the grader takes the last number in the answer. At the cap = the Judger stopped at its token limit (the answer may be unfinished): a format that rambles loses accuracy there, not to the hand-off.

| format | acc | boxed | acc among boxed | acc among unboxed | unboxed in Critic template | at the token cap | acc without those |
|---|---|---|---|---|---|---|---|
| text | 0.86 | 1.00 | 0.86 | - | 0/0 | 0% | 0.86 |
| kv_full | 0.81 | 0.65 | 0.87 | 0.69 | 69/70 | 1% | 0.80 |
| kv_int8 | 0.80 | 0.66 | 0.85 | 0.71 | 68/68 | 0% | 0.80 |
| kv_int4 | 0.59 | 0.33 | 0.89 | 0.45 | 134/135 | 1% | 0.60 |
| kv_topk | 0.86 | 0.99 | 0.87 | 0.00 | 0/1 | 1% | 0.87 |
| kv_latent_only | 0.86 | 0.97 | 0.88 | 0.17 | 0/6 | 4% | 0.88 |

## Escalate on an unboxed answer: answer quality and latency (all 200 items, RTT 2 ms)

Send a compressed cache; if the Judger's answer has no \\boxed{}, hand the question off again as written reasoning (the sender writes, the Judger re-reads), paying for both. The rule has no fitted parameters. How informative the signal is:

| first format | boxed share | accuracy when boxed (95% CI) | accuracy when unboxed (95% CI) |
|---|---|---|---|
| kv_topk | 0.99 | 0.87 (0.82-0.91), n=199 | 0.00 (0.00-0.79), n=1 |
| kv_latent_only | 0.97 | 0.88 (0.83-0.92), n=194 | 0.17 (0.03-0.56), n=6 |

Per bandwidth (random = escalating as many items at random, 2000 draws: mean accuracy and 5-95% range; P = share of random draws at least as accurate):

| bw | policy | accuracy (95% CI) | mean e2e | escalated | random escalation: accuracy | P |
|---|---|---|---|---|---|---|
| 10 | always text | 0.86 (0.81-0.91) | 72.2 s | 0% | - | - |
| 10 | always kv_topk | 0.86 (0.81-0.91) | 42.3 s | 0% | - | - |
| 10 | kv_topk, unboxed -> text | 0.86 (0.81-0.91) | 43.3 s | 0% | 0.87 (0.86-0.87) | 0.951 |
| 10 | always kv_latent_only | 0.86 (0.81-0.90) | 38.5 s | 0% | - | - |
| 10 | kv_latent_only, unboxed -> text | 0.88 (0.82-0.91) | 42.8 s | 3% | 0.86 (0.85-0.86) | 0.003 |
| 100 | always text | 0.86 (0.81-0.91) | 72.2 s | 0% | - | - |
| 100 | always kv_topk | 0.86 (0.81-0.91) | 30.7 s | 0% | - | - |
| 100 | kv_topk, unboxed -> text | 0.86 (0.81-0.91) | 31.7 s | 0% | 0.87 (0.86-0.87) | 0.942 |
| 100 | always kv_latent_only | 0.86 (0.81-0.90) | 37.3 s | 0% | - | - |
| 100 | kv_latent_only, unboxed -> text | 0.88 (0.82-0.91) | 41.6 s | 3% | 0.86 (0.85-0.86) | 0.003 |
| 1000 | always text | 0.86 (0.81-0.91) | 72.2 s | 0% | - | - |
| 1000 | always kv_topk | 0.86 (0.81-0.91) | 29.6 s | 0% | - | - |
| 1000 | kv_topk, unboxed -> text | 0.86 (0.81-0.91) | 30.6 s | 0% | 0.86 (0.86-0.86) | 0.941 |
| 1000 | always kv_latent_only | 0.86 (0.81-0.90) | 37.2 s | 0% | - | - |
| 1000 | kv_latent_only, unboxed -> text | 0.88 (0.82-0.91) | 41.5 s | 3% | 0.86 (0.85-0.86) | 0.001 |

## Send state vs recompute, per context length (256-16384 tokens, medians, Qwen3-1.7B)

Receiver either re-prefills n tokens of text or loads their KV cache: numerically equivalent state (test_kv_of_text: ~3e-5 relative KV difference in fp32; identical answers on its 2-question, 64-token check). Break-even = goodput above which sending KV is faster, 8 (B - 4n) / (P - F) for a floor F spent outside the link; [brackets] = 90% bootstrap interval over reps and hosts (1000 resamples). Ceilings: agents' original transport, 1 stream (RTT 50 ms) 2.0 Gbps; NIC, 1 TCP stream (iperf3) 5.0 Gbps; low-copy KV, 8 TCP streams (measured) 21.4 Gbps.

| tokens | KV fp16 | re-prefill P | codec E+D | low-copy E+D | PCIe copies | int8 KV | int8 E+D | int8 error | break-even: codec | low-copy | pinned | zero-copy | int8 | receiver 2x slower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 29 MB | 42 ms | 65 ms | 10 ms | 9 ms | 15 MB | 26 ms | 0.0127 | never [74.4-inf] | 7.3 Gbps [7.2-7.3] | 7.1 Gbps | 5.6 Gbps [5.5-5.6] | 7.5 Gbps | 11.7 Gbps |
| 512 | 59 MB | 77 ms | 111 ms | 19 ms | 18 ms | 30 MB | 74 ms | 0.0130 | never | 8.1 Gbps [8.1-8.2] | 8.0 Gbps | 6.1 Gbps [6.1-6.1] | 83.5 Gbps | 11.0 Gbps |
| 1024 | 117 MB | 159 ms | 312 ms | 38 ms | 37 ms | 60 MB | 271 ms | 0.0133 | never | 7.8 Gbps [7.8-7.9] | 7.7 Gbps | 5.9 Gbps [5.9-5.9] | never | 181.4 Gbps |
| 2048 | 235 MB | 335 ms | 608 ms | 76 ms | 73 ms | 119 MB | 539 ms | 0.0134 | never | 7.3 Gbps [7.1-7.3] | 7.2 Gbps | 5.6 Gbps [5.5-5.7] | never | 30.3 Gbps |
| 4096 | 470 MB | 741 ms | 1201 ms | 152 ms | 146 ms | 239 MB | 1064 ms | 0.0137 | never | 6.4 Gbps [6.3-6.4] | 6.3 Gbps | 5.1 Gbps [5.0-5.1] | never | 13.3 Gbps |
| 8192 | 940 MB | 1771 ms | 2408 ms | 304 ms | 292 ms | 477 MB | 2137 ms | 0.0137 | never | 5.1 Gbps [5.0-5.2] | 5.1 Gbps | 4.2 Gbps [4.2-4.3] | never | 6.6 Gbps |
| 16384 | 1879 MB | 5019 ms | 4834 ms | 605 ms | 580 ms | 954 MB | 4309 ms | 0.0137 | 81.0 Gbps [74.4-175.2] | 3.4 Gbps [3.4-3.5] | 3.4 Gbps | 3.0 Gbps [3.0-3.1] | 10.7 Gbps | 2.9 Gbps |

Qwen3-0.6B, same method (the agents run Qwen3-1.7B):

| tokens | KV fp16 | re-prefill P | codec E+D | low-copy E+D | break-even: codec | low-copy | zero-copy |
|---|---|---|---|---|---|---|---|
| 256 | 29 MB | 40 ms | 66 ms | 10 ms | never | 7.9 Gbps [7.8-8.0] | 5.9 Gbps [5.9-6.0] |
| 512 | 59 MB | 40 ms | 163 ms | 19 ms | never | 23.2 Gbps [22.6-23.8] | 11.9 Gbps [11.7-12.0] |
| 1024 | 117 MB | 78 ms | 313 ms | 38 ms | never | 23.9 Gbps [23.6-24.1] | 12.1 Gbps [12.0-12.2] |
| 2048 | 235 MB | 176 ms | 608 ms | 76 ms | never | 18.8 Gbps [18.7-19.1] | 10.7 Gbps [10.6-10.8] |
| 4096 | 470 MB | 415 ms | 1203 ms | 152 ms | never | 14.3 Gbps [14.2-14.4] | 9.1 Gbps [9.0-9.1] |
| 8192 | 940 MB | 1102 ms | 2412 ms | 304 ms | never | 9.4 Gbps [9.3-9.5] | 6.8 Gbps [6.8-6.9] |
| 16384 | 1879 MB | 3455 ms | 4842 ms | 608 ms | never | 5.3 Gbps [5.2-5.3] | 4.4 Gbps [4.3-4.4] |

Qwen3-4B, same method (the agents run Qwen3-1.7B):

| tokens | KV fp16 | re-prefill P | codec E+D | low-copy E+D | break-even: codec | low-copy | zero-copy |
|---|---|---|---|---|---|---|---|
| 256 | 38 MB | 96 ms | 107 ms | 13 ms | never | 3.6 Gbps [3.6-3.6] | 3.1 Gbps [3.1-3.2] |
| 512 | 75 MB | 184 ms | 213 ms | 25 ms | never | 3.8 Gbps [3.8-3.8] | 3.3 Gbps [3.3-3.3] |
| 1024 | 151 MB | 367 ms | 400 ms | 49 ms | never | 3.8 Gbps [3.8-3.9] | 3.3 Gbps [3.3-3.3] |
| 2048 | 302 MB | 774 ms | 789 ms | 97 ms | never | 3.6 Gbps [3.5-3.6] | 3.1 Gbps [3.1-3.1] |
| 4096 | 604 MB | 1781 ms | 1561 ms | 193 ms | 22.0 Gbps [19.7-26.3] | 3.0 Gbps [3.0-3.1] | 2.7 Gbps [2.7-2.7] |
| 8192 | 1208 MB | 4444 ms | 3083 ms | 390 ms | 7.1 Gbps [6.9-7.4] | 2.4 Gbps [2.4-2.4] | 2.2 Gbps [2.2-2.2] |

Where sending KV wins (break-even at or below a ceiling), out of the context lengths measured per model:

| path | 2.0 Gbps ceiling | 5.0 Gbps ceiling | 21.4 Gbps ceiling |
|---|---|---|---|
| Qwen3-1.7B: agents' codec (measured) | none | none | none |
| Qwen3-1.7B: low-copy path (measured) | none | n >= 16384 (1/7) | n >= 256 (7/7) |
| Qwen3-1.7B: fp16 KV, pinned PCIe copies only | none | n >= 16384 (1/7) | n >= 256 (7/7) |
| Qwen3-1.7B: zero-copy bound (no host copies) | none | n >= 8192 (2/7) | n >= 256 (7/7) |
| Qwen3-1.7B: int8 KV quantized on GPU (timing only) | none | none | n >= 256 (2/7) |
| Qwen3-0.6B: low-copy path (measured) | none | none | n >= 256 (5/7) |
| Qwen3-0.6B: zero-copy bound (no host copies) | none | n >= 16384 (1/7) | n >= 256 (7/7) |
| Qwen3-4B: low-copy path (measured) | none | n >= 256 (6/6) | n >= 256 (6/6) |
| Qwen3-4B: zero-copy bound (no host copies) | none | n >= 256 (6/6) | n >= 256 (6/6) |

Cost model for a controller (least squares over the medians; n in tokens, k = 1000 tokens):

- Qwen3-1.7B: re-prefill(n) = 16.7 ms + 127.7 ms/k * n + 10.832 ms/k^2 * n^2; codec(n) = -10.7 ms + 295.7 ms/k * n; low-copy(n) = 0.5 ms + 36.9 ms/k * n; KV = 114.7 KB/token fp16, 58.2 KB/token int8
- Qwen3-0.6B: re-prefill(n) = 16.7 ms + 56.7 ms/k * n + 9.348 ms/k^2 * n^2; codec(n) = 1.4 ms + 295.1 ms/k * n; low-copy(n) = 0.1 ms + 37.1 ms/k * n; KV = 114.7 KB/token fp16, 58.2 KB/token int8
- Qwen3-4B: re-prefill(n) = 10.5 ms + 321.1 ms/k * n + 26.874 ms/k^2 * n^2; codec(n) = 18.6 ms + 374.6 ms/k * n; low-copy(n) = -0.1 ms + 47.5 ms/k * n; KV = 147.5 KB/token fp16, 74.9 KB/token int8

Across 2 hosts (ip-172-31-90-38, ip-172-31-90-60), per-host re-prefill medians are within 1.9% of the pooled median at every context length.

iperf3 a -> b, on the same netem setting as the hand-offs: iperf_final_bw0_P1 5.04 Gbps (1 stream); iperf_final_bw0_P8 14.39 Gbps (8 streams); iperf_final_bw0_rtt50_P1 4.97 Gbps (1 stream); iperf_final_bw0_rtt50_P8 7.89 Gbps (8 streams); iperf_final_bw1000_P1 1.11 Gbps (1 stream); iperf_final_bw1000_P8 1.10 Gbps (8 streams).

## Where the codec's time goes (medians)

The agents' kv_full path step by step (encode: stack, GPU -> pageable host, tensor -> bytes; decode: bytes -> bytearray, pageable host -> GPU, cache rebuild; the transport's receive join adds one more copy, inside t_xfer), against the low-copy path (kvnet.fastkv: per-layer copies into one pinned buffer, and back) and bare pinned PCIe copies of the stacked cache.

| tokens | stack on GPU | GPU -> host | -> bytes | -> bytearray | host -> GPU | rebuild cache | steps total | codec E+D | low-copy E+D | PCIe copies |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 1 ms | 15 ms | 19 ms | 6 ms | 7 ms | 2 ms | 48 ms | 65 ms | 10 ms | 9 ms |
| 512 | 1 ms | 29 ms | 44 ms | 28 ms | 13 ms | 2 ms | 116 ms | 111 ms | 19 ms | 18 ms |
| 1024 | 2 ms | 92 ms | 89 ms | 88 ms | 26 ms | 2 ms | 299 ms | 312 ms | 38 ms | 37 ms |
| 2048 | 4 ms | 183 ms | 175 ms | 175 ms | 51 ms | 3 ms | 591 ms | 608 ms | 76 ms | 73 ms |
| 4096 | 8 ms | 365 ms | 351 ms | 349 ms | 100 ms | 6 ms | 1179 ms | 1201 ms | 152 ms | 146 ms |
| 8192 | 16 ms | 733 ms | 706 ms | 704 ms | 202 ms | 12 ms | 2373 ms | 2408 ms | 304 ms | 292 ms |
| 16384 | 31 ms | 1475 ms | 1416 ms | 1415 ms | 403 ms | 24 ms | 4765 ms | 4834 ms | 605 ms | 580 ms |

## Measured hand-offs across machines (medians)

text = token ids over TCP + receiver re-prefill; kv = the agents' codec (encode + transfer + decode); low-copy = kvnet.fastkv pack + one stream + unpack; striped = the same over 8 streams. a -> b on the netem-shaped link. Predicted: text and kv = local bench medians + bwpass link model (the agents' transport); low-copy and striped = local pack + unpack + bwpass latency term + bytes / iperf3 goodput on that link (1 stream; striped on the unshaped link: 8 streams; striped on a shaped link: 1 stream, as netem's rate caps the aggregate). [brackets] = 90% bootstrap interval of the measured median over reps (1000 resamples; with 3 reps it is close to their range).

| link | tokens | text measured | text predicted | kv measured | kv predicted | low-copy measured | low-copy predicted | striped measured | striped predicted | striped goodput | fastest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 256 | 45 ms [45-45] | 43 ms | 151 ms [150-151] | 182 ms | 59 ms [59-59] | 58 ms | 25 ms [24-26] | 27 ms | 15.5 Gbps | KV, low-copy, striped |
| unshaped, RTT 2 ms | 1024 | 163 ms [161-164] | 160 ms | 588 ms [587-589] | 779 ms | 229 ms [229-229] | 226 ms | 107 ms [101-108] | 105 ms | 13.7 Gbps | KV, low-copy, striped |
| unshaped, RTT 2 ms | 4096 | 750 ms [750-751] | 742 ms | 2299 ms [2298-2303] | 3065 ms | 911 ms [911-911] | 899 ms | 357 ms [337-367] | 414 ms | 18.3 Gbps | KV, low-copy, striped |
| unshaped, RTT 2 ms | 16384 | 5071 ms [5059-5073] | 5020 ms | 9241 ms [9224-9272] | 12285 ms | 3639 ms [3639-3646] | 3590 ms | 1312 ms [1291-1397] | 1651 ms | 21.4 Gbps | KV, low-copy, striped |
| unshaped, RTT 50 ms | 256 | 93 ms [92-93] | 98 ms | 187 ms [165-200] | 235 ms | 107 ms [107-107] | 112 ms | 71 ms [71-71] | 95 ms | 3.9 Gbps | KV, low-copy, striped |
| unshaped, RTT 50 ms | 1024 | 209 ms [208-209] | 214 ms | 636 ms [635-637] | 827 ms | 277 ms [277-277] | 283 ms | 397 ms [396-448] | 213 ms | 2.6 Gbps | text, receiver re-prefills |
| unshaped, RTT 50 ms | 4096 | 796 ms [794-800] | 797 ms | 2352 ms [2350-2356] | 3098 ms | 959 ms [959-959] | 963 ms | 1616 ms [1431-1759] | 683 ms | 2.6 Gbps | text, receiver re-prefills |
| unshaped, RTT 50 ms | 16384 | 5116 ms [5091-5122] | 5075 ms | 9448 ms [9446-9471] | 12254 ms | 3687 ms [3686-3688] | 3685 ms | 5169 ms [4159-5706] | 2565 ms | 3.3 Gbps | KV, low-copy, 1 stream |
| 1000 Mbps, RTT 2 ms | 256 | 45 ms [45-45] | 43 ms | 324 ms [307-342] | 324 ms | 249 ms [249-249] | 222 ms | 249 ms [249-249] | 222 ms | 1.0 Gbps | text, receiver re-prefills |
| 1000 Mbps, RTT 2 ms | 1024 | 162 ms [161-162] | 160 ms | 1346 ms [1345-1348] | 1347 ms | 987 ms [987-988] | 885 ms | 988 ms [988-988] | 885 ms | 1.0 Gbps | text, receiver re-prefills |
| 1000 Mbps, RTT 2 ms | 4096 | 754 ms [752-754] | 743 ms | 5339 ms [5328-5345] | 5340 ms | 3940 ms [3940-3940] | 3534 ms | 3940 ms [3940-3940] | 3534 ms | 1.0 Gbps | text, receiver re-prefills |
| 1000 Mbps, RTT 2 ms | 16384 | 5014 ms [4984-5028] | 5021 ms | 21466 ms [21466-21499] | 21384 ms | 15754 ms [15754-15754] | 14131 ms | 15754 ms [15754-15755] | 14131 ms | 1.0 Gbps | text, receiver re-prefills |

Prediction error |predicted - measured| / measured, worst over links at 1k-16k tokens: text 2%, agents' codec 33%, low-copy 10%, striped 58%.

iperf3 with 8 streams on the 1000 Mbps, RTT 2 ms link measured 1.10 Gbps, below its 1-stream 1.11 Gbps; the striped hand-offs reached 0.99 Gbps there: treated as anomalous and not used.

## Round-trip time: the unshaped link at each RTT (medians)

At a long RTT the TCP buffers cap each stream near buffer / RTT, so one stream slows while striping across 8 connections recovers part of the rate. Goodput = KV bytes / transfer time of the low-copy hand-off; speedup = re-prefill hand-off / KV hand-off (above 1: sending the cache wins).

| RTT | tokens | 1 stream: goodput | 8 streams: goodput | re-prefill | KV, 1 stream | KV, striped | speedup (striped) |
|---|---|---|---|---|---|---|---|
| 2 ms | 256 | 4.81 Gbps | 15.48 Gbps | 45 ms | 59 ms | 25 ms | 1.79x |
| 2 ms | 1k | 4.93 Gbps | 13.69 Gbps | 163 ms | 229 ms | 107 ms | 1.52x |
| 2 ms | 4k | 4.95 Gbps | 18.32 Gbps | 750 ms | 911 ms | 357 ms | 2.10x |
| 2 ms | 16k | 4.96 Gbps | 21.38 Gbps | 5071 ms | 3639 ms | 1312 ms | 3.87x |
| 50 ms | 256 | 2.43 Gbps | 3.87 Gbps | 93 ms | 107 ms | 71 ms | 1.31x |
| 50 ms | 1k | 3.94 Gbps | 2.62 Gbps | 209 ms | 277 ms | 397 ms | 0.53x |
| 50 ms | 4k | 4.66 Gbps | 2.57 Gbps | 796 ms | 959 ms | 1616 ms | 0.49x |
| 50 ms | 16k | 4.88 Gbps | 3.30 Gbps | 5116 ms | 3687 ms | 5169 ms | 0.99x |

## Pipelined hand-off (measured, medians)

Pipelined = layers copied GPU -> host and sent as each lands, and copied to the receiver's GPU as each arrives; unpipelined = the same path and streams with every copy before / after the transfer. Same cache, same rep. Sender waits = time the sender spent waiting on its copies inside the transfer.

| link | tokens | streams | unpipelined | pipelined | gain | launch / transfer / tail | sender waits | pipelined on |
|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 256 | 8 | 25 ms | 18 ms | +28% | 1 ms / 15 ms / 2 ms | 1 ms | sender + receiver |
| unshaped, RTT 2 ms | 1k | 8 | 107 ms | 73 ms | +31% | 1 ms / 70 ms / 2 ms | 35 ms | sender + receiver |
| unshaped, RTT 2 ms | 4k | 8 | 357 ms | 235 ms | +34% | 1 ms / 226 ms / 8 ms | 224 ms | sender + receiver |
| unshaped, RTT 2 ms | 16k | 8 | 1312 ms | 885 ms | +33% | 1 ms / 849 ms / 35 ms | 1008 ms | sender + receiver |
| unshaped, RTT 50 ms | 256 | 8 | 71 ms | 66 ms | +7% | 1 ms / 62 ms / 2 ms | 1 ms | sender + receiver |
| unshaped, RTT 50 ms | 1k | 8 | 397 ms | 389 ms | +2% | 1 ms / 385 ms / 2 ms | 34 ms | sender + receiver |
| unshaped, RTT 50 ms | 4k | 8 | 1616 ms | 1498 ms | +7% | 1 ms / 1489 ms / 8 ms | 217 ms | sender + receiver |
| unshaped, RTT 50 ms | 16k | 8 | 5169 ms | 5424 ms | -5% | 1 ms / 5388 ms / 35 ms | 1007 ms | sender + receiver |
| 1000 Mbps, RTT 2 ms | 256 | 8 | 249 ms | 243 ms | +3% | 1 ms / 239 ms / 2 ms | 1 ms | sender + receiver |
| 1000 Mbps, RTT 2 ms | 1k | 8 | 988 ms | 953 ms | +3% | 1 ms / 949 ms / 2 ms | 30 ms | sender + receiver |
| 1000 Mbps, RTT 2 ms | 4k | 8 | 3940 ms | 3799 ms | +4% | 1 ms / 3790 ms / 8 ms | 218 ms | sender + receiver |
| 1000 Mbps, RTT 2 ms | 16k | 8 | 15754 ms | 15191 ms | +4% | 1 ms / 15155 ms / 35 ms | 1013 ms | sender + receiver |

## Per-message choice over context lengths (replay on the measured hand-offs)

Mean measured hand-off time per message over a mix of context lengths. Fixed = every message one way; per-message = for each message the path with the lowest predicted time at its length (local floors + link models, as in the table above); oracle = the lowest measured time. Mixes: uniform 256/1k/4k/16k; mostly short + long tail (35% 1k, 35% 4k, 30% 16k).

| link | paths | mix | always text | always codec KV | always low-copy KV | always striped KV | per-message | oracle | per-message vs best fixed | per-message picks |
|---|---|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1 stream | uniform 256/1k/4k/16k | 1.51 s | 3.07 s | 1.21 s | - | 1.15 s | 1.15 s | -5% vs low-copy KV | 256, 1k, 4k: text; 16k: low-copy KV |
| unshaped, RTT 2 ms | 1 stream | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.84 s | 3.78 s | 1.49 s | - | 1.41 s | 1.41 s | -5% vs low-copy KV | 1k, 4k: text; 16k: low-copy KV |
| unshaped, RTT 2 ms | with striping | uniform 256/1k/4k/16k | 1.51 s | 3.07 s | 1.21 s | 0.45 s | 0.45 s | 0.45 s | = striped KV | 256, 1k, 4k, 16k: striped KV |
| unshaped, RTT 2 ms | with striping | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.84 s | 3.78 s | 1.49 s | 0.56 s | 0.56 s | 0.56 s | = striped KV | 1k, 4k, 16k: striped KV |
| unshaped, RTT 50 ms | 1 stream | uniform 256/1k/4k/16k | 1.55 s | 3.16 s | 1.26 s | - | 1.20 s | 1.20 s | -5% vs low-copy KV | 256, 1k, 4k: text; 16k: low-copy KV |
| unshaped, RTT 50 ms | 1 stream | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.89 s | 3.88 s | 1.54 s | - | 1.46 s | 1.46 s | -5% vs low-copy KV | 1k, 4k: text; 16k: low-copy KV |
| unshaped, RTT 50 ms | with striping | uniform 256/1k/4k/16k | 1.55 s | 3.16 s | 1.26 s | 1.81 s | 1.81 s | 1.19 s | +44% vs low-copy KV | 256, 1k, 4k, 16k: striped KV |
| unshaped, RTT 50 ms | with striping | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.89 s | 3.88 s | 1.54 s | 2.26 s | 2.26 s | 1.46 s | +47% vs low-copy KV | 1k, 4k, 16k: striped KV |
| 1000 Mbps, RTT 2 ms | 1 stream | uniform 256/1k/4k/16k | 1.49 s | 7.12 s | 5.23 s | - | 1.49 s | 1.49 s | = text | 256, 1k, 4k, 16k: text |
| 1000 Mbps, RTT 2 ms | 1 stream | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.82 s | 8.78 s | 6.45 s | - | 1.82 s | 1.82 s | = text | 1k, 4k, 16k: text |
| 1000 Mbps, RTT 2 ms | with striping | uniform 256/1k/4k/16k | 1.49 s | 7.12 s | 5.23 s | 5.23 s | 1.49 s | 1.49 s | = text | 256, 1k, 4k, 16k: text |
| 1000 Mbps, RTT 2 ms | with striping | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.82 s | 8.78 s | 6.45 s | 6.45 s | 1.82 s | 1.82 s | = text | 1k, 4k, 16k: text |

- unshaped, RTT 2 ms, 1 stream, uniform 256/1k/4k/16k: per-message beats the best fixed path (low-copy KV) by 5%.
- unshaped, RTT 2 ms, 1 stream, mostly short + long tail: per-message beats the best fixed path (low-copy KV) by 5%.
- unshaped, RTT 2 ms, with striping, uniform 256/1k/4k/16k: one path (striped KV) wins at every length, so per-message equals it.
- unshaped, RTT 2 ms, with striping, mostly short + long tail: one path (striped KV) wins at every length, so per-message equals it.
- unshaped, RTT 50 ms, 1 stream, uniform 256/1k/4k/16k: per-message beats the best fixed path (low-copy KV) by 5%.
- unshaped, RTT 50 ms, 1 stream, mostly short + long tail: per-message beats the best fixed path (low-copy KV) by 5%.
- unshaped, RTT 50 ms, with striping, uniform 256/1k/4k/16k: per-message is 44% slower than low-copy KV (a prediction picked the wrong path).
- unshaped, RTT 50 ms, with striping, mostly short + long tail: per-message is 47% slower than low-copy KV (a prediction picked the wrong path).
- 1000 Mbps, RTT 2 ms, 1 stream, uniform 256/1k/4k/16k: one path (text) wins at every length, so per-message equals it.
- 1000 Mbps, RTT 2 ms, 1 stream, mostly short + long tail: one path (text) wins at every length, so per-message equals it.
- 1000 Mbps, RTT 2 ms, with striping, uniform 256/1k/4k/16k: one path (text) wins at every length, so per-message equals it.
- 1000 Mbps, RTT 2 ms, with striping, mostly short + long tail: one path (text) wins at every length, so per-message equals it.

## Per-message choice vs fixed paths across link goodput (modeled, fig8)

text = re-prefill + latency; low-copy KV = pack + unpack + latency + bytes / goodput; per-message = the faster per length. Local bench medians; mean hand-off time per message.

| mix | goodput | always text | always low-copy KV | per-message | per-message vs best fixed |
|---|---|---|---|---|---|
| uniform 256/1k/4k/16k | 1 Gbps | 1.49 s | 5.19 s | 1.49 s | +0% |
| uniform 256/1k/4k/16k | 2 Gbps | 1.49 s | 2.70 s | 1.49 s | +0% |
| uniform 256/1k/4k/16k | 5 Gbps | 1.49 s | 1.20 s | 1.14 s | -5% |
| uniform 256/1k/4k/16k | 10 Gbps | 1.49 s | 0.70 s | 0.70 s | +0% |
| uniform 256/1k/4k/16k | 25 Gbps | 1.49 s | 0.40 s | 0.40 s | +0% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1 Gbps | 1.82 s | 6.40 s | 1.82 s | +0% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 2 Gbps | 1.82 s | 3.33 s | 1.82 s | +0% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 5 Gbps | 1.82 s | 1.48 s | 1.40 s | -5% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 10 Gbps | 1.82 s | 0.86 s | 0.86 s | +0% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 25 Gbps | 1.82 s | 0.50 s | 0.50 s | +0% |

uniform 256/1k/4k/16k: per-message beats both fixed paths by more than 1% only at 3.5-6.3 Gbps, by at most 8% (at 4.0 Gbps).

mostly short + long tail: per-message beats both fixed paths by more than 1% only at 3.5-6.3 Gbps, by at most 9% (at 4.0 Gbps).

## Receiver under load (prefill-loop: kvnet.gpu_load on the same GPU, medians)

unloaded -> loaded (ratio). Break-even = goodput above which sending KV beats re-prefill; [2x model] = the break-even if re-prefill were simply twice as slow, as the earlier modeled column assumed.

| tokens | re-prefill | low-copy floor | codec floor | break-even, low-copy | break-even, zero-copy |
|---|---|---|---|---|---|
| 1024 | 159 ms -> 303 ms (1.91x) | 38 ms -> 39 ms (1.03x) | 312 ms -> 320 ms (1.03x) | 7.8 Gbps -> 3.6 Gbps [2x model 3.4 Gbps] | 5.9 Gbps -> 3.1 Gbps [2x model 3.0 Gbps] |
| 4096 | 741 ms -> 1363 ms (1.84x) | 152 ms -> 161 ms (1.06x) | 1201 ms -> 1236 ms (1.03x) | 6.4 Gbps -> 3.1 Gbps [2x model 2.8 Gbps] | 5.1 Gbps -> 2.8 Gbps [2x model 2.5 Gbps] |

Stressor on ip-172-31-90-38: 0.17 requests/s (362 tokens/s) during the loaded bench, 0.19 requests/s before it.

Stressor on ip-172-31-90-60: 0.16 requests/s (356 tokens/s) during the loaded bench, 0.19 requests/s before it.

Under this load re-prefill slowed 1.84-1.91x and the low-copy floor 1.03-1.06x; the low-copy break-even fell at 2 of 2 lengths (loaded / unloaded 0.46-0.49x), so load moves the break-even toward sending KV.

## Send state vs recompute across GPUs and models

Per machine pair and model: the break-even goodput from that pair's own local measurements (low-copy floor; zero-copy = no copies at all, a bound), and where the pair also measured hand-offs across its unshaped link: the striped hand-off's achieved goodput and whether shipping the cache beat re-prefill. The formula predicts a win when its break-even is below the achieved goodput; 'agree' = prediction and measurement match.

| GPU | model | tokens | re-prefill | low-copy floor | break-even (low-copy) | zero-copy bound | achieved (striped) | measured: re-prefill / KV | agree |
|---|---|---|---|---|---|---|---|---|---|
| L4 | Qwen3-0.6B | 256 | 31 ms | 5 ms | 9.1 Gbps | 7.6 Gbps | - | - | - |
| L4 | Qwen3-0.6B | 512 | 31 ms | 10 ms | 21.9 Gbps | 15.1 Gbps | - | - | - |
| L4 | Qwen3-0.6B | 1k | 31 ms | 19 ms | 76.1 Gbps | 29.9 Gbps | - | - | - |
| L4 | Qwen3-0.6B | 2k | 70 ms | 38 ms | 57.5 Gbps | 26.7 Gbps | - | - | - |
| L4 | Qwen3-0.6B | 4k | 182 ms | 75 ms | 35.3 Gbps | 20.7 Gbps | - | - | - |
| L4 | Qwen3-0.6B | 8k | 484 ms | 150 ms | 22.5 Gbps | 15.5 Gbps | - | - | - |
| L4 | Qwen3-0.6B | 16k | 1329 ms | 300 ms | 14.6 Gbps | 11.3 Gbps | - | - | - |
| L4 | Qwen3-1.7B | 256 | 32 ms | 5 ms | 8.7 Gbps | 7.4 Gbps | 9.2 Gbps | 1.12x | yes |
| L4 | Qwen3-1.7B | 512 | 37 ms | 10 ms | 17.0 Gbps | 12.6 Gbps | - | - | - |
| L4 | Qwen3-1.7B | 1k | 71 ms | 19 ms | 18.0 Gbps | 13.2 Gbps | 9.7 Gbps | 0.63x | yes |
| L4 | Qwen3-1.7B | 2k | 150 ms | 38 ms | 16.7 Gbps | 12.5 Gbps | - | - | - |
| L4 | Qwen3-1.7B | 4k | 354 ms | 75 ms | 13.5 Gbps | 10.6 Gbps | 9.7 Gbps | 0.77x | yes |
| L4 | Qwen3-1.7B | 8k | 851 ms | 150 ms | 10.7 Gbps | 8.8 Gbps | - | - | - |
| L4 | Qwen3-1.7B | 16k | 2025 ms | 299 ms | 8.7 Gbps | 7.4 Gbps | 8.5 Gbps | 0.96x | yes |
| L4 | Qwen3-4B | 256 | 57 ms | 6 ms | 6.0 Gbps | 5.3 Gbps | - | - | - |
| L4 | Qwen3-4B | 512 | 88 ms | 12 ms | 8.0 Gbps | 6.9 Gbps | - | - | - |
| L4 | Qwen3-4B | 1k | 195 ms | 25 ms | 7.1 Gbps | 6.2 Gbps | - | - | - |
| L4 | Qwen3-4B | 2k | 373 ms | 48 ms | 7.4 Gbps | 6.5 Gbps | - | - | - |
| L4 | Qwen3-4B | 4k | 874 ms | 96 ms | 6.2 Gbps | 5.5 Gbps | - | - | - |
| L4 | Qwen3-4B | 8k | 2018 ms | 193 ms | 5.3 Gbps | 4.8 Gbps | - | - | - |
| L40S | Qwen3-0.6B | 256 | 30 ms | 5 ms | 9.3 Gbps | 7.8 Gbps | - | - | - |
| L40S | Qwen3-0.6B | 512 | 31 ms | 9 ms | 22.1 Gbps | 15.3 Gbps | - | - | - |
| L40S | Qwen3-0.6B | 1k | 30 ms | 18 ms | 82.6 Gbps | 31.6 Gbps | - | - | - |
| L40S | Qwen3-0.6B | 2k | 30 ms | 36 ms | never | 63.1 Gbps | - | - | - |
| L40S | Qwen3-0.6B | 4k | 45 ms | 72 ms | never | 82.8 Gbps | - | - | - |
| L40S | Qwen3-0.6B | 8k | 124 ms | 144 ms | never | 60.8 Gbps | - | - | - |
| L40S | Qwen3-0.6B | 16k | 376 ms | 288 ms | 170.5 Gbps | 39.9 Gbps | - | - | - |
| L40S | Qwen3-0.6B | 32k | 1125 ms | 576 ms | 54.8 Gbps | 26.7 Gbps | - | - | - |
| L40S | Qwen3-1.7B | 256 | 31 ms | 5 ms | 9.0 Gbps | 7.6 Gbps | 17.0 Gbps | 1.75x | yes |
| L40S | Qwen3-1.7B | 512 | 30 ms | 9 ms | 22.3 Gbps | 15.5 Gbps | - | - | - |
| L40S | Qwen3-1.7B | 1k | 30 ms | 18 ms | 78.9 Gbps | 31.1 Gbps | 14.3 Gbps | 0.38x | yes |
| L40S | Qwen3-1.7B | 2k | 41 ms | 36 ms | 409.6 Gbps | 45.9 Gbps | - | - | - |
| L40S | Qwen3-1.7B | 4k | 89 ms | 72 ms | 223.1 Gbps | 42.1 Gbps | 15.4 Gbps | 0.30x | yes |
| L40S | Qwen3-1.7B | 8k | 224 ms | 144 ms | 93.9 Gbps | 33.5 Gbps | - | - | - |
| L40S | Qwen3-1.7B | 16k | 603 ms | 288 ms | 47.8 Gbps | 24.9 Gbps | 15.7 Gbps | 0.49x | yes |
| L40S | Qwen3-1.7B | 32k | 1531 ms | 576 ms | 31.5 Gbps | 19.6 Gbps | - | - | - |
| L40S | Qwen3-4B | 256 | 39 ms | 6 ms | 9.1 Gbps | 7.7 Gbps | - | - | - |
| L40S | Qwen3-4B | 512 | 39 ms | 12 ms | 22.3 Gbps | 15.4 Gbps | - | - | - |
| L40S | Qwen3-4B | 1k | 53 ms | 24 ms | 40.9 Gbps | 22.8 Gbps | - | - | - |
| L40S | Qwen3-4B | 2k | 104 ms | 47 ms | 42.3 Gbps | 23.3 Gbps | - | - | - |
| L40S | Qwen3-4B | 4k | 226 ms | 93 ms | 36.3 Gbps | 21.4 Gbps | - | - | - |
| L40S | Qwen3-4B | 8k | 570 ms | 186 ms | 25.1 Gbps | 17.0 Gbps | - | - | - |
| L40S | Qwen3-4B | 16k | 1409 ms | 371 ms | 18.6 Gbps | 13.7 Gbps | - | - | - |
| L40S | Qwen3-8B | 256 | 41 ms | 6 ms | 8.6 Gbps | 7.3 Gbps | - | - | - |
| L40S | Qwen3-8B | 512 | 50 ms | 12 ms | 16.1 Gbps | 12.2 Gbps | - | - | - |
| L40S | Qwen3-8B | 1k | 81 ms | 24 ms | 21.2 Gbps | 15.0 Gbps | - | - | - |
| L40S | Qwen3-8B | 2k | 162 ms | 47 ms | 20.9 Gbps | 14.9 Gbps | - | - | - |
| L40S | Qwen3-8B | 4k | 361 ms | 92 ms | 18.0 Gbps | 13.4 Gbps | - | - | - |
| L40S | Qwen3-8B | 8k | 854 ms | 185 ms | 14.4 Gbps | 11.3 Gbps | - | - | - |
| L40S | Qwen3-8B | 16k | 1928 ms | 371 ms | 12.4 Gbps | 10.0 Gbps | - | - | - |
| T4 | Qwen3-0.6B | 256 | 40 ms | 10 ms | 7.9 Gbps | 5.9 Gbps | - | - | - |
| T4 | Qwen3-0.6B | 512 | 40 ms | 19 ms | 23.2 Gbps | 11.9 Gbps | - | - | - |
| T4 | Qwen3-0.6B | 1k | 78 ms | 38 ms | 23.9 Gbps | 12.1 Gbps | - | - | - |
| T4 | Qwen3-0.6B | 2k | 176 ms | 76 ms | 18.8 Gbps | 10.7 Gbps | - | - | - |
| T4 | Qwen3-0.6B | 4k | 415 ms | 152 ms | 14.3 Gbps | 9.1 Gbps | - | - | - |
| T4 | Qwen3-0.6B | 8k | 1102 ms | 304 ms | 9.4 Gbps | 6.8 Gbps | - | - | - |
| T4 | Qwen3-0.6B | 16k | 3455 ms | 608 ms | 5.3 Gbps | 4.4 Gbps | - | - | - |
| T4 | Qwen3-1.7B | 256 | 42 ms | 10 ms | 7.3 Gbps | 5.6 Gbps | 15.5 Gbps | 1.79x | yes |
| T4 | Qwen3-1.7B | 512 | 77 ms | 19 ms | 8.1 Gbps | 6.1 Gbps | - | - | - |
| T4 | Qwen3-1.7B | 1k | 159 ms | 38 ms | 7.8 Gbps | 5.9 Gbps | 13.7 Gbps | 1.52x | yes |
| T4 | Qwen3-1.7B | 2k | 335 ms | 76 ms | 7.3 Gbps | 5.6 Gbps | - | - | - |
| T4 | Qwen3-1.7B | 4k | 741 ms | 152 ms | 6.4 Gbps | 5.1 Gbps | 18.3 Gbps | 2.10x | yes |
| T4 | Qwen3-1.7B | 8k | 1771 ms | 304 ms | 5.1 Gbps | 4.2 Gbps | - | - | - |
| T4 | Qwen3-1.7B | 16k | 5019 ms | 605 ms | 3.4 Gbps | 3.0 Gbps | 21.4 Gbps | 3.87x | yes |
| T4 | Qwen3-4B | 256 | 96 ms | 13 ms | 3.6 Gbps | 3.1 Gbps | - | - | - |
| T4 | Qwen3-4B | 512 | 184 ms | 25 ms | 3.8 Gbps | 3.3 Gbps | - | - | - |
| T4 | Qwen3-4B | 1k | 367 ms | 49 ms | 3.8 Gbps | 3.3 Gbps | - | - | - |
| T4 | Qwen3-4B | 2k | 774 ms | 97 ms | 3.6 Gbps | 3.1 Gbps | - | - | - |
| T4 | Qwen3-4B | 4k | 1781 ms | 193 ms | 3.0 Gbps | 2.7 Gbps | - | - | - |
| T4 | Qwen3-4B | 8k | 4444 ms | 390 ms | 2.4 Gbps | 2.2 Gbps | - | - | - |

The break-even formula, computed from each pair's local measurements alone, agreed with the measured hand-off on 12 of 12 (GPU, model, length) points.

## GSM8K across models

Per model (its GPU in brackets; accuracy does not depend on it): each format's accuracy, payload and boxed share on the 100 items every model ran with every format (the same questions for all models, so their accuracies pair), and escalation on an unboxed answer.

| model | format | items | accuracy (95% CI) | payload | boxed |
|---|---|---|---|---|---|
| Qwen3-1.7B (T4) | text | 100 | 0.86 (0.78-0.91) | 0.0 MB | 1.00 |
| Qwen3-1.7B (T4) | kv_full | 100 | 0.79 (0.70-0.86) | 62.2 MB | 0.64 |
| Qwen3-1.7B (T4) | kv_int8 | 100 | 0.75 (0.66-0.82) | 31.6 MB | 0.67 |
| Qwen3-1.7B (T4) | kv_int4 | 100 | 0.62 (0.52-0.71) | 17.5 MB | 0.33 |
| Qwen3-1.7B (T4) | kv_topk | 100 | 0.84 (0.76-0.90) | 15.6 MB | 0.99 |
| Qwen3-1.7B (T4) | kv_latent_only | 100 | 0.86 (0.78-0.91) | 1.6 MB | 0.95 |
| Qwen3-1.7B (T4) | kv_drop_critic | 100 | 0.87 (0.79-0.92) | 40.5 MB | 0.98 |
| Qwen3-1.7B (T4) | kv_drop_planner | 100 | 0.81 (0.72-0.87) | 45.6 MB | 0.90 |
| Qwen3-1.7B (T4) | kv_drop_prompts | 100 | 0.86 (0.78-0.91) | 3.9 MB | 0.98 |
| Qwen3-1.7B (T4) | kv_drop_random | 100 | 0.75 (0.66-0.82) | 40.5 MB | 0.74 |
| Qwen3-1.7B (T4) | kv_drop_randspan | 100 | 0.80 (0.71-0.87) | 40.5 MB | 0.83 |
| Qwen3-8B (L40S) | text | 100 | 0.95 (0.89-0.98) | 0.0 MB | 1.00 |
| Qwen3-8B (L40S) | kv_full | 100 | 0.94 (0.88-0.97) | 79.9 MB | 0.99 |
| Qwen3-8B (L40S) | kv_int8 | 100 | 0.96 (0.90-0.98) | 40.6 MB | 1.00 |
| Qwen3-8B (L40S) | kv_int4 | 100 | 0.96 (0.90-0.98) | 22.5 MB | 0.99 |
| Qwen3-8B (L40S) | kv_topk | 100 | 0.95 (0.89-0.98) | 20.1 MB | 0.99 |
| Qwen3-8B (L40S) | kv_latent_only | 100 | 0.95 (0.89-0.98) | 2.1 MB | 0.96 |
| Qwen3-8B (L40S) | kv_drop_critic | 100 | 0.96 (0.90-0.98) | 52.1 MB | 1.00 |
| Qwen3-8B (L40S) | kv_drop_planner | 100 | 0.94 (0.88-0.97) | 58.7 MB | 0.99 |
| Qwen3-8B (L40S) | kv_drop_prompts | 100 | 0.96 (0.90-0.98) | 5.0 MB | 0.99 |
| Qwen3-8B (L40S) | kv_drop_random | 100 | 0.96 (0.90-0.98) | 52.1 MB | 0.99 |
| Qwen3-8B (L40S) | kv_drop_randspan | 100 | 0.97 (0.92-0.99) | 52.1 MB | 0.99 |

| model | escalation | accuracy | escalated | always text | always the first format |
|---|---|---|---|---|---|
| Qwen3-1.7B (T4) | kv_topk, unboxed -> text | 0.84 | 1% | 0.86 | 0.84 |
| Qwen3-1.7B (T4) | kv_latent_only, unboxed -> text | 0.88 | 5% | 0.86 | 0.86 |
| Qwen3-8B (L40S) | kv_topk, unboxed -> text | 0.95 | 1% | 0.95 | 0.95 |
| Qwen3-8B (L40S) | kv_latent_only, unboxed -> text | 0.95 | 4% | 0.95 | 0.95 |

## Network share of end-to-end time (compute pass + bwpass link model, RTT 2 ms)

Transport = encode + transfer + decode, mean per question; share = mean transport / mean end-to-end.

| format | payload | 10 Mbps: transport of e2e | 100 Mbps: transport of e2e | 1000 Mbps: transport of e2e |
|---|---|---|---|---|
| text | 0.0 MB | 0.0 s of 72.2 s (0%) | 0.0 s of 72.2 s (0%) | 0.0 s of 72.2 s (0%) |
| kv_full | 61.8 MB | 51.4 s of 75.4 s (68%) | 5.3 s of 29.4 s (18%) | 0.7 s of 24.8 s (3%) |
| kv_int8 | 31.4 MB | 26.7 s of 51.0 s (52%) | 3.3 s of 27.6 s (12%) | 1.0 s of 25.2 s (4%) |
| kv_int4 | 17.4 MB | 15.1 s of 40.2 s (37%) | 2.1 s of 27.2 s (8%) | 0.8 s of 25.9 s (3%) |
| kv_topk | 15.5 MB | 13.0 s of 42.3 s (31%) | 1.4 s of 30.7 s (5%) | 0.3 s of 29.6 s (1%) |
| kv_latent_only | 1.6 MB | 1.4 s of 38.5 s (4%) | 0.2 s of 37.3 s (1%) | 0.1 s of 37.2 s (0%) |

## Controller, live (per-message choice inside kvnet.agent, held-out items)

The sender asks the controller before reasoning; the link is estimated online (probe at connect, then every transfer), not given. Replay = compute pass (causal pass for kv_drop_* picks) + bwpass link model for the same items and picks; agreement = same pick as with the link known, re-run with profile `profiles/qwen3-1.7b_t4_final.json`; best fixed = fastest fixed format on these items (replay, picked afterwards on them: an optimistic baseline); vs best fixed = the controller's picks replayed against it, like for like (live e2e also carries the live run's transport and link). Results here are latency, picks, agreement and overhead; accuracy carries its Wilson 95% interval and, at ~10 items per link, cannot compare formats.

| link | n | link estimate | picks | live e2e | replay e2e | live acc (95% CI) | agreement | best fixed (replay) | vs best fixed (replay) | decision | probe |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 Mbps, RTT 2 ms | 10 | 10 Mbps | {'kv_topk': 3, 'kv_latent_only': 1, 'kv_drop_prompts': 6} | 55.0 s | 54.2 s | 0.70 [0.40-0.89] | 100% | kv_latent_only 50.2 s, acc 0.80 [0.49-0.94] | +8.0% | 3.4 ms | 217 ms |
| 100 Mbps, RTT 2 ms | 10 | 98 Mbps | {'kv_drop_critic': 10} | 22.0 s | 21.8 s | 0.90 [0.60-0.98] | 100% | kv_drop_critic 21.8 s, acc 0.90 [0.60-0.98] | +0.0% | 3.4 ms | 113 ms |
| 1000 Mbps, RTT 2 ms | 10 | 919 Mbps | {'kv_drop_critic': 10} | 19.0 s | 18.7 s | 0.90 [0.60-0.98] | 100% | kv_drop_critic 18.7 s, acc 0.90 [0.60-0.98] | +0.0% | 3.3 ms | 211 ms |

## Does crossing the network change an answer? (GSM8K)

The same question, format and seed as in the compute pass (loopback), sent a -> b. Hand-offs are deterministic, so the answer must be identical.

| runs | pairs | identical answers | same grade | formats |
|---|---|---|---|---|
| controller, live (a -> b) | 30 | 30 (100%) | 100% | kv_drop_critic, kv_drop_prompts, kv_latent_only, kv_topk |
| spot check (a -> b) | 90 | 90 (100%) | 100% | chain_kv, chain_kv_int8, chain_text, kv_full, kv_int8, text |

## Sustained bandwidth (iperf_sustain_P8: iperf3 a -> b, 8 streams, 300 s)

Per 10 s interval: min 13.5 / median 14.9 / max 17.9 Gbps (whole run 14.9 Gbps).

Sustained for 5.0 min at a median 14.9 Gbps, never below 10 Gbps.

## Sustained bandwidth of the other machine pairs (iperf3 a -> b, multi-stream, unshaped)

| pair | streams | duration | per-interval min / median / max | whole run |
|---|---|---|---|---|
| L4 | 8 | 300 s | 9.1 / 9.1 / 10.5 Gbps | 9.1 Gbps |
| L40S | 8 | 300 s | 18.4 / 18.7 / 19.5 Gbps | 18.8 Gbps |

## What the shaped links delivered (iperf3 a -> b, per netem setting)

Delivered rate with one stream and with several (median per-second rate after the first second; tuned = the run's TCP settings, scripts/host_setup.sh; untuned = Ubuntu's defaults, link_check.sh UNTUNED=1, for the record); of set = the several-stream rate against the setting.

| pair | setting | TCP tuned | 1 stream | several streams | of set |
|---|---|---|---|---|---|
| L4 | 8000 Mbps, RTT 2 ms | yes | 4.97 Gbps | 8.87 Gbps (x8) | 111% |
| L4 | 4000 Mbps, RTT 2 ms | yes | 3.97 Gbps | 4.46 Gbps (x8) | 111% |
| L4 | 2000 Mbps, RTT 2 ms | yes | 2.17 Gbps | 2.22 Gbps (x8) | 111% |
| L40S | 16000 Mbps, RTT 2 ms | yes | 4.96 Gbps | 17.70 Gbps (x8) | 111% |
| L40S | 8000 Mbps, RTT 2 ms | yes | 4.97 Gbps | 8.90 Gbps (x8) | 111% |
| L40S | 4000 Mbps, RTT 2 ms | yes | 3.97 Gbps | 4.45 Gbps (x8) | 111% |
| T4 | 6000 Mbps, RTT 2 ms | yes | 4.96 Gbps | 6.68 Gbps (x8) | 111% |
| T4 | 4000 Mbps, RTT 2 ms | yes | 3.97 Gbps | 4.44 Gbps (x8) | 111% |
| T4 | 3000 Mbps, RTT 2 ms | yes | 2.98 Gbps | 3.33 Gbps (x8) | 111% |
| T4 | 2000 Mbps, RTT 2 ms | yes | 2.17 Gbps | 2.21 Gbps (x8) | 111% |
| T4 | unshaped, RTT 50 ms | no | 0.62 Gbps | 4.57 Gbps (x8) | - |
| T4 | 1000 Mbps, RTT 50 ms | no | 0.52 Gbps | 1.01 Gbps (x8) | 101% |
| T4 | unshaped, RTT 50 ms | yes | 1.99 Gbps | 2.20 Gbps (x8) | - |
| T4 | 1000 Mbps, RTT 50 ms | yes | 1.11 Gbps | 1.10 Gbps (x8) | 110% |

## Causal test: does the Critic's prompt make the Judger copy its template? (200 items, Qwen3-1.7B)

The sender's latent cache is [prompt][latent steps] per agent (Planner, Critic, Refiner). kv_drop_critic removes the Critic's prompt span; kv_drop_planner (control) removes the Planner's except the first 4 attention-sink positions; kv_drop_prompts keeps only the sinks and the latent steps. kv_drop_random / kv_drop_randspan (size-matched controls) remove as many positions as kv_drop_critic, scattered / as one run, from the Planner's and Refiner's prompts (never sinks or latent steps; seeded per item). Kept keys are re-rotated. All formats of an item share one sender generation. lost/gained = kv_full yes and this format no / the reverse; p = exact McNemar; Holm = adjusted over this model's 26 tests. Accuracy among boxed answers is compared on the items boxed under both formats (each format's own boxed items differ: the drop changes boxing).

| format | n | boxed | boxed: lost/gained | acc (95% CI) | acc: lost/gained | both boxed: n, acc kv_full / this | both boxed: lost/gained | payload | positions kept | dropped |
|---|---|---|---|---|---|---|---|---|---|---|
| kv_full | 200 | 0.65 | - | 0.81 (0.74-0.85) | - | - | - | 61.8 MB | 539.0 | 0.0 |
| kv_drop_critic | 200 | 0.99 | 2/70 (p = 1.11e-18; Holm 2.34e-17) | 0.90 (0.84-0.93) | 4/22 (p = 0.000534; Holm 0.00747) | 128, 0.88 / 0.93 | 1/8 (p = 0.0391; Holm 0.43) | 40.3 MB | 351.0 | 188.0 |
| kv_drop_planner | 200 | 0.92 | 8/61 (p = 3.24e-11; Holm 5.51e-10) | 0.84 (0.79-0.89) | 12/20 (p = 0.215; Holm 1) | 122, 0.88 / 0.89 | 4/6 (p = 0.754; Holm 1) | 45.4 MB | 396.0 | 143.0 |
| kv_drop_prompts | 200 | 0.98 | 3/69 (p = 2.64e-17; Holm 5.27e-16) | 0.89 (0.83-0.92) | 5/21 (p = 0.00249; Holm 0.0299) | 127, 0.87 / 0.90 | 2/6 (p = 0.289; Holm 1) | 3.9 MB | 34.0 | 505.0 |
| kv_drop_random | 200 | 0.73 | 25/41 (p = 0.064; Holm 0.64) | 0.78 (0.72-0.83) | 17/12 (p = 0.458; Holm 1) | 105, 0.90 / 0.88 | 5/3 (p = 0.727; Holm 1) | 40.3 MB | 351.0 | 188.0 |
| kv_drop_randspan | 200 | 0.85 | 16/56 (p = 2.4e-06; Holm 3.6e-05) | 0.83 (0.77-0.88) | 11/16 (p = 0.442; Holm 1) | 114, 0.89 / 0.88 | 4/3 (p = 1; Holm 1) | 40.3 MB | 351.0 | 188.0 |

Why answers are unboxed: Critic template anywhere in the answer; unfinished = thinking never closed (token cap); plan-style = after </think>, Planner/Refiner-style headings or a step list instead of an answer.

| format | unboxed | Critic template | plan-style | unfinished | other | Critic template, all answers | template: lost/gained |
|---|---|---|---|---|---|---|---|
| kv_full | 70 | 69 | 0 | 1 | 0 | 0.94 | - |
| kv_drop_critic | 2 | 0 | 0 | 2 | 0 | 0.00 | 188/0 (p = 5.1e-57; Holm 1.27e-55) |
| kv_drop_planner | 17 | 17 | 0 | 0 | 0 | 0.64 | 61/1 (p = 2.73e-17; Holm 5.27e-16) |
| kv_drop_prompts | 4 | 0 | 0 | 4 | 0 | 0.00 | 188/0 (p = 5.1e-57; Holm 1.27e-55) |
| kv_drop_random | 54 | 53 | 0 | 1 | 0 | 0.95 | 4/7 (p = 0.549; Holm 1) |
| kv_drop_randspan | 30 | 28 | 0 | 2 | 0 | 0.91 | 15/8 (p = 0.21; Holm 1) |

kv_drop_critic against kv_drop_planner (not size-matched: it drops a median 143 positions, kv_drop_critic 188), paired directly: boxed share 99% vs 92%: higher after kv_drop_critic (p = 0.000729; Holm 0.00947); Critic template 0% vs 64%: higher after kv_drop_planner (p = 5.88e-39; Holm 1.29e-37). A specific effect of the Critic's prompt needs this direct difference, not one test significant and the other not.

Size-matched control kv_drop_random: as many positions as kv_drop_critic drops (equal on 200 of 200 items), scattered positions from the other agents' prompts (median 86 from the Planner's block, 103 from the Refiner's). Against kv_drop_critic: boxed share 99% vs 73%: higher after kv_drop_critic (p = 6.11e-15; Holm 1.1e-13); Critic template 0% vs 96%: higher after kv_drop_random (p = 6.37e-58; Holm 1.66e-56).

Size-matched control kv_drop_randspan: as many positions as kv_drop_critic drops (equal on 200 of 200 items), one contiguous run from the other agents' prompts (median 74 from the Planner's block, 114 from the Refiner's). Against kv_drop_critic: boxed share 99% vs 85%: higher after kv_drop_critic (p = 2.46e-07; Holm 3.94e-06); Critic template 0% vs 90%: higher after kv_drop_randspan (p = 6.53e-55; Holm 1.5e-53).

No fallback to plan-style output after kv_drop_critic: 0 plan-style unboxed answers (kv_full: 0).

Reproducibility: these formats ran in the compute pass itself, on the same sender generations as every other format, so there is no second kv_full run to compare with.

## Causal test: does the Critic's prompt make the Judger copy its template? (100 items, Qwen3-8B)

The sender's latent cache is [prompt][latent steps] per agent (Planner, Critic, Refiner). kv_drop_critic removes the Critic's prompt span; kv_drop_planner (control) removes the Planner's except the first 4 attention-sink positions; kv_drop_prompts keeps only the sinks and the latent steps. kv_drop_random / kv_drop_randspan (size-matched controls) remove as many positions as kv_drop_critic, scattered / as one run, from the Planner's and Refiner's prompts (never sinks or latent steps; seeded per item). Kept keys are re-rotated. All formats of an item share one sender generation. lost/gained = kv_full yes and this format no / the reverse; p = exact McNemar; Holm = adjusted over this model's 26 tests. Accuracy among boxed answers is compared on the items boxed under both formats (each format's own boxed items differ: the drop changes boxing).

| format | n | boxed | boxed: lost/gained | acc (95% CI) | acc: lost/gained | both boxed: n, acc kv_full / this | both boxed: lost/gained | payload | positions kept | dropped |
|---|---|---|---|---|---|---|---|---|---|---|
| kv_full | 100 | 0.99 | - | 0.94 (0.88-0.97) | - | - | - | 79.9 MB | 542.0 | 0.0 |
| kv_drop_critic | 100 | 1.00 | 0/1 (p = 1; Holm 1) | 0.96 (0.90-0.98) | 1/3 (p = 0.625; Holm 1) | 99, 0.95 / 0.97 | 1/3 (p = 0.625; Holm 1) | 52.1 MB | 353.0 | 189.0 |
| kv_drop_planner | 100 | 0.99 | 0/0 (p = 1; Holm 1) | 0.94 (0.88-0.97) | 1/1 (p = 1; Holm 1) | 99, 0.95 / 0.95 | 1/1 (p = 1; Holm 1) | 58.7 MB | 398.0 | 144.0 |
| kv_drop_prompts | 100 | 0.99 | 0/0 (p = 1; Holm 1) | 0.96 (0.90-0.98) | 0/2 (p = 0.5; Holm 1) | 99, 0.95 / 0.97 | 0/2 (p = 0.5; Holm 1) | 5.0 MB | 34.0 | 508.0 |
| kv_drop_random | 100 | 0.99 | 0/0 (p = 1; Holm 1) | 0.96 (0.90-0.98) | 0/2 (p = 0.5; Holm 1) | 99, 0.95 / 0.97 | 0/2 (p = 0.5; Holm 1) | 52.1 MB | 353.0 | 189.0 |
| kv_drop_randspan | 100 | 0.99 | 0/0 (p = 1; Holm 1) | 0.97 (0.92-0.99) | 0/3 (p = 0.25; Holm 1) | 99, 0.95 / 0.98 | 0/3 (p = 0.25; Holm 1) | 52.1 MB | 353.0 | 189.0 |

Why answers are unboxed: Critic template anywhere in the answer; unfinished = thinking never closed (token cap); plan-style = after </think>, Planner/Refiner-style headings or a step list instead of an answer.

| format | unboxed | Critic template | plan-style | unfinished | other | Critic template, all answers | template: lost/gained |
|---|---|---|---|---|---|---|---|
| kv_full | 1 | 0 | 0 | 1 | 0 | 0.01 | - |
| kv_drop_critic | 0 | 0 | 0 | 0 | 0 | 0.00 | 1/0 (p = 1; Holm 1) |
| kv_drop_planner | 1 | 0 | 0 | 1 | 0 | 0.00 | 1/0 (p = 1; Holm 1) |
| kv_drop_prompts | 1 | 0 | 0 | 1 | 0 | 0.00 | 1/0 (p = 1; Holm 1) |
| kv_drop_random | 1 | 0 | 0 | 0 | 1 | 0.00 | 1/0 (p = 1; Holm 1) |
| kv_drop_randspan | 1 | 0 | 0 | 1 | 0 | 0.01 | 1/1 (p = 1; Holm 1) |

kv_drop_critic against kv_drop_planner (not size-matched: it drops a median 144 positions, kv_drop_critic 189), paired directly: boxed share 100% vs 99%: no evidence of a difference (p = 1); Critic template 0% vs 0%: no evidence of a difference (p = 1). A specific effect of the Critic's prompt needs this direct difference, not one test significant and the other not.

Size-matched control kv_drop_random: as many positions as kv_drop_critic drops (equal on 100 of 100 items), scattered positions from the other agents' prompts (median 88 from the Planner's block, 103 from the Refiner's). Against kv_drop_critic: boxed share 100% vs 99%: no evidence of a difference (p = 1); Critic template 0% vs 0%: no evidence of a difference (p = 1).

Size-matched control kv_drop_randspan: as many positions as kv_drop_critic drops (equal on 100 of 100 items), one contiguous run from the other agents' prompts (median 80 from the Planner's block, 112 from the Refiner's). Against kv_drop_critic: boxed share 100% vs 99%: no evidence of a difference (p = 1); Critic template 0% vs 1%: no evidence of a difference (p = 1).

No fallback to plan-style output after kv_drop_critic: 0 plan-style unboxed answers (kv_full: 0).

## GSM8K accuracy over several draws (seeds)

The Judger samples, so one pass is one draw of every answer; each GSM8K pass ran once per seed. Accuracy = per question, the share of draws answered correctly, averaged over questions; 95% intervals by bootstrap over questions; p = paired sign-flip test over questions. Every number here is on the questions all draws of all formats answered. Timing does not depend on the seed (the other sections use the seed-42 pass).

### Qwen3-1.7B: 3 draws (seeds 42, 43, 44), 200 questions (GPU by draw: 42 T4, 43 L40S, 44 L40S; the same fp16 weights, so draws differ by sampling and the GPUs' rounding)

| format | accuracy (95% CI) | per draw | questions whose grade changes between draws | boxed | Critic template | at the token cap |
|---|---|---|---|---|---|---|
| text | 0.875 (0.830-0.917) | 0.86 / 0.88 / 0.89 | 7% | 1.00 | 0.00 | 0% |
| kv_full | 0.805 (0.758-0.850) | 0.81 / 0.82 / 0.79 | 21% | 0.64 | 0.94 | 1% |
| kv_int8 | 0.795 (0.752-0.838) | 0.80 / 0.80 / 0.79 | 29% | 0.65 | 0.94 | 0% |
| kv_int4 | 0.618 (0.565-0.672) | 0.59 / 0.64 / 0.62 | 41% | 0.35 | 0.98 | 0% |
| kv_topk | 0.855 (0.808-0.897) | 0.86 / 0.85 / 0.84 | 10% | 0.99 | 0.06 | 1% |
| kv_latent_only | 0.870 (0.828-0.910) | 0.86 / 0.85 / 0.90 | 12% | 0.98 | 0.00 | 3% |
| kv_drop_critic | 0.865 (0.823-0.903) | 0.90 / 0.85 / 0.85 | 14% | 0.99 | 0.00 | 1% |
| kv_drop_planner | 0.832 (0.788-0.873) | 0.84 / 0.81 / 0.84 | 20% | 0.92 | 0.64 | 1% |
| kv_drop_prompts | 0.887 (0.847-0.925) | 0.89 / 0.87 / 0.91 | 9% | 0.98 | 0.00 | 2% |
| kv_drop_random | 0.785 (0.738-0.830) | 0.78 / 0.78 / 0.80 | 28% | 0.71 | 0.94 | 1% |
| kv_drop_randspan | 0.822 (0.778-0.863) | 0.83 / 0.83 / 0.80 | 24% | 0.83 | 0.89 | 1% |

Noise floor: one format's accuracy moved by up to 4.5 points between draws (kv_drop_critic; median over formats 3.5). A single pass cannot resolve differences between formats smaller than that; the paired intervals below can.

Noise floor on one GPU (L40S: seeds 43, 44): up to 4.0 points (kv_latent_only; median 2.5), against 4.5 across all draws.

GPU against GPU: T4 draws (seeds 42) minus L40S draws (seeds 43, 44), accuracy in points, paired over questions:

| format | difference (95% CI) | p | Holm |
|---|---|---|---|
| text | -1.5 (-4.5 to +1.5) | 0.424 | 1 |
| kv_full | +0.0 (-4.5 to +4.2) | 1 | 1 |
| kv_int8 | +0.8 (-5.0 to +6.5) | 0.868 | 1 |
| kv_int4 | -3.5 (-10.0 to +3.0) | 0.35 | 1 |
| kv_topk | +1.5 (-1.5 to +4.2) | 0.4 | 1 |
| kv_latent_only | -1.5 (-5.0 to +2.0) | 0.492 | 1 |
| kv_drop_critic | +4.5 (+1.0 to +8.2) | 0.0202 | 0.222 |
| kv_drop_planner | +2.0 (-3.0 to +7.0) | 0.508 | 1 |
| kv_drop_prompts | -0.2 (-3.5 to +3.0) | 1 | 1 |
| kv_drop_random | -0.8 (-6.2 to +4.5) | 0.853 | 1 |
| kv_drop_randspan | +1.2 (-3.2 to +5.8) | 0.662 | 1 |

Paired against kv_full (format minus kv_full, in points; per draw = the same difference within each single draw; Holm = p adjusted over these 10 accuracy comparisons):

| format | accuracy (95% CI) | p | Holm | per draw | boxed share (95% CI) | Critic template share (95% CI) |
|---|---|---|---|---|---|---|
| text | +7.0 (+3.5 to +10.7) | 0.0002 | 0.0016 | +6.0 / +5.0 / +10.0 | +36.5 (+31.8 to +41.0) | -93.5 (-95.8 to -90.8) |
| kv_int8 | -1.0 (-4.3 to +2.3) | 0.625 | 0.86 | -0.5 / -3.0 / +0.5 | +1.7 (-3.5 to +7.0) | +0.8 (-1.0 to +2.8) |
| kv_int4 | -18.7 (-23.2 to -14.2) | 0.0001 | 0.001 | -21.0 / -19.0 / -16.0 | -28.2 (-34.0 to -22.3) | +5.0 (+2.7 to +7.7) |
| kv_topk | +5.0 (+1.2 to +9.0) | 0.0185 | 0.0925 | +6.0 / +3.0 / +6.0 | +35.2 (+30.5 to +39.8) | -88.0 (-91.3 to -84.3) |
| kv_latent_only | +6.5 (+2.8 to +10.2) | 0.001 | 0.006 | +5.5 / +3.0 / +11.0 | +34.3 (+29.7 to +39.2) | -93.5 (-95.8 to -90.8) |
| kv_drop_critic | +6.0 (+2.7 to +9.3) | 0.0005 | 0.0035 | +9.0 / +2.5 / +6.5 | +35.3 (+30.7 to +40.0) | -93.5 (-95.8 to -90.8) |
| kv_drop_planner | +2.7 (-1.0 to +6.3) | 0.198 | 0.792 | +4.0 / -1.5 / +5.5 | +28.5 (+24.0 to +33.2) | -30.0 (-34.7 to -25.2) |
| kv_drop_prompts | +8.2 (+4.7 to +11.8) | 0.0001 | 0.001 | +8.0 / +4.5 / +12.0 | +34.5 (+29.7 to +39.2) | -93.5 (-95.8 to -90.8) |
| kv_drop_random | -2.0 (-5.3 to +1.7) | 0.287 | 0.86 | -2.5 / -5.0 / +1.5 | +8.0 (+3.3 to +12.7) | +0.7 (-1.3 to +2.8) |
| kv_drop_randspan | +1.7 (-1.7 to +5.0) | 0.399 | 0.86 | +2.5 / +1.0 / +1.5 | +19.5 (+14.8 to +24.5) | -5.0 (-7.7 to -2.2) |

Escalation over draws (send the compressed cache; if that draw's answer is unboxed, use the same draw's written-reasoning answer):

| policy | accuracy (95% CI) | per draw | escalated (cases, all draws) |
|---|---|---|---|
| always text | 0.875 (0.830-0.917) | 0.86 / 0.88 / 0.89 | - |
| always kv_topk | 0.855 (0.808-0.897) | 0.86 / 0.85 / 0.84 | - |
| kv_topk, unboxed -> text | 0.857 (0.812-0.897) | 0.86 / 0.85 / 0.85 | 1% (8) |
| always kv_latent_only | 0.870 (0.828-0.910) | 0.86 / 0.85 / 0.90 | - |
| kv_latent_only, unboxed -> text | 0.878 (0.837-0.917) | 0.88 / 0.86 / 0.90 | 2% (13) |

Controller replay over draws (100 held-out questions, RTT 2 ms; the replay's picks, each scored by its share of correct draws):

| bw | policy | accuracy (95% CI) | picks |
|---|---|---|---|
| 10 | fixed:text | 0.880 (0.820-0.937) |  |
| 10 | fixed:kv_full | 0.800 (0.733-0.863) |  |
| 10 | fixed:kv_int8 | 0.797 (0.737-0.853) |  |
| 10 | cost@0 | 0.880 (0.820-0.933) | {'kv_drop_prompts': 100} |
| 10 | cost@0.1 | 0.860 (0.800-0.920) | {'kv_drop_prompts': 73, 'kv_topk': 20, 'kv_latent_only': 7} |
| 10 | cost@0.2 | 0.860 (0.800-0.920) | {'kv_drop_prompts': 73, 'kv_topk': 20, 'kv_latent_only': 7} |
| 10 | cost@1 | 0.717 (0.643-0.787) | {'kv_drop_prompts': 34, 'kv_int4': 59, 'kv_latent_only': 7} |
| 100 | fixed:text | 0.880 (0.820-0.937) |  |
| 100 | fixed:kv_full | 0.800 (0.733-0.863) |  |
| 100 | fixed:kv_int8 | 0.797 (0.737-0.853) |  |
| 100 | cost@0 | 0.880 (0.820-0.933) | {'kv_drop_prompts': 100} |
| 100 | cost@0.1 | 0.873 (0.817-0.927) | {'kv_drop_critic': 100} |
| 100 | cost@0.2 | 0.873 (0.817-0.927) | {'kv_drop_critic': 100} |
| 100 | cost@1 | 0.757 (0.683-0.823) | {'kv_int4': 38, 'kv_drop_critic': 62} |
| 1000 | fixed:text | 0.880 (0.820-0.937) |  |
| 1000 | fixed:kv_full | 0.800 (0.733-0.863) |  |
| 1000 | fixed:kv_int8 | 0.797 (0.737-0.853) |  |
| 1000 | cost@0 | 0.880 (0.820-0.933) | {'kv_drop_prompts': 100} |
| 1000 | cost@0.1 | 0.873 (0.817-0.927) | {'kv_drop_critic': 100} |
| 1000 | cost@0.2 | 0.873 (0.817-0.927) | {'kv_drop_critic': 100} |
| 1000 | cost@1 | 0.873 (0.817-0.927) | {'kv_drop_critic': 100} |

### Qwen3-8B: 3 draws (seeds 42, 43, 44), 100 questions

| format | accuracy (95% CI) | per draw | questions whose grade changes between draws | boxed | Critic template | at the token cap |
|---|---|---|---|---|---|---|
| text | 0.953 (0.910-0.987) | 0.95 / 0.95 / 0.96 | 2% | 1.00 | 0.00 | 0% |
| kv_full | 0.953 (0.913-0.987) | 0.94 / 0.96 / 0.96 | 3% | 0.99 | 0.01 | 1% |
| kv_int8 | 0.963 (0.923-0.993) | 0.96 / 0.96 / 0.97 | 1% | 0.99 | 0.00 | 1% |
| kv_int4 | 0.963 (0.927-0.993) | 0.96 / 0.96 / 0.97 | 2% | 0.99 | 0.00 | 1% |
| kv_topk | 0.950 (0.907-0.983) | 0.95 / 0.94 / 0.96 | 2% | 0.99 | 0.00 | 1% |
| kv_latent_only | 0.950 (0.900-0.990) | 0.95 / 0.95 / 0.95 | 0% | 0.98 | 0.00 | 2% |
| kv_drop_critic | 0.960 (0.920-0.990) | 0.96 / 0.96 / 0.96 | 2% | 1.00 | 0.00 | 0% |
| kv_drop_planner | 0.950 (0.910-0.983) | 0.94 / 0.94 / 0.97 | 5% | 0.99 | 0.00 | 1% |
| kv_drop_prompts | 0.950 (0.907-0.983) | 0.96 / 0.95 / 0.94 | 2% | 0.98 | 0.00 | 2% |
| kv_drop_random | 0.953 (0.910-0.987) | 0.96 / 0.94 / 0.96 | 2% | 0.99 | 0.00 | 1% |
| kv_drop_randspan | 0.963 (0.927-0.993) | 0.97 / 0.97 / 0.95 | 2% | 0.99 | 0.00 | 1% |

Noise floor: one format's accuracy moved by up to 3.0 points between draws (kv_drop_planner; median over formats 2.0). A single pass cannot resolve differences between formats smaller than that; the paired intervals below can.

Paired against kv_full (format minus kv_full, in points; per draw = the same difference within each single draw; Holm = p adjusted over these 10 accuracy comparisons):

| format | accuracy (95% CI) | p | Holm | per draw | boxed share (95% CI) | Critic template share (95% CI) |
|---|---|---|---|---|---|---|
| text | +0.0 (-2.0 to +2.3) | 1 | 1 | +1.0 / -1.0 / +0.0 | +1.0 (+0.0 to +3.0) | -0.7 (-1.7 to +0.0) |
| kv_int8 | +1.0 (+0.0 to +2.7) | 0.506 | 1 | +2.0 / +0.0 / +1.0 | +0.3 (+0.0 to +1.0) | -0.7 (-1.7 to +0.0) |
| kv_int4 | +1.0 (+0.0 to +2.3) | 0.257 | 1 | +2.0 / +0.0 / +1.0 | +0.3 (+0.0 to +1.0) | -0.7 (-1.7 to +0.0) |
| kv_topk | -0.3 (-2.3 to +1.7) | 1 | 1 | +1.0 / -2.0 / +0.0 | -0.3 (-1.0 to +0.0) | -0.7 (-1.7 to +0.0) |
| kv_latent_only | -0.3 (-2.3 to +1.7) | 1 | 1 | +1.0 / -1.0 / -1.0 | -1.3 (-3.0 to +0.0) | -0.7 (-1.7 to +0.0) |
| kv_drop_critic | +0.7 (-1.3 to +3.3) | 1 | 1 | +2.0 / +0.0 / +0.0 | +0.7 (+0.0 to +2.0) | -0.7 (-1.7 to +0.0) |
| kv_drop_planner | -0.3 (-2.0 to +1.0) | 1 | 1 | +0.0 / -2.0 / +1.0 | +0.3 (+0.0 to +1.0) | -0.3 (-1.7 to +0.7) |
| kv_drop_prompts | -0.3 (-2.0 to +1.7) | 1 | 1 | +2.0 / -1.0 / -2.0 | -0.7 (-1.7 to +0.0) | -0.7 (-1.7 to +0.0) |
| kv_drop_random | +0.0 (-2.0 to +1.3) | 1 | 1 | +2.0 / -2.0 / +0.0 | -0.3 (-1.0 to +0.0) | -0.3 (-1.3 to +0.7) |
| kv_drop_randspan | +1.0 (-0.3 to +3.0) | 0.495 | 1 | +3.0 / +1.0 / -1.0 | +0.3 (+0.0 to +1.0) | -0.3 (-1.3 to +0.7) |

Escalation over draws (send the compressed cache; if that draw's answer is unboxed, use the same draw's written-reasoning answer):

| policy | accuracy (95% CI) | per draw | escalated (cases, all draws) |
|---|---|---|---|
| always text | 0.953 (0.910-0.987) | 0.95 / 0.95 / 0.96 | - |
| always kv_topk | 0.950 (0.907-0.983) | 0.95 / 0.94 / 0.96 | - |
| kv_topk, unboxed -> text | 0.953 (0.910-0.987) | 0.95 / 0.95 / 0.96 | 1% (4) |
| always kv_latent_only | 0.950 (0.900-0.990) | 0.95 / 0.95 / 0.95 | - |
| kv_latent_only, unboxed -> text | 0.950 (0.900-0.990) | 0.95 / 0.95 / 0.95 | 2% (7) |

Accuracy by model over draws (100 questions every model answered; 95% bootstrap over questions):

| format | Qwen3-1.7B | Qwen3-8B | Qwen3-8B - Qwen3-1.7B (points, 95% CI) |
|---|---|---|---|
| text | 0.873 (0.810-0.930) | 0.953 (0.910-0.990) | +8.0 (+3.3 to +13.7) |
| kv_full | 0.797 (0.730-0.863) | 0.953 (0.910-0.987) | +15.7 (+10.0 to +22.0) |
| kv_int8 | 0.770 (0.707-0.830) | 0.963 (0.923-0.993) | +19.3 (+14.0 to +25.0) |
| kv_int4 | 0.623 (0.550-0.703) | 0.963 (0.923-0.993) | +34.0 (+25.7 to +42.0) |
| kv_topk | 0.833 (0.767-0.897) | 0.950 (0.907-0.987) | +11.7 (+5.3 to +18.7) |
| kv_latent_only | 0.860 (0.800-0.917) | 0.950 (0.900-0.990) | +9.0 (+3.7 to +14.7) |
| kv_drop_critic | 0.843 (0.780-0.907) | 0.960 (0.920-0.993) | +11.7 (+6.7 to +17.3) |
| kv_drop_planner | 0.797 (0.727-0.860) | 0.950 (0.907-0.983) | +15.3 (+9.3 to +21.3) |
| kv_drop_prompts | 0.870 (0.810-0.927) | 0.950 (0.903-0.987) | +8.0 (+3.0 to +13.3) |
| kv_drop_random | 0.760 (0.690-0.827) | 0.953 (0.910-0.990) | +19.3 (+13.0 to +25.7) |
| kv_drop_randspan | 0.803 (0.740-0.863) | 0.963 (0.923-0.993) | +16.0 (+9.7 to +22.3) |

## Long-document QA: which hand-off wins per document length (148 items, Qwen3-1.7B)

The sender reads a LongBench-E multifieldqa_en document plus the question; the receiver gets only the question and the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; doc_kv_noinstr = without the sender's instruction span. Mean per bucket, on the documents every format measured on that link finished (n); F1 / EM as LongBench scores them.

| link | doc tokens | n | notes: e2e, F1 | doc_text: e2e, F1 | doc_kv: e2e, F1 | doc_kv_noinstr: e2e, F1 | fastest | best F1 |
|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 4.1 s, 0.47 | 1.6 s, 0.41 | 1.5 s, 0.41 | 2.3 s, 0.37 | doc_kv | notes |
| unshaped, RTT 2 ms | 2-4k | 30 | 3.7 s, 0.54 | 1.8 s, 0.53 | 1.5 s, 0.53 | 3.0 s, 0.53 | doc_kv | notes |
| unshaped, RTT 2 ms | 4-8k | 48 | 5.9 s, 0.44 | 3.7 s, 0.49 | 3.0 s, 0.49 | 6.0 s, 0.44 | doc_kv | doc_text |
| unshaped, RTT 2 ms | 8-16k | 62 | 10.1 s, 0.47 | 6.8 s, 0.40 | 5.2 s, 0.40 | 10.4 s, 0.42 | doc_kv | notes |
| 2000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.6 s, 0.41 | 2.1 s, 0.41 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.8 s, 0.53 | 2.7 s, 0.53 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 4-8k | 48 | - | 3.7 s, 0.49 | 5.3 s, 0.49 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 8-16k | 62 | - | 6.8 s, 0.40 | 9.1 s, 0.40 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.6 s, 0.41 | 1.7 s, 0.41 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.8 s, 0.53 | 2.0 s, 0.53 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | - | 3.7 s, 0.49 | 3.9 s, 0.49 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | - | 6.8 s, 0.40 | 6.7 s, 0.40 | - | doc_kv | doc_text |
| 6000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.6 s, 0.41 | 1.6 s, 0.41 | - | doc_kv | doc_text |
| 6000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.8 s, 0.53 | 1.7 s, 0.53 | - | doc_kv | doc_text |
| 6000 Mbps, RTT 2 ms | 4-8k | 48 | - | 3.7 s, 0.49 | 3.4 s, 0.49 | - | doc_kv | doc_text |
| 6000 Mbps, RTT 2 ms | 8-16k | 62 | - | 6.8 s, 0.40 | 5.9 s, 0.40 | - | doc_kv | doc_text |

The links as the cache transfers saw them (doc_kv: payload bytes x 8 / transfer time, median; a setting netem cannot hold delivers less than its label):

| link | transfers | goodput | of set |
|---|---|---|---|
| unshaped, RTT 2 ms | 148 | 10.23 Gbps | - |
| 2000 Mbps, RTT 2 ms | 148 | 1.98 Gbps | 99% |
| 4000 Mbps, RTT 2 ms | 148 | 3.96 Gbps | 99% |
| 6000 Mbps, RTT 2 ms | 148 | 5.90 Gbps | 98% |

Per-message choice (fit on half the items, scored on the other half, alternating within each length bucket; formats within 0.05 F1 of the best on the fitted half):

| link | held-out items | allowed | per-message: e2e, F1, picks | best fixed: e2e, F1 | per-message vs best fixed |
|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 74 | notes, doc_text, doc_kv, doc_kv_noinstr | 3.6 s, 0.44, {'doc_text': 8, 'doc_kv': 66} | doc_kv 3.5 s, 0.44 | +0% e2e [+0%, +1%], +0.00 F1 |
| 2000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 4.5 s, 0.44, {'doc_text': 74} | doc_text 4.5 s, 0.44 | +0% e2e [+0%, +0%], +0.00 F1 |
| 4000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 4.5 s, 0.44, {'doc_text': 40, 'doc_kv': 34} | doc_text 4.5 s, 0.44 | -2% e2e [-3%, -0%], +0.00 F1 |
| 6000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 4.0 s, 0.44, {'doc_text': 15, 'doc_kv': 59} | doc_kv 4.0 s, 0.44 | +0% e2e [+0%, +0%], +0.00 F1 |

(Brackets: 95% interval over 2000 resamples of the held-out documents.)

Latency / F1 trade-off with 95% intervals (2000 resamples of the documents; paired = against doc_text on the same documents and resamples):

| link | documents | format | mean e2e | mean F1 | paired: F1 - doc_text | paired: e2e / doc_text |
|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 148 | notes | 7.09 s [6.39, 7.81] | 0.475 [0.424, 0.526] | +0.019 [-0.030, +0.069] | 1.57x [1.47, 1.69] |
| unshaped, RTT 2 ms | 148 | doc_text | 4.50 s [4.11, 4.90] | 0.456 [0.399, 0.510] | - | - |
| unshaped, RTT 2 ms | 148 | doc_kv | 3.53 s [3.23, 3.84] | 0.456 [0.399, 0.510] | +0.000 [+0.000, +0.000] | 0.79x [0.77, 0.80] |
| unshaped, RTT 2 ms | 148 | doc_kv_noinstr | 7.04 s [6.49, 7.61] | 0.447 [0.392, 0.497] | -0.008 [-0.033, +0.013] | 1.56x [1.54, 1.59] |
| 2000 Mbps, RTT 2 ms | 148 | doc_text | 4.50 s [4.11, 4.90] | 0.456 [0.399, 0.510] | - | - |
| 2000 Mbps, RTT 2 ms | 148 | doc_kv | 6.19 s [5.70, 6.67] | 0.456 [0.399, 0.510] | +0.000 [+0.000, +0.000] | 1.38x [1.36, 1.40] |
| 4000 Mbps, RTT 2 ms | 148 | doc_text | 4.51 s [4.11, 4.91] | 0.456 [0.399, 0.510] | - | - |
| 4000 Mbps, RTT 2 ms | 148 | doc_kv | 4.54 s [4.17, 4.91] | 0.456 [0.399, 0.510] | +0.000 [+0.000, +0.000] | 1.01x [1.00, 1.02] |
| 6000 Mbps, RTT 2 ms | 148 | doc_text | 4.51 s [4.11, 4.91] | 0.456 [0.399, 0.510] | - | - |
| 6000 Mbps, RTT 2 ms | 148 | doc_kv | 3.99 s [3.66, 4.33] | 0.456 [0.399, 0.510] | +0.000 [+0.000, +0.000] | 0.89x [0.88, 0.90] |

Per document length: KV time / doc_text time on the same documents (below 1: sending the cache wins), with 95% intervals:

| link | doc tokens | documents | doc_kv / doc_text | doc_kv_noinstr / doc_text |
|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 0.91x [0.85, 0.94] (n=8) | 1.46x [1.32, 1.74] (n=8) |
| unshaped, RTT 2 ms | 2-4k | 30 | 0.86x [0.83, 0.88] (n=30) | 1.70x [1.57, 1.83] (n=30) |
| unshaped, RTT 2 ms | 4-8k | 48 | 0.82x [0.81, 0.84] (n=48) | 1.64x [1.59, 1.70] (n=48) |
| unshaped, RTT 2 ms | 8-16k | 62 | 0.76x [0.74, 0.77] (n=62) | 1.52x [1.49, 1.55] (n=62) |
| 2000 Mbps, RTT 2 ms | 1-2k | 8 | 1.31x [1.20, 1.53] (n=8) | - |
| 2000 Mbps, RTT 2 ms | 2-4k | 30 | 1.51x [1.44, 1.59] (n=30) | - |
| 2000 Mbps, RTT 2 ms | 4-8k | 48 | 1.45x [1.42, 1.48] (n=48) | - |
| 2000 Mbps, RTT 2 ms | 8-16k | 62 | 1.33x [1.31, 1.35] (n=62) | - |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | 1.07x [1.05, 1.12] (n=8) | - |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | 1.10x [1.09, 1.13] (n=30) | - |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | 1.05x [1.04, 1.06] (n=48) | - |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | 0.97x [0.96, 0.99] (n=62) | - |
| 6000 Mbps, RTT 2 ms | 1-2k | 8 | 0.99x [0.98, 0.99] (n=8) | - |
| 6000 Mbps, RTT 2 ms | 2-4k | 30 | 0.97x [0.96, 0.99] (n=30) | - |
| 6000 Mbps, RTT 2 ms | 4-8k | 48 | 0.92x [0.91, 0.93] (n=48) | - |
| 6000 Mbps, RTT 2 ms | 8-16k | 62 | 0.86x [0.85, 0.87] (n=62) | - |

## Controller on long-document QA: recompute or send, per document (replay, 74 held-out documents)

Held out: 74 documents of 1301-14851 tokens; profiles fit on the other 74 (the other half of each length bucket). Choice: doc_text (the receiver re-prefills) or doc_kv (it loads the cache): the same state, so the same answers. Mean end-to-end time per document = measured compute + modeled link (2 ms + bytes / goodput) + receiver load (its re-prefill and answer, each x its slowdown: measured on this set's loaded passes (median loaded / unloaded, per part)). Length-blind = one mean compute time per format (the midterm's profile); by length = the by-length profile at load 1; + load = told the load; oracle = the faster per document, known afterwards. 'doc_kv wins at' = document lengths the by-length + load profile would send as KV.

| goodput | receiver load | always doc_text | always doc_kv | length-blind | by length | by length + load | oracle | doc_kv wins at | by length + load: picks | vs best fixed |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 Gbps | 1x | 4.53 s | 9.47 s | 4.57 s | 4.53 s | 4.53 s | 4.53 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 1 Gbps | re-prefill 1.84x, answer 2.03x | 7.18 s | 10.73 s | 7.22 s | 7.18 s | 7.18 s | 7.18 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | 1x | 4.53 s | 6.18 s | 4.67 s | 4.53 s | 4.53 s | 4.53 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | re-prefill 1.84x, answer 2.03x | 7.18 s | 7.44 s | 7.25 s | 7.18 s | 7.07 s | 7.07 s | 10.8k+ | {'doc_text': 63, 'doc_kv': 11} | -1.5% |
| 3 Gbps | 1x | 4.53 s | 5.09 s | 4.67 s | 4.53 s | 4.53 s | 4.53 s | 15.9k+ | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 3 Gbps | re-prefill 1.84x, answer 2.03x | 7.18 s | 6.34 s | 7.16 s | 7.18 s | 6.34 s | 6.34 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 5 Gbps | 1x | 4.53 s | 4.21 s | 4.46 s | 4.20 s | 4.20 s | 4.19 s | 4.8k+ | {'doc_text': 23, 'doc_kv': 51} | -0.2% |
| 5 Gbps | re-prefill 1.84x, answer 2.03x | 7.18 s | 5.46 s | 6.49 s | 5.60 s | 5.46 s | 5.46 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 10 Gbps | 1x | 4.53 s | 3.55 s | 3.55 s | 3.55 s | 3.55 s | 3.55 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 10 Gbps | re-prefill 1.84x, answer 2.03x | 7.18 s | 4.81 s | 4.81 s | 4.81 s | 4.81 s | 4.81 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | 1x | 4.53 s | 3.22 s | 3.22 s | 3.22 s | 3.22 s | 3.22 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | re-prefill 1.84x, answer 2.03x | 7.18 s | 4.48 s | 4.48 s | 4.48 s | 4.48 s | 4.48 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |

By length + load vs the better fixed format of each setting: more than 1% faster at 1 of 12 settings (2 Gbps at re-prefill 1.84x, answer 2.03x), more than 1% slower at 0, within 1% elsewhere. Each policy against the best fixed format of each setting (which fixed format that is changes), over all 12 settings:

| policy | worst | mean |
|---|---|---|
| always doc_text | +60.4% | +19.2% |
| always doc_kv | +109.3% | +17.6% |
| length-blind | +18.8% | +3.9% |
| by length | +13.3% | +1.3% |
| by length + load | +0.0% | -0.1% |
| oracle | +0.0% | -0.2% |

## Escalate on low receiver confidence: answer quality and latency on documents (held-out half)

Send the cache; when the receiver's confidence in its answer is below a threshold set on the fit half (escalate the q least confident there), the sender's notes follow and the receiver answers from them; an escalated document pays for both. Random = escalating as many held-out documents at random (2000 draws: mean F1, 5-95% range); P = share of random draws with at least the policy's F1.

| link | signal | q | escalated | mean F1 | mean e2e | random escalation: F1 | P |
|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 3.54 s | - | - |
| unshaped, RTT 2 ms | always notes | - | 100% | 0.453 | 10.80 s | - | - |
| unshaped, RTT 2 ms | oracle | - | 27% | 0.547 | 5.99 s | - | - |
| unshaped, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.437 | 4.49 s | 0.444 (0.426-0.466) | 0.715 |
| unshaped, RTT 2 ms | least likely answer token | 0.25 | 36% | 0.445 | 6.53 s | 0.446 (0.415-0.478) | 0.532 |
| unshaped, RTT 2 ms | least likely answer token | 0.5 | 55% | 0.436 | 8.36 s | 0.448 (0.417-0.481) | 0.728 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.1 | 20% | 0.446 | 5.04 s | 0.444 (0.419-0.470) | 0.432 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.25 | 30% | 0.455 | 5.81 s | 0.446 (0.418-0.474) | 0.295 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.440 | 7.91 s | 0.448 (0.416-0.480) | 0.658 |
| 2000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 6.21 s | - | - |
| 2000 Mbps, RTT 2 ms | always notes | - | 100% | 0.453 | 13.46 s | - | - |
| 2000 Mbps, RTT 2 ms | oracle | - | 27% | 0.547 | 8.65 s | - | - |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.437 | 7.15 s | 0.444 (0.425-0.465) | 0.702 |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 36% | 0.445 | 9.20 s | 0.447 (0.415-0.478) | 0.531 |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 55% | 0.436 | 11.03 s | 0.449 (0.417-0.481) | 0.743 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 20% | 0.446 | 7.70 s | 0.445 (0.419-0.472) | 0.459 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 30% | 0.455 | 8.48 s | 0.446 (0.418-0.474) | 0.294 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.440 | 10.58 s | 0.448 (0.415-0.480) | 0.655 |
| 4000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 4.55 s | - | - |
| 4000 Mbps, RTT 2 ms | always notes | - | 100% | 0.453 | 11.81 s | - | - |
| 4000 Mbps, RTT 2 ms | oracle | - | 27% | 0.547 | 7.00 s | - | - |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.437 | 5.50 s | 0.444 (0.425-0.465) | 0.712 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 36% | 0.445 | 7.54 s | 0.447 (0.417-0.478) | 0.548 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 55% | 0.436 | 9.37 s | 0.449 (0.417-0.481) | 0.737 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 20% | 0.446 | 6.05 s | 0.446 (0.421-0.472) | 0.478 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 30% | 0.455 | 6.82 s | 0.446 (0.417-0.474) | 0.301 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.440 | 8.92 s | 0.448 (0.418-0.479) | 0.661 |
| 6000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 4.00 s | - | - |
| 6000 Mbps, RTT 2 ms | always notes | - | 100% | 0.453 | 11.26 s | - | - |
| 6000 Mbps, RTT 2 ms | oracle | - | 27% | 0.547 | 6.45 s | - | - |
| 6000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.437 | 4.95 s | 0.444 (0.425-0.464) | 0.704 |
| 6000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 36% | 0.445 | 6.99 s | 0.446 (0.415-0.478) | 0.534 |
| 6000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 55% | 0.436 | 8.82 s | 0.448 (0.416-0.480) | 0.737 |
| 6000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 20% | 0.446 | 5.50 s | 0.445 (0.420-0.472) | 0.462 |
| 6000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 30% | 0.455 | 6.27 s | 0.446 (0.418-0.475) | 0.295 |
| 6000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.440 | 8.37 s | 0.448 (0.415-0.480) | 0.659 |

## Controller under changing link and load (simulated, 74 held-out documents)

kvnet.dynsim: the live controller code (OnlineLink, OnlineLoad, probes) through 150 messages on the held-out documents (1301-14851 tokens, a seeded shuffled cycle), the link and the receiver's load following the schedule below, changed between messages. Each message costs its document's measured parts, the receiver's x the load, plus 2 ms + bytes / goodput on the wire (x lognormal noise, sigma 0.1, the same draws for every policy). Profile: fit on the other half. Static = told the starting link and load, never updated; online = estimated from its own transfers and replies; + jump = restarts the link estimate after a 2x change; + reprobe = probes the link when nothing has measured it for 30 s; told = told the true link and load before each message. Answer tokens known. Mean end-to-end time per message, per segment:

| policy | 30 @ 10 Gbps, 1x | 30 @ 2 Gbps, 1x | 30 @ 3 Gbps, 1.9x | 30 @ 3 Gbps, 1x | 30 @ 10 Gbps, 1x | total | vs oracle | doc_kv picks | picks unlike told | re-probes |
|---|---|---|---|---|---|---|---|---|---|---|
| always doc_text | 4.81 s | 3.96 s | 6.92 s | 4.59 s | 4.76 s | 751 s | +14.1% | 0 | 90 (30, 0, 30, 0, 30) | - |
| always doc_kv | 3.73 s | 5.45 s | 5.96 s | 5.14 s | 3.73 s | 720 s | +9.3% | 150 | 60 (0, 30, 0, 30, 0) | - |
| static (starting conditions) | 3.73 s | 5.45 s | 5.96 s | 5.14 s | 3.73 s | 720 s | +9.3% | 150 | 60 (0, 30, 0, 30, 0) | - |
| online | 3.75 s | 4.42 s | 6.15 s | 4.60 s | 3.93 s | 685 s | +4.0% | 84 | 24 (1, 7, 9, 2, 5) | 0, 60 ms |
| online + jump | 3.75 s | 4.04 s | 6.28 s | 4.66 s | 3.93 s | 680 s | +3.2% | 78 | 22 (1, 1, 11, 4, 5) | 0, 60 ms |
| online + jump + reprobe | 3.75 s | 4.05 s | 6.15 s | 4.63 s | 3.74 s | 669 s | +1.6% | 85 | 17 (1, 1, 9, 5, 1) | 6, 743 ms |
| told | 3.73 s | 3.96 s | 5.96 s | 4.59 s | 3.73 s | 659 s | +0.1% | 90 | - | - |
| oracle | 3.73 s | 3.96 s | 5.96 s | 4.58 s | 3.73 s | 659 s | +0.0% | 89 | - | - |

Over 21 schedules (this one and 20 random: 5 segments of 15-40 messages, goodput 1-20 Gbps, load 1x or 1.9x), total time over the told policy's:

| policy | mean | worst |
|---|---|---|
| always doc_text | +20.1% | +40.3% |
| always doc_kv | +17.1% | +63.1% |
| static (starting conditions) | +14.4% | +63.1% |
| online | +4.2% | +20.5% |
| online + jump | +3.0% | +20.5% |
| online + jump + reprobe | +1.5% | +3.0% |
| oracle | -0.1% | +0.0% |

## Receiver load on long documents (measured)

Rows next to kvnet.gpu_load paired with unloaded rows of the same link, format and document; median loaded / unloaded ratio per part (answer: per answer token when the replies count them). The sender's read runs on the other host, so its ratio is a check (~1x).

| link | load | format | n | re-prefill | answer | decode | sender read (check) | e2e unloaded | e2e loaded |
|---|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | prefill-loop | doc_kv | 148 | - | 2.05x | 1.65x | 0.99x | 3.53 s | 7.39 s |
| unshaped, RTT 2 ms | prefill-loop | doc_text | 148 | 1.85x | 2.03x | - | 0.99x | 4.50 s | 7.06 s |
| 4000 Mbps, RTT 2 ms | prefill-loop | doc_kv | 148 | - | 2.03x | 1.63x | 1.00x | 4.54 s | 5.74 s |
| 4000 Mbps, RTT 2 ms | prefill-loop | doc_text | 148 | 1.83x | 2.02x | - | 1.00x | 4.51 s | 7.06 s |

## Long-document QA: which hand-off wins per document length (MultiFieldQA, single document, L4, 148 items, Qwen3-1.7B)

The sender reads a LongBench-E multifieldqa_en document plus the question; the receiver gets only the question and the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; doc_kv_noinstr = without the sender's instruction span. Mean per bucket, on the documents every format measured on that link finished (n); F1 / EM as LongBench scores them.

| link | doc tokens | n | notes: e2e, F1 | doc_text: e2e, F1 | doc_kv: e2e, F1 | doc_kv_noinstr: e2e, F1 | fastest | best F1 |
|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 3.0 s, 0.47 | 1.1 s, 0.41 | 1.1 s, 0.41 | 1.3 s, 0.37 | doc_text | notes |
| unshaped, RTT 2 ms | 2-4k | 30 | 2.7 s, 0.54 | 1.1 s, 0.53 | 1.1 s, 0.53 | 1.5 s, 0.53 | doc_text | notes |
| unshaped, RTT 2 ms | 4-8k | 48 | 4.3 s, 0.45 | 2.1 s, 0.49 | 2.2 s, 0.49 | 3.5 s, 0.44 | doc_text | doc_text |
| unshaped, RTT 2 ms | 8-16k | 62 | 6.8 s, 0.45 | 3.5 s, 0.40 | 3.6 s, 0.40 | 7.2 s, 0.42 | doc_text | notes |
| 2000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.1 s, 0.41 | 1.7 s, 0.41 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.1 s, 0.53 | 2.3 s, 0.53 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 4-8k | 48 | - | 2.1 s, 0.49 | 4.4 s, 0.49 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 8-16k | 62 | - | 3.5 s, 0.40 | 7.2 s, 0.40 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.1 s, 0.41 | 1.4 s, 0.41 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.1 s, 0.53 | 1.5 s, 0.53 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | - | 2.1 s, 0.49 | 3.0 s, 0.49 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | - | 3.5 s, 0.40 | 4.8 s, 0.40 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.1 s, 0.41 | 1.1 s, 0.41 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.1 s, 0.53 | 1.2 s, 0.53 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 4-8k | 48 | - | 2.1 s, 0.49 | 2.3 s, 0.49 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 8-16k | 62 | - | 3.5 s, 0.40 | 3.6 s, 0.40 | - | doc_text | doc_text |

The links as the cache transfers saw them (doc_kv: payload bytes x 8 / transfer time, median; a setting netem cannot hold delivers less than its label):

| link | transfers | goodput | of set |
|---|---|---|---|
| unshaped, RTT 2 ms | 148 | 8.60 Gbps | - |
| 2000 Mbps, RTT 2 ms | 148 | 1.98 Gbps | 99% |
| 4000 Mbps, RTT 2 ms | 148 | 3.96 Gbps | 99% |
| 8000 Mbps, RTT 2 ms | 148 | 7.65 Gbps | 96% |

Per-message choice (fit on half the items, scored on the other half, alternating within each length bucket; formats within 0.05 F1 of the best on the fitted half):

| link | held-out items | allowed | per-message: e2e, F1, picks | best fixed: e2e, F1 | per-message vs best fixed |
|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 74 | notes, doc_text, doc_kv, doc_kv_noinstr | 2.5 s, 0.44, {'doc_text': 65, 'doc_kv': 3, 'doc_kv_noinstr': 6} | doc_text 2.4 s, 0.44 | +1% e2e [+0%, +2%], -0.00 F1 |
| 2000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 2.4 s, 0.44, {'doc_text': 74} | doc_text 2.4 s, 0.44 | +0% e2e [+0%, +0%], +0.00 F1 |
| 4000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 2.5 s, 0.44, {'doc_text': 74} | doc_text 2.5 s, 0.44 | +0% e2e [+0%, +0%], +0.00 F1 |
| 8000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 2.4 s, 0.44, {'doc_text': 74} | doc_text 2.4 s, 0.44 | +0% e2e [+0%, +0%], +0.00 F1 |

(Brackets: 95% interval over 2000 resamples of the held-out documents.)

Latency / F1 trade-off with 95% intervals (2000 resamples of the documents; paired = against doc_text on the same documents and resamples):

| link | documents | format | mean e2e | mean F1 | paired: F1 - doc_text | paired: e2e / doc_text |
|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 148 | notes | 4.97 s [4.47, 5.47] | 0.469 [0.417, 0.521] | +0.011 [-0.035, +0.059] | 2.04x [1.90, 2.19] |
| unshaped, RTT 2 ms | 148 | doc_text | 2.44 s [2.24, 2.64] | 0.458 [0.401, 0.513] | - | - |
| unshaped, RTT 2 ms | 148 | doc_kv | 2.49 s [2.29, 2.71] | 0.458 [0.401, 0.513] | +0.000 [+0.000, +0.000] | 1.02x [1.01, 1.04] |
| unshaped, RTT 2 ms | 148 | doc_kv_noinstr | 4.54 s [4.12, 4.96] | 0.448 [0.392, 0.497] | -0.010 [-0.034, +0.011] | 1.86x [1.80, 1.92] |
| 2000 Mbps, RTT 2 ms | 148 | doc_text | 2.43 s [2.23, 2.64] | 0.458 [0.401, 0.513] | - | - |
| 2000 Mbps, RTT 2 ms | 148 | doc_kv | 4.99 s [4.62, 5.36] | 0.458 [0.401, 0.513] | +0.000 [+0.000, +0.000] | 2.05x [2.01, 2.10] |
| 4000 Mbps, RTT 2 ms | 148 | doc_text | 2.44 s [2.24, 2.65] | 0.458 [0.401, 0.513] | - | - |
| 4000 Mbps, RTT 2 ms | 148 | doc_kv | 3.34 s [3.09, 3.60] | 0.458 [0.401, 0.513] | +0.000 [+0.000, +0.000] | 1.37x [1.35, 1.39] |
| 8000 Mbps, RTT 2 ms | 148 | doc_text | 2.44 s [2.24, 2.65] | 0.458 [0.401, 0.513] | - | - |
| 8000 Mbps, RTT 2 ms | 148 | doc_kv | 2.56 s [2.36, 2.77] | 0.458 [0.401, 0.513] | +0.000 [+0.000, +0.000] | 1.05x [1.04, 1.06] |

Per document length: KV time / doc_text time on the same documents (below 1: sending the cache wins), with 95% intervals:

| link | doc tokens | documents | doc_kv / doc_text | doc_kv_noinstr / doc_text |
|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 1.04x [1.01, 1.09] (n=8) | 1.23x [1.14, 1.42] (n=8) |
| unshaped, RTT 2 ms | 2-4k | 30 | 1.07x [1.04, 1.12] (n=30) | 1.45x [1.34, 1.57] (n=30) |
| unshaped, RTT 2 ms | 4-8k | 48 | 1.02x [1.01, 1.04] (n=48) | 1.62x [1.55, 1.71] (n=48) |
| unshaped, RTT 2 ms | 8-16k | 62 | 1.02x [1.01, 1.04] (n=62) | 2.06x [2.00, 2.13] (n=62) |
| 2000 Mbps, RTT 2 ms | 1-2k | 8 | 1.61x [1.38, 2.18] (n=8) | - |
| 2000 Mbps, RTT 2 ms | 2-4k | 30 | 2.14x [1.95, 2.39] (n=30) | - |
| 2000 Mbps, RTT 2 ms | 4-8k | 48 | 2.06x [1.98, 2.16] (n=48) | - |
| 2000 Mbps, RTT 2 ms | 8-16k | 62 | 2.05x [2.00, 2.10] (n=62) | - |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | 1.26x [1.16, 1.48] (n=8) | - |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | 1.44x [1.36, 1.56] (n=30) | - |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | 1.38x [1.35, 1.42] (n=48) | - |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | 1.36x [1.34, 1.38] (n=62) | - |
| 8000 Mbps, RTT 2 ms | 1-2k | 8 | 1.06x [1.03, 1.13] (n=8) | - |
| 8000 Mbps, RTT 2 ms | 2-4k | 30 | 1.11x [1.09, 1.15] (n=30) | - |
| 8000 Mbps, RTT 2 ms | 4-8k | 48 | 1.06x [1.04, 1.07] (n=48) | - |
| 8000 Mbps, RTT 2 ms | 8-16k | 62 | 1.04x [1.03, 1.05] (n=62) | - |

## Controller on long-document QA: recompute or send, per document (replay, MultiFieldQA, single document, Qwen3-1.7B, L4; 74 held-out documents)

Held out: 74 documents of 1301-14851 tokens; profiles fit on the other 74 (the other half of each length bucket). Choice: doc_text (the receiver re-prefills) or doc_kv (it loads the cache): the same state, so the same answers. Mean end-to-end time per document = measured compute + modeled link (2 ms + bytes / goodput) + receiver load (its re-prefill and answer, each x its slowdown: measured on this set's loaded passes (median loaded / unloaded, per part)). Length-blind = one mean compute time per format (the midterm's profile); by length = the by-length profile at load 1; + load = told the load; oracle = the faster per document, known afterwards. 'doc_kv wins at' = document lengths the by-length + load profile would send as KV. profile from MultiFieldQA, single document, Qwen3-1.7B, T4 = by length + load with the profile fit on that set's fit half: does a profile carry over?

| goodput | receiver load | always doc_text | always doc_kv | length-blind | by length | by length + load | profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | oracle | doc_kv wins at | by length + load: picks | vs best fixed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Gbps | 1x | 2.45 s | 8.28 s | 2.45 s | 2.45 s | 2.45 s | 2.45 s | 2.45 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 1 Gbps | re-prefill 1.88x, answer 1.84x | 3.87 s | 9.02 s | 3.87 s | 3.87 s | 3.87 s | 3.87 s | 3.87 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | 1x | 2.45 s | 4.99 s | 2.46 s | 2.45 s | 2.45 s | 2.45 s | 2.45 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | re-prefill 1.88x, answer 1.84x | 3.87 s | 5.73 s | 3.88 s | 3.87 s | 3.87 s | 4.41 s | 3.87 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 3 Gbps | 1x | 2.45 s | 3.89 s | 2.48 s | 2.45 s | 2.45 s | 2.45 s | 2.45 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 3 Gbps | re-prefill 1.88x, answer 1.84x | 3.87 s | 4.64 s | 3.90 s | 3.87 s | 3.87 s | 4.64 s | 3.87 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 5 Gbps | 1x | 2.45 s | 3.01 s | 2.52 s | 2.45 s | 2.45 s | 2.92 s | 2.45 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 5 Gbps | re-prefill 1.88x, answer 1.84x | 3.87 s | 3.76 s | 3.89 s | 3.87 s | 3.74 s | 3.76 s | 3.72 s | 5.6k+ | {'doc_text': 27, 'doc_kv': 47} | -0.6% |
| 10 Gbps | 1x | 2.45 s | 2.36 s | 2.44 s | 2.35 s | 2.35 s | 2.36 s | 2.34 s | 4.3k+ | {'doc_text': 20, 'doc_kv': 54} | -0.3% |
| 10 Gbps | re-prefill 1.88x, answer 1.84x | 3.87 s | 3.10 s | 3.63 s | 3.15 s | 3.10 s | 3.10 s | 3.10 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | 1x | 2.45 s | 2.03 s | 2.03 s | 2.03 s | 2.03 s | 2.03 s | 2.02 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | re-prefill 1.88x, answer 1.84x | 3.87 s | 2.77 s | 2.77 s | 2.77 s | 2.77 s | 2.77 s | 2.77 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |

By length + load vs the better fixed format of each setting: more than 1% faster at 0 of 12 settings, more than 1% slower at 0, within 1% elsewhere. Each policy against the best fixed format of each setting (which fixed format that is changes), over all 12 settings:

| policy | worst | mean |
|---|---|---|
| always doc_text | +39.8% | +7.7% |
| always doc_kv | +238.3% | +52.1% |
| length-blind | +17.0% | +2.5% |
| by length | +3.1% | +0.4% |
| by length + load | +0.0% | -0.1% |
| profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | +19.7% | +4.4% |
| oracle | +0.0% | -0.2% |

## Escalate on low receiver confidence: answer quality and latency on documents (MultiFieldQA, single document, Qwen3-1.7B, L4; held-out half)

Send the cache; when the receiver's confidence in its answer is below a threshold set on the fit half (escalate the q least confident there), the sender's notes follow and the receiver answers from them; an escalated document pays for both. Random = escalating as many held-out documents at random (2000 draws: mean F1, 5-95% range); P = share of random draws with at least the policy's F1.

| link | signal | q | escalated | mean F1 | mean e2e | random escalation: F1 | P |
|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 2.52 s | - | - |
| unshaped, RTT 2 ms | always notes | - | 100% | 0.460 | 7.60 s | - | - |
| unshaped, RTT 2 ms | oracle | - | 27% | 0.547 | 4.22 s | - | - |
| unshaped, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.444 | 3.28 s | 0.446 (0.428-0.467) | 0.514 |
| unshaped, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.448 | 4.52 s | 0.448 (0.419-0.477) | 0.478 |
| unshaped, RTT 2 ms | least likely answer token | 0.5 | 58% | 0.451 | 6.15 s | 0.453 (0.422-0.484) | 0.552 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.1 | 15% | 0.452 | 3.39 s | 0.445 (0.425-0.467) | 0.288 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.25 | 32% | 0.464 | 4.33 s | 0.449 (0.421-0.477) | 0.176 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.446 | 5.64 s | 0.452 (0.422-0.483) | 0.616 |
| 2000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 5.01 s | - | - |
| 2000 Mbps, RTT 2 ms | always notes | - | 100% | 0.460 | 10.09 s | - | - |
| 2000 Mbps, RTT 2 ms | oracle | - | 27% | 0.547 | 6.71 s | - | - |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.444 | 5.77 s | 0.446 (0.428-0.466) | 0.506 |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.448 | 7.01 s | 0.449 (0.419-0.478) | 0.512 |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 58% | 0.451 | 8.65 s | 0.453 (0.422-0.482) | 0.543 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 15% | 0.452 | 5.88 s | 0.446 (0.426-0.469) | 0.300 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 32% | 0.464 | 6.82 s | 0.449 (0.420-0.477) | 0.195 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.446 | 8.13 s | 0.452 (0.420-0.483) | 0.609 |
| 4000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 3.36 s | - | - |
| 4000 Mbps, RTT 2 ms | always notes | - | 100% | 0.460 | 8.44 s | - | - |
| 4000 Mbps, RTT 2 ms | oracle | - | 27% | 0.547 | 5.06 s | - | - |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.444 | 4.12 s | 0.445 (0.427-0.465) | 0.495 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.448 | 5.36 s | 0.449 (0.421-0.480) | 0.510 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 58% | 0.451 | 6.99 s | 0.453 (0.422-0.483) | 0.549 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 15% | 0.452 | 4.22 s | 0.446 (0.426-0.470) | 0.316 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 32% | 0.464 | 5.17 s | 0.449 (0.422-0.478) | 0.186 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.446 | 6.48 s | 0.452 (0.423-0.482) | 0.616 |
| 8000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 2.57 s | - | - |
| 8000 Mbps, RTT 2 ms | always notes | - | 100% | 0.460 | 7.65 s | - | - |
| 8000 Mbps, RTT 2 ms | oracle | - | 27% | 0.547 | 4.27 s | - | - |
| 8000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.444 | 3.33 s | 0.445 (0.428-0.465) | 0.485 |
| 8000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.448 | 4.57 s | 0.449 (0.421-0.478) | 0.501 |
| 8000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 58% | 0.451 | 6.21 s | 0.453 (0.422-0.485) | 0.536 |
| 8000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 15% | 0.452 | 3.44 s | 0.446 (0.425-0.469) | 0.318 |
| 8000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 32% | 0.464 | 4.38 s | 0.449 (0.421-0.479) | 0.204 |
| 8000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.446 | 5.69 s | 0.452 (0.420-0.483) | 0.612 |

## Receiver load on long documents (measured, multifieldqa_1.7b_l4)

Rows next to kvnet.gpu_load paired with unloaded rows of the same link, format and document; median loaded / unloaded ratio per part (answer: per answer token when the replies count them). The sender's read runs on the other host, so its ratio is a check (~1x).

| link | load | format | n | re-prefill | answer | decode | sender read (check) | e2e unloaded | e2e loaded |
|---|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | prefill-loop | doc_kv | 148 | - | 1.84x | 1.73x | 0.99x | 2.49 s | 5.77 s |
| unshaped, RTT 2 ms | prefill-loop | doc_text | 148 | 1.90x | 1.85x | - | 0.99x | 2.44 s | 3.88 s |
| 4000 Mbps, RTT 2 ms | prefill-loop | doc_kv | 148 | - | 1.84x | 1.72x | 1.00x | 3.34 s | 4.11 s |
| 4000 Mbps, RTT 2 ms | prefill-loop | doc_text | 148 | 1.86x | 1.83x | - | 1.00x | 2.44 s | 3.87 s |

## Long-document QA: which hand-off wins per document length (MultiFieldQA, single document, L40S, 148 items, Qwen3-1.7B)

The sender reads a LongBench-E multifieldqa_en document plus the question; the receiver gets only the question and the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; doc_kv_noinstr = without the sender's instruction span. Mean per bucket, on the documents every format measured on that link finished (n); F1 / EM as LongBench scores them.

| link | doc tokens | n | notes: e2e, F1 | doc_text: e2e, F1 | doc_kv: e2e, F1 | doc_kv_noinstr: e2e, F1 | fastest | best F1 |
|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 2.9 s, 0.47 | 0.8 s, 0.41 | 1.0 s, 0.41 | 1.2 s, 0.37 | doc_text | notes |
| unshaped, RTT 2 ms | 2-4k | 30 | 2.5 s, 0.54 | 0.6 s, 0.53 | 0.9 s, 0.53 | 1.3 s, 0.53 | doc_text | notes |
| unshaped, RTT 2 ms | 4-8k | 48 | 3.8 s, 0.45 | 1.1 s, 0.49 | 1.6 s, 0.49 | 2.7 s, 0.44 | doc_text | doc_text |
| unshaped, RTT 2 ms | 8-16k | 62 | 5.3 s, 0.44 | 1.6 s, 0.40 | 2.4 s, 0.40 | 5.4 s, 0.42 | doc_text | notes |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | - | 0.8 s, 0.41 | 1.2 s, 0.41 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | - | 0.6 s, 0.53 | 1.3 s, 0.53 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | - | 1.1 s, 0.49 | 2.4 s, 0.49 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | - | 1.6 s, 0.40 | 3.8 s, 0.40 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 1-2k | 8 | - | 0.8 s, 0.41 | 1.0 s, 0.41 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 2-4k | 30 | - | 0.6 s, 0.53 | 1.0 s, 0.53 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 4-8k | 48 | - | 1.1 s, 0.49 | 1.8 s, 0.49 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 8-16k | 62 | - | 1.6 s, 0.40 | 2.6 s, 0.40 | - | doc_text | doc_text |
| 16000 Mbps, RTT 2 ms | 1-2k | 8 | - | 0.8 s, 0.41 | 0.9 s, 0.41 | - | doc_text | doc_text |
| 16000 Mbps, RTT 2 ms | 2-4k | 30 | - | 0.6 s, 0.53 | 0.8 s, 0.53 | - | doc_text | doc_text |
| 16000 Mbps, RTT 2 ms | 4-8k | 48 | - | 1.1 s, 0.49 | 1.5 s, 0.49 | - | doc_text | doc_text |
| 16000 Mbps, RTT 2 ms | 8-16k | 62 | - | 1.6 s, 0.40 | 2.2 s, 0.40 | - | doc_text | doc_text |

The links as the cache transfers saw them (doc_kv: payload bytes x 8 / transfer time, median; a setting netem cannot hold delivers less than its label):

| link | transfers | goodput | of set |
|---|---|---|---|
| unshaped, RTT 2 ms | 148 | 9.14 Gbps | - |
| 4000 Mbps, RTT 2 ms | 148 | 3.96 Gbps | 99% |
| 8000 Mbps, RTT 2 ms | 148 | 7.57 Gbps | 95% |
| 16000 Mbps, RTT 2 ms | 148 | 11.48 Gbps | 72% |

Per-message choice (fit on half the items, scored on the other half, alternating within each length bucket; formats within 0.05 F1 of the best on the fitted half):

| link | held-out items | allowed | per-message: e2e, F1, picks | best fixed: e2e, F1 | per-message vs best fixed |
|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 74 | notes, doc_text, doc_kv, doc_kv_noinstr | 1.2 s, 0.44, {'doc_text': 72, 'doc_kv_noinstr': 2} | doc_text 1.2 s, 0.44 | +1% e2e [+0%, +2%], -0.00 F1 |
| 4000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 1.2 s, 0.44, {'doc_text': 74} | doc_text 1.2 s, 0.44 | +0% e2e [+0%, +0%], +0.00 F1 |
| 8000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 1.2 s, 0.44, {'doc_text': 74} | doc_text 1.2 s, 0.44 | +0% e2e [+0%, +0%], +0.00 F1 |
| 16000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 1.2 s, 0.44, {'doc_text': 74} | doc_text 1.2 s, 0.44 | +0% e2e [+0%, +0%], +0.00 F1 |

(Brackets: 95% interval over 2000 resamples of the held-out documents.)

Latency / F1 trade-off with 95% intervals (2000 resamples of the documents; paired = against doc_text on the same documents and resamples):

| link | documents | format | mean e2e | mean F1 | paired: F1 - doc_text | paired: e2e / doc_text |
|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 148 | notes | 4.09 s [3.67, 4.50] | 0.466 [0.415, 0.519] | +0.009 [-0.037, +0.057] | 3.32x [3.05, 3.59] |
| unshaped, RTT 2 ms | 148 | doc_text | 1.23 s [1.12, 1.35] | 0.457 [0.401, 0.512] | - | - |
| unshaped, RTT 2 ms | 148 | doc_kv | 1.78 s [1.63, 1.93] | 0.457 [0.401, 0.512] | +0.000 [+0.000, +0.000] | 1.45x [1.41, 1.49] |
| unshaped, RTT 2 ms | 148 | doc_kv_noinstr | 3.43 s [3.12, 3.75] | 0.447 [0.392, 0.497] | -0.010 [-0.034, +0.011] | 2.79x [2.61, 2.98] |
| 4000 Mbps, RTT 2 ms | 148 | doc_text | 1.23 s [1.12, 1.35] | 0.457 [0.401, 0.512] | - | - |
| 4000 Mbps, RTT 2 ms | 148 | doc_kv | 2.70 s [2.50, 2.90] | 0.457 [0.401, 0.512] | +0.000 [+0.000, +0.000] | 2.19x [2.10, 2.29] |
| 8000 Mbps, RTT 2 ms | 148 | doc_text | 1.24 s [1.12, 1.36] | 0.457 [0.401, 0.512] | - | - |
| 8000 Mbps, RTT 2 ms | 148 | doc_kv | 1.92 s [1.77, 2.07] | 0.457 [0.401, 0.512] | +0.000 [+0.000, +0.000] | 1.55x [1.51, 1.60] |
| 16000 Mbps, RTT 2 ms | 148 | doc_text | 1.24 s [1.12, 1.35] | 0.457 [0.401, 0.512] | - | - |
| 16000 Mbps, RTT 2 ms | 148 | doc_kv | 1.65 s [1.51, 1.79] | 0.457 [0.401, 0.512] | +0.000 [+0.000, +0.000] | 1.33x [1.30, 1.37] |

Per document length: KV time / doc_text time on the same documents (below 1: sending the cache wins), with 95% intervals:

| link | doc tokens | documents | doc_kv / doc_text | doc_kv_noinstr / doc_text |
|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 1.14x [1.08, 1.33] (n=8) | 1.38x [1.24, 1.83] (n=8) |
| unshaped, RTT 2 ms | 2-4k | 30 | 1.37x [1.27, 1.54] (n=30) | 2.01x [1.70, 2.49] (n=30) |
| unshaped, RTT 2 ms | 4-8k | 48 | 1.44x [1.37, 1.53] (n=48) | 2.36x [2.17, 2.62] (n=48) |
| unshaped, RTT 2 ms | 8-16k | 62 | 1.48x [1.43, 1.55] (n=62) | 3.25x [3.02, 3.51] (n=62) |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | 1.43x [1.25, 2.01] (n=8) | - |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | 2.05x [1.80, 2.44] (n=30) | - |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | 2.15x [2.00, 2.35] (n=48) | - |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | 2.29x [2.17, 2.41] (n=62) | - |
| 8000 Mbps, RTT 2 ms | 1-2k | 8 | 1.20x [1.12, 1.48] (n=8) | - |
| 8000 Mbps, RTT 2 ms | 2-4k | 30 | 1.49x [1.37, 1.69] (n=30) | - |
| 8000 Mbps, RTT 2 ms | 4-8k | 48 | 1.54x [1.47, 1.64] (n=48) | - |
| 8000 Mbps, RTT 2 ms | 8-16k | 62 | 1.59x [1.54, 1.65] (n=62) | - |
| 16000 Mbps, RTT 2 ms | 1-2k | 8 | 1.12x [1.06, 1.28] (n=8) | - |
| 16000 Mbps, RTT 2 ms | 2-4k | 30 | 1.30x [1.23, 1.42] (n=30) | - |
| 16000 Mbps, RTT 2 ms | 4-8k | 48 | 1.33x [1.28, 1.39] (n=48) | - |
| 16000 Mbps, RTT 2 ms | 8-16k | 62 | 1.36x [1.31, 1.40] (n=62) | - |

## Controller on long-document QA: recompute or send, per document (replay, MultiFieldQA, single document, Qwen3-1.7B, L40S; 74 held-out documents)

Held out: 74 documents of 1301-14851 tokens; profiles fit on the other 74 (the other half of each length bucket). Choice: doc_text (the receiver re-prefills) or doc_kv (it loads the cache): the same state, so the same answers. Mean end-to-end time per document = measured compute + modeled link (2 ms + bytes / goodput) + receiver load (its re-prefill and answer, each x its slowdown: measured on this set's loaded passes (median loaded / unloaded, per part)). Length-blind = one mean compute time per format (the midterm's profile); by length = the by-length profile at load 1; + load = told the load; oracle = the faster per document, known afterwards. 'doc_kv wins at' = document lengths the by-length + load profile would send as KV. profile from MultiFieldQA, single document, Qwen3-1.7B, T4 = by length + load with the profile fit on that set's fit half: does a profile carry over?

| goodput | receiver load | always doc_text | always doc_kv | length-blind | by length | by length + load | profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | oracle | doc_kv wins at | by length + load: picks | vs best fixed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Gbps | 1x | 1.24 s | 7.63 s | 1.24 s | 1.24 s | 1.24 s | 1.24 s | 1.24 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 1 Gbps | re-prefill 1.59x, answer 1.06x | 1.41 s | 7.68 s | 1.41 s | 1.41 s | 1.41 s | 1.41 s | 1.41 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | 1x | 1.23 s | 4.34 s | 1.23 s | 1.23 s | 1.23 s | 1.23 s | 1.23 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | re-prefill 1.59x, answer 1.06x | 1.41 s | 4.39 s | 1.41 s | 1.41 s | 1.41 s | 1.65 s | 1.41 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 3 Gbps | 1x | 1.23 s | 3.24 s | 1.23 s | 1.23 s | 1.23 s | 1.23 s | 1.23 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 3 Gbps | re-prefill 1.59x, answer 1.06x | 1.41 s | 3.29 s | 1.41 s | 1.41 s | 1.41 s | 2.95 s | 1.41 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 5 Gbps | 1x | 1.23 s | 2.36 s | 1.23 s | 1.23 s | 1.23 s | 2.21 s | 1.23 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 5 Gbps | re-prefill 1.59x, answer 1.06x | 1.41 s | 2.41 s | 1.41 s | 1.41 s | 1.41 s | 2.41 s | 1.41 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 10 Gbps | 1x | 1.23 s | 1.71 s | 1.24 s | 1.23 s | 1.23 s | 1.71 s | 1.23 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 10 Gbps | re-prefill 1.59x, answer 1.06x | 1.41 s | 1.75 s | 1.41 s | 1.41 s | 1.41 s | 1.75 s | 1.41 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 20 Gbps | 1x | 1.23 s | 1.38 s | 1.25 s | 1.23 s | 1.23 s | 1.38 s | 1.23 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 20 Gbps | re-prefill 1.59x, answer 1.06x | 1.41 s | 1.43 s | 1.42 s | 1.41 s | 1.39 s | 1.43 s | 1.39 s | 9.6k+ | {'doc_text': 58, 'doc_kv': 16} | -1.4% |

By length + load vs the better fixed format of each setting: more than 1% faster at 1 of 12 settings (20 Gbps at re-prefill 1.59x, answer 1.06x), more than 1% slower at 0, within 1% elsewhere. Each policy against the best fixed format of each setting (which fixed format that is changes), over all 12 settings:

| policy | worst | mean |
|---|---|---|
| always doc_text | +0.0% | +0.0% |
| always doc_kv | +517.8% | +163.5% |
| length-blind | +1.5% | +0.2% |
| by length | +0.0% | +0.0% |
| by length + load | +0.0% | -0.1% |
| profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | +110.1% | +29.5% |
| oracle | +0.0% | -0.1% |

## Escalate on low receiver confidence: answer quality and latency on documents (MultiFieldQA, single document, Qwen3-1.7B, L40S; held-out half)

Send the cache; when the receiver's confidence in its answer is below a threshold set on the fit half (escalate the q least confident there), the sender's notes follow and the receiver answers from them; an escalated document pays for both. Random = escalating as many held-out documents at random (2000 draws: mean F1, 5-95% range); P = share of random draws with at least the policy's F1.

| link | signal | q | escalated | mean F1 | mean e2e | random escalation: F1 | P |
|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 1.78 s | - | - |
| unshaped, RTT 2 ms | always notes | - | 100% | 0.459 | 5.96 s | - | - |
| unshaped, RTT 2 ms | oracle | - | 27% | 0.547 | 3.22 s | - | - |
| unshaped, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.443 | 2.44 s | 0.445 (0.427-0.466) | 0.548 |
| unshaped, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.452 | 3.50 s | 0.447 (0.418-0.476) | 0.383 |
| unshaped, RTT 2 ms | least likely answer token | 0.5 | 57% | 0.455 | 4.83 s | 0.452 (0.422-0.482) | 0.439 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.1 | 15% | 0.451 | 2.51 s | 0.445 (0.424-0.466) | 0.291 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.25 | 30% | 0.460 | 3.17 s | 0.447 (0.420-0.474) | 0.210 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.446 | 4.37 s | 0.451 (0.420-0.481) | 0.618 |
| 4000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 2.71 s | - | - |
| 4000 Mbps, RTT 2 ms | always notes | - | 100% | 0.459 | 6.88 s | - | - |
| 4000 Mbps, RTT 2 ms | oracle | - | 27% | 0.547 | 4.14 s | - | - |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.443 | 3.37 s | 0.445 (0.426-0.466) | 0.524 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.452 | 4.43 s | 0.448 (0.419-0.477) | 0.423 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 57% | 0.455 | 5.75 s | 0.451 (0.421-0.483) | 0.436 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 15% | 0.451 | 3.44 s | 0.445 (0.425-0.469) | 0.316 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 30% | 0.460 | 4.09 s | 0.447 (0.421-0.475) | 0.221 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.446 | 5.30 s | 0.451 (0.419-0.482) | 0.613 |
| 8000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 1.92 s | - | - |
| 8000 Mbps, RTT 2 ms | always notes | - | 100% | 0.459 | 6.09 s | - | - |
| 8000 Mbps, RTT 2 ms | oracle | - | 27% | 0.547 | 3.35 s | - | - |
| 8000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.443 | 2.58 s | 0.444 (0.427-0.465) | 0.526 |
| 8000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.452 | 3.64 s | 0.448 (0.420-0.480) | 0.405 |
| 8000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 57% | 0.455 | 4.97 s | 0.452 (0.422-0.482) | 0.451 |
| 8000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 15% | 0.451 | 2.65 s | 0.445 (0.425-0.469) | 0.313 |
| 8000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 30% | 0.460 | 3.30 s | 0.447 (0.420-0.476) | 0.219 |
| 8000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.446 | 4.51 s | 0.451 (0.421-0.482) | 0.608 |
| 16000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.443 | 1.65 s | - | - |
| 16000 Mbps, RTT 2 ms | always notes | - | 100% | 0.459 | 5.82 s | - | - |
| 16000 Mbps, RTT 2 ms | oracle | - | 27% | 0.547 | 3.08 s | - | - |
| 16000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 11% | 0.443 | 2.31 s | 0.444 (0.427-0.465) | 0.513 |
| 16000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.452 | 3.37 s | 0.448 (0.421-0.477) | 0.393 |
| 16000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 57% | 0.455 | 4.70 s | 0.452 (0.422-0.482) | 0.456 |
| 16000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 15% | 0.451 | 2.38 s | 0.445 (0.424-0.468) | 0.313 |
| 16000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 30% | 0.460 | 3.04 s | 0.448 (0.421-0.476) | 0.225 |
| 16000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 51% | 0.446 | 4.24 s | 0.452 (0.420-0.483) | 0.623 |

## Receiver load on long documents (measured, multifieldqa_1.7b_l40s)

Rows next to kvnet.gpu_load paired with unloaded rows of the same link, format and document; median loaded / unloaded ratio per part (answer: per answer token when the replies count them). The sender's read runs on the other host, so its ratio is a check (~1x).

| link | load | format | n | re-prefill | answer | decode | sender read (check) | e2e unloaded | e2e loaded |
|---|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | prefill-loop | doc_kv | 148 | - | 1.07x | 1.24x | 1.00x | 1.78 s | 2.75 s |
| unshaped, RTT 2 ms | prefill-loop | doc_text | 148 | 1.59x | 1.06x | - | 1.00x | 1.23 s | 1.41 s |
| 8000 Mbps, RTT 2 ms | prefill-loop | doc_kv | 148 | - | 1.06x | 1.24x | 1.00x | 1.92 s | 1.95 s |
| 8000 Mbps, RTT 2 ms | prefill-loop | doc_text | 148 | 1.59x | 1.06x | - | 1.00x | 1.24 s | 1.41 s |

## Long-document QA: which hand-off wins per document length (MultiFieldQA, single document, L40S, 148 items, Qwen3-8B)

The sender reads a LongBench-E multifieldqa_en document plus the question; the receiver gets only the question and the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; doc_kv_noinstr = without the sender's instruction span. Mean per bucket, on the documents every format measured on that link finished (n); F1 / EM as LongBench scores them.

| link | doc tokens | n | notes: e2e, F1 | doc_text: e2e, F1 | doc_kv: e2e, F1 | doc_kv_noinstr: e2e, F1 | fastest | best F1 |
|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 5.1 s, 0.57 | 1.3 s, 0.51 | 1.3 s, 0.51 | 1.5 s, 0.51 | doc_text | notes |
| unshaped, RTT 2 ms | 2-4k | 30 | 3.4 s, 0.61 | 1.2 s, 0.61 | 1.2 s, 0.61 | 1.7 s, 0.61 | doc_text | notes |
| unshaped, RTT 2 ms | 4-8k | 48 | 5.3 s, 0.49 | 2.2 s, 0.52 | 2.4 s, 0.52 | 4.0 s, 0.54 | doc_text | doc_kv_noinstr |
| unshaped, RTT 2 ms | 8-16k | 62 | 6.7 s, 0.50 | 3.5 s, 0.49 | 4.0 s, 0.49 | 7.7 s, 0.50 | doc_text | doc_kv_noinstr |
| 2000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.3 s, 0.51 | 2.2 s, 0.51 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.2 s, 0.61 | 2.8 s, 0.61 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 4-8k | 48 | - | 2.2 s, 0.52 | 5.3 s, 0.52 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 8-16k | 62 | - | 3.5 s, 0.49 | 8.6 s, 0.49 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.3 s, 0.51 | 1.6 s, 0.51 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.2 s, 0.61 | 1.8 s, 0.61 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | - | 2.2 s, 0.52 | 3.5 s, 0.52 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | - | 3.5 s, 0.49 | 5.5 s, 0.49 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.3 s, 0.51 | 1.4 s, 0.51 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.2 s, 0.61 | 1.4 s, 0.61 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 4-8k | 48 | - | 2.2 s, 0.52 | 2.6 s, 0.52 | - | doc_text | doc_text |
| 8000 Mbps, RTT 2 ms | 8-16k | 62 | - | 3.5 s, 0.49 | 4.0 s, 0.49 | - | doc_text | doc_text |

The links as the cache transfers saw them (doc_kv: payload bytes x 8 / transfer time, median; a setting netem cannot hold delivers less than its label):

| link | transfers | goodput | of set |
|---|---|---|---|
| unshaped, RTT 2 ms | 148 | 8.96 Gbps | - |
| 2000 Mbps, RTT 2 ms | 148 | 1.98 Gbps | 99% |
| 4000 Mbps, RTT 2 ms | 148 | 3.96 Gbps | 99% |
| 8000 Mbps, RTT 2 ms | 148 | 7.80 Gbps | 98% |

Per-message choice (fit on half the items, scored on the other half, alternating within each length bucket; formats within 0.05 F1 of the best on the fitted half):

| link | held-out items | allowed | per-message: e2e, F1, picks | best fixed: e2e, F1 | per-message vs best fixed |
|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 74 | doc_text, doc_kv, doc_kv_noinstr | 2.6 s, 0.48, {'doc_text': 71, 'doc_kv_noinstr': 3} | doc_text 2.6 s, 0.48 | +0% e2e [+0%, +1%], +0.00 F1 |
| 2000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 2.6 s, 0.48, {'doc_text': 74} | doc_text 2.6 s, 0.48 | +0% e2e [+0%, +0%], +0.00 F1 |
| 4000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 2.6 s, 0.48, {'doc_text': 74} | doc_text 2.6 s, 0.48 | +0% e2e [+0%, +0%], +0.00 F1 |
| 8000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 2.6 s, 0.48, {'doc_text': 74} | doc_text 2.6 s, 0.48 | +0% e2e [+0%, +0%], +0.00 F1 |

(Brackets: 95% interval over 2000 resamples of the held-out documents.)

Latency / F1 trade-off with 95% intervals (2000 resamples of the documents; paired = against doc_text on the same documents and resamples):

| link | documents | format | mean e2e | mean F1 | paired: F1 - doc_text | paired: e2e / doc_text |
|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 148 | notes | 5.49 s [4.96, 6.04] | 0.522 [0.472, 0.572] | -0.005 [-0.047, +0.035] | 2.20x [2.03, 2.38] |
| unshaped, RTT 2 ms | 148 | doc_text | 2.49 s [2.29, 2.70] | 0.526 [0.473, 0.575] | - | - |
| unshaped, RTT 2 ms | 148 | doc_kv | 2.79 s [2.55, 3.04] | 0.526 [0.473, 0.575] | +0.000 [+0.000, +0.000] | 1.12x [1.10, 1.15] |
| unshaped, RTT 2 ms | 148 | doc_kv_noinstr | 4.97 s [4.54, 5.42] | 0.537 [0.486, 0.587] | +0.011 [-0.004, +0.028] | 1.99x [1.92, 2.07] |
| 2000 Mbps, RTT 2 ms | 148 | doc_text | 2.50 s [2.30, 2.71] | 0.526 [0.473, 0.575] | - | - |
| 2000 Mbps, RTT 2 ms | 148 | doc_kv | 6.03 s [5.59, 6.47] | 0.526 [0.473, 0.575] | +0.000 [+0.000, +0.000] | 2.41x [2.34, 2.48] |
| 4000 Mbps, RTT 2 ms | 148 | doc_text | 2.50 s [2.29, 2.70] | 0.526 [0.473, 0.575] | - | - |
| 4000 Mbps, RTT 2 ms | 148 | doc_kv | 3.90 s [3.61, 4.20] | 0.526 [0.473, 0.575] | +0.000 [+0.000, +0.000] | 1.56x [1.53, 1.60] |
| 8000 Mbps, RTT 2 ms | 148 | doc_text | 2.50 s [2.30, 2.71] | 0.526 [0.473, 0.575] | - | - |
| 8000 Mbps, RTT 2 ms | 148 | doc_kv | 2.86 s [2.64, 3.10] | 0.526 [0.473, 0.575] | +0.000 [+0.000, +0.000] | 1.14x [1.13, 1.16] |

Per document length: KV time / doc_text time on the same documents (below 1: sending the cache wins), with 95% intervals:

| link | doc tokens | documents | doc_kv / doc_text | doc_kv_noinstr / doc_text |
|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 1.03x [1.01, 1.07] (n=8) | 1.21x [1.12, 1.45] (n=8) |
| unshaped, RTT 2 ms | 2-4k | 30 | 1.08x [1.06, 1.12] (n=30) | 1.52x [1.35, 1.71] (n=30) |
| unshaped, RTT 2 ms | 4-8k | 48 | 1.09x [1.07, 1.12] (n=48) | 1.80x [1.70, 1.91] (n=48) |
| unshaped, RTT 2 ms | 8-16k | 62 | 1.14x [1.11, 1.19] (n=62) | 2.20x [2.12, 2.29] (n=62) |
| 2000 Mbps, RTT 2 ms | 1-2k | 8 | 1.69x [1.42, 2.38] (n=8) | - |
| 2000 Mbps, RTT 2 ms | 2-4k | 30 | 2.39x [2.17, 2.69] (n=30) | - |
| 2000 Mbps, RTT 2 ms | 4-8k | 48 | 2.38x [2.27, 2.51] (n=48) | - |
| 2000 Mbps, RTT 2 ms | 8-16k | 62 | 2.46x [2.37, 2.56] (n=62) | - |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | 1.29x [1.17, 1.57] (n=8) | - |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | 1.59x [1.49, 1.71] (n=30) | - |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | 1.56x [1.51, 1.61] (n=48) | - |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | 1.58x [1.54, 1.62] (n=62) | - |
| 8000 Mbps, RTT 2 ms | 1-2k | 8 | 1.10x [1.06, 1.19] (n=8) | - |
| 8000 Mbps, RTT 2 ms | 2-4k | 30 | 1.18x [1.15, 1.23] (n=30) | - |
| 8000 Mbps, RTT 2 ms | 4-8k | 48 | 1.15x [1.13, 1.17] (n=48) | - |
| 8000 Mbps, RTT 2 ms | 8-16k | 62 | 1.14x [1.12, 1.17] (n=62) | - |

## Controller on long-document QA: recompute or send, per document (replay, MultiFieldQA, single document, Qwen3-8B, L40S; 74 held-out documents)

Held out: 74 documents of 1301-14851 tokens; profiles fit on the other 74 (the other half of each length bucket). Choice: doc_text (the receiver re-prefills) or doc_kv (it loads the cache): the same state, so the same answers. Mean end-to-end time per document = measured compute + modeled link (2 ms + bytes / goodput) + receiver load (its re-prefill and answer, each x its slowdown: the primary set's, measured on its loaded passes (this set has none)). Length-blind = one mean compute time per format (the midterm's profile); by length = the by-length profile at load 1; + load = told the load; oracle = the faster per document, known afterwards. 'doc_kv wins at' = document lengths the by-length + load profile would send as KV. profile from MultiFieldQA, single document, Qwen3-1.7B, T4 = by length + load with the profile fit on that set's fit half: does a profile carry over?

| goodput | receiver load | always doc_text | always doc_kv | length-blind | by length | by length + load | profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | oracle | doc_kv wins at | by length + load: picks | vs best fixed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Gbps | 1x | 2.59 s | 10.33 s | 2.59 s | 2.59 s | 2.59 s | 2.59 s | 2.59 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 1 Gbps | re-prefill 1.84x, answer 2.03x | 4.32 s | 11.42 s | 4.32 s | 4.32 s | 4.32 s | 4.32 s | 4.32 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | 1x | 2.59 s | 6.10 s | 2.59 s | 2.59 s | 2.59 s | 2.59 s | 2.59 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | re-prefill 1.84x, answer 2.03x | 4.32 s | 7.19 s | 4.32 s | 4.32 s | 4.32 s | 5.10 s | 4.32 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 3 Gbps | 1x | 2.59 s | 4.69 s | 2.61 s | 2.59 s | 2.59 s | 2.59 s | 2.59 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 3 Gbps | re-prefill 1.84x, answer 2.03x | 4.32 s | 5.78 s | 4.34 s | 4.32 s | 4.32 s | 5.78 s | 4.32 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 5 Gbps | 1x | 2.59 s | 3.56 s | 2.64 s | 2.59 s | 2.59 s | 3.42 s | 2.59 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 5 Gbps | re-prefill 1.84x, answer 2.03x | 4.32 s | 4.65 s | 4.35 s | 4.32 s | 4.32 s | 4.65 s | 4.32 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 10 Gbps | 1x | 2.59 s | 2.71 s | 2.63 s | 2.59 s | 2.59 s | 2.71 s | 2.59 s | 15.2k+ | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 10 Gbps | re-prefill 1.84x, answer 2.03x | 4.32 s | 3.80 s | 4.24 s | 4.32 s | 3.80 s | 3.80 s | 3.79 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | 1x | 2.59 s | 2.29 s | 2.34 s | 2.29 s | 2.29 s | 2.29 s | 2.27 s | 1.1k+ | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | re-prefill 1.84x, answer 2.03x | 4.32 s | 3.38 s | 3.57 s | 3.38 s | 3.38 s | 3.38 s | 3.38 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |

By length + load vs the better fixed format of each setting: more than 1% faster at 0 of 12 settings, more than 1% slower at 0, within 1% elsewhere. Each policy against the best fixed format of each setting (which fixed format that is changes), over all 12 settings:

| policy | worst | mean |
|---|---|---|
| always doc_text | +27.9% | +4.6% |
| always doc_kv | +298.9% | +69.1% |
| length-blind | +11.6% | +2.1% |
| by length | +13.7% | +1.1% |
| by length + load | +0.0% | +0.0% |
| profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | +33.6% | +8.0% |
| oracle | +0.0% | -0.1% |

## Escalate on low receiver confidence: answer quality and latency on documents (MultiFieldQA, single document, Qwen3-8B, L40S; held-out half)

Send the cache; when the receiver's confidence in its answer is below a threshold set on the fit half (escalate the q least confident there), the sender's notes follow and the receiver answers from them; an escalated document pays for both. Random = escalating as many held-out documents at random (2000 draws: mean F1, 5-95% range); P = share of random draws with at least the policy's F1.

| link | signal | q | escalated | mean F1 | mean e2e | random escalation: F1 | P |
|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | always doc_kv | - | 0% | 0.484 | 2.90 s | - | - |
| unshaped, RTT 2 ms | always notes | - | 100% | 0.521 | 8.51 s | - | - |
| unshaped, RTT 2 ms | oracle | - | 42% | 0.571 | 5.61 s | - | - |
| unshaped, RTT 2 ms | least likely answer token | 0.1 | 3% | 0.490 | 3.13 s | 0.485 (0.479-0.493) | 0.117 |
| unshaped, RTT 2 ms | least likely answer token | 0.25 | 24% | 0.492 | 4.63 s | 0.493 (0.474-0.513) | 0.550 |
| unshaped, RTT 2 ms | least likely answer token | 0.5 | 45% | 0.507 | 5.78 s | 0.500 (0.477-0.523) | 0.302 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.1 | 3% | 0.483 | 3.05 s | 0.485 (0.479-0.492) | 0.766 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.25 | 16% | 0.490 | 3.84 s | 0.490 (0.474-0.507) | 0.484 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.5 | 38% | 0.495 | 5.14 s | 0.498 (0.477-0.520) | 0.586 |
| 2000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.484 | 6.13 s | - | - |
| 2000 Mbps, RTT 2 ms | always notes | - | 100% | 0.521 | 11.74 s | - | - |
| 2000 Mbps, RTT 2 ms | oracle | - | 42% | 0.571 | 8.84 s | - | - |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 3% | 0.490 | 6.35 s | 0.485 (0.479-0.492) | 0.098 |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 24% | 0.492 | 7.85 s | 0.492 (0.474-0.512) | 0.517 |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 45% | 0.507 | 9.01 s | 0.501 (0.478-0.524) | 0.320 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 3% | 0.483 | 6.27 s | 0.485 (0.479-0.493) | 0.782 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 16% | 0.490 | 7.06 s | 0.490 (0.474-0.507) | 0.475 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 38% | 0.495 | 8.36 s | 0.498 (0.477-0.519) | 0.594 |
| 4000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.484 | 4.00 s | - | - |
| 4000 Mbps, RTT 2 ms | always notes | - | 100% | 0.521 | 9.61 s | - | - |
| 4000 Mbps, RTT 2 ms | oracle | - | 42% | 0.571 | 6.71 s | - | - |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 3% | 0.490 | 4.22 s | 0.485 (0.479-0.492) | 0.095 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 24% | 0.492 | 5.72 s | 0.493 (0.474-0.513) | 0.546 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 45% | 0.507 | 6.88 s | 0.501 (0.479-0.523) | 0.309 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 3% | 0.483 | 4.14 s | 0.485 (0.479-0.493) | 0.761 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 16% | 0.490 | 4.93 s | 0.490 (0.475-0.507) | 0.462 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 38% | 0.495 | 6.23 s | 0.498 (0.477-0.521) | 0.592 |
| 8000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.484 | 2.96 s | - | - |
| 8000 Mbps, RTT 2 ms | always notes | - | 100% | 0.521 | 8.57 s | - | - |
| 8000 Mbps, RTT 2 ms | oracle | - | 42% | 0.571 | 5.66 s | - | - |
| 8000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 3% | 0.490 | 3.18 s | 0.485 (0.478-0.493) | 0.098 |
| 8000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 24% | 0.492 | 4.68 s | 0.493 (0.474-0.513) | 0.554 |
| 8000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 45% | 0.507 | 5.84 s | 0.501 (0.478-0.523) | 0.310 |
| 8000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 3% | 0.483 | 3.10 s | 0.485 (0.478-0.492) | 0.763 |
| 8000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 16% | 0.490 | 3.89 s | 0.490 (0.475-0.507) | 0.485 |
| 8000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 38% | 0.495 | 5.19 s | 0.499 (0.476-0.520) | 0.617 |

## Long-document QA: which hand-off wins per document length (MultiFieldQA, single document, T4, 148 items, Qwen3-0.6B)

The sender reads a LongBench-E multifieldqa_en document plus the question; the receiver gets only the question and the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; doc_kv_noinstr = without the sender's instruction span. Mean per bucket, on the documents every format measured on that link finished (n); F1 / EM as LongBench scores them.

| link | doc tokens | n | notes: e2e, F1 | doc_text: e2e, F1 | doc_kv: e2e, F1 | doc_kv_noinstr: e2e, F1 | fastest | best F1 |
|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 4.3 s, 0.39 | 1.3 s, 0.45 | 1.3 s, 0.45 | 1.5 s, 0.39 | doc_kv | doc_text |
| unshaped, RTT 2 ms | 2-4k | 30 | 1.9 s, 0.47 | 1.2 s, 0.47 | 1.1 s, 0.47 | 1.8 s, 0.49 | doc_kv | doc_kv_noinstr |
| unshaped, RTT 2 ms | 4-8k | 48 | 3.5 s, 0.37 | 2.5 s, 0.31 | 2.1 s, 0.31 | 4.2 s, 0.34 | doc_kv | notes |
| unshaped, RTT 2 ms | 8-16k | 62 | 5.0 s, 0.35 | 4.5 s, 0.37 | 3.4 s, 0.37 | 8.3 s, 0.36 | doc_kv | doc_text |
| 6000 Mbps, RTT 2 ms | 1-2k | 8 | - | 1.3 s, 0.45 | 1.5 s, 0.45 | - | doc_text | doc_text |
| 6000 Mbps, RTT 2 ms | 2-4k | 30 | - | 1.2 s, 0.47 | 1.4 s, 0.47 | - | doc_text | doc_text |
| 6000 Mbps, RTT 2 ms | 4-8k | 48 | - | 2.5 s, 0.31 | 2.7 s, 0.31 | - | doc_text | doc_text |
| 6000 Mbps, RTT 2 ms | 8-16k | 62 | - | 4.5 s, 0.37 | 4.5 s, 0.37 | - | doc_kv | doc_text |

The links as the cache transfers saw them (doc_kv: payload bytes x 8 / transfer time, median; a setting netem cannot hold delivers less than its label):

| link | transfers | goodput | of set |
|---|---|---|---|
| unshaped, RTT 2 ms | 148 | 17.08 Gbps | - |
| 6000 Mbps, RTT 2 ms | 148 | 5.91 Gbps | 98% |

Per-message choice (fit on half the items, scored on the other half, alternating within each length bucket; formats within 0.05 F1 of the best on the fitted half):

| link | held-out items | allowed | per-message: e2e, F1, picks | best fixed: e2e, F1 | per-message vs best fixed |
|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 74 | notes, doc_text, doc_kv, doc_kv_noinstr | 2.4 s, 0.34, {'doc_text': 9, 'doc_kv': 63, 'doc_kv_noinstr': 2} | doc_kv 2.5 s, 0.35 | -0% e2e [-2%, +1%], -0.01 F1 |
| 6000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 3.0 s, 0.35, {'doc_text': 60, 'doc_kv': 14} | doc_text 3.1 s, 0.35 | -2% e2e [-3%, -1%], +0.00 F1 |

(Brackets: 95% interval over 2000 resamples of the held-out documents.)

Latency / F1 trade-off with 95% intervals (2000 resamples of the documents; paired = against doc_text on the same documents and resamples):

| link | documents | format | mean e2e | mean F1 | paired: F1 - doc_text | paired: e2e / doc_text |
|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 148 | notes | 3.85 s [3.46, 4.26] | 0.381 [0.333, 0.432] | +0.002 [-0.040, +0.045] | 1.28x [1.18, 1.39] |
| unshaped, RTT 2 ms | 148 | doc_text | 3.01 s [2.73, 3.28] | 0.379 [0.331, 0.429] | - | - |
| unshaped, RTT 2 ms | 148 | doc_kv | 2.41 s [2.21, 2.61] | 0.379 [0.331, 0.429] | +0.000 [+0.000, +0.000] | 0.80x [0.79, 0.82] |
| unshaped, RTT 2 ms | 148 | doc_kv_noinstr | 5.30 s [4.82, 5.79] | 0.378 [0.329, 0.428] | -0.001 [-0.015, +0.012] | 1.76x [1.72, 1.80] |
| 6000 Mbps, RTT 2 ms | 148 | doc_text | 3.02 s [2.74, 3.29] | 0.379 [0.331, 0.429] | - | - |
| 6000 Mbps, RTT 2 ms | 148 | doc_kv | 3.13 s [2.88, 3.38] | 0.379 [0.331, 0.429] | +0.000 [+0.000, +0.000] | 1.04x [1.02, 1.05] |

Per document length: KV time / doc_text time on the same documents (below 1: sending the cache wins), with 95% intervals:

| link | doc tokens | documents | doc_kv / doc_text | doc_kv_noinstr / doc_text |
|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 0.96x [0.93, 0.97] (n=8) | 1.08x [0.79, 1.42] (n=8) |
| unshaped, RTT 2 ms | 2-4k | 30 | 0.91x [0.88, 0.94] (n=30) | 1.53x [1.45, 1.62] (n=30) |
| unshaped, RTT 2 ms | 4-8k | 48 | 0.85x [0.83, 0.87] (n=48) | 1.68x [1.61, 1.76] (n=48) |
| unshaped, RTT 2 ms | 8-16k | 62 | 0.76x [0.75, 0.78] (n=62) | 1.85x [1.81, 1.89] (n=62) |
| 6000 Mbps, RTT 2 ms | 1-2k | 8 | 1.09x [1.06, 1.16] (n=8) | - |
| 6000 Mbps, RTT 2 ms | 2-4k | 30 | 1.17x [1.14, 1.21] (n=30) | - |
| 6000 Mbps, RTT 2 ms | 4-8k | 48 | 1.09x [1.08, 1.11] (n=48) | - |
| 6000 Mbps, RTT 2 ms | 8-16k | 62 | 0.99x [0.98, 1.01] (n=62) | - |

## Controller on long-document QA: recompute or send, per document (replay, MultiFieldQA, single document, Qwen3-0.6B, T4; 74 held-out documents)

Held out: 74 documents of 1301-14851 tokens; profiles fit on the other 74 (the other half of each length bucket). Choice: doc_text (the receiver re-prefills) or doc_kv (it loads the cache): the same state, so the same answers. Mean end-to-end time per document = measured compute + modeled link (2 ms + bytes / goodput) + receiver load (its re-prefill and answer, each x its slowdown: the primary set's, measured on its loaded passes (this set has none)). Length-blind = one mean compute time per format (the midterm's profile); by length = the by-length profile at load 1; + load = told the load; oracle = the faster per document, known afterwards. 'doc_kv wins at' = document lengths the by-length + load profile would send as KV. profile from MultiFieldQA, single document, Qwen3-1.7B, T4 = by length + load with the profile fit on that set's fit half: does a profile carry over?

| goodput | receiver load | always doc_text | always doc_kv | length-blind | by length | by length + load | profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | oracle | doc_kv wins at | by length + load: picks | vs best fixed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Gbps | 1x | 3.06 s | 8.64 s | 3.06 s | 3.06 s | 3.06 s | 3.06 s | 3.06 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 1 Gbps | re-prefill 1.84x, answer 2.03x | 4.94 s | 9.64 s | 4.94 s | 4.94 s | 4.94 s | 4.94 s | 4.94 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | 1x | 3.06 s | 5.35 s | 3.12 s | 3.06 s | 3.06 s | 3.06 s | 3.06 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 2 Gbps | re-prefill 1.84x, answer 2.03x | 4.94 s | 6.35 s | 4.98 s | 4.94 s | 4.94 s | 5.17 s | 4.94 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 3 Gbps | 1x | 3.06 s | 4.25 s | 3.16 s | 3.06 s | 3.06 s | 3.06 s | 3.06 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 3 Gbps | re-prefill 1.84x, answer 2.03x | 4.94 s | 5.25 s | 5.00 s | 4.94 s | 4.87 s | 5.25 s | 4.87 s | 11.5k+ | {'doc_text': 65, 'doc_kv': 9} | -1.3% |
| 5 Gbps | 1x | 3.06 s | 3.37 s | 3.16 s | 3.05 s | 3.05 s | 3.29 s | 3.05 s | 13.4k+ | {'doc_text': 70, 'doc_kv': 4} | -0.3% |
| 5 Gbps | re-prefill 1.84x, answer 2.03x | 4.94 s | 4.37 s | 4.94 s | 4.80 s | 4.37 s | 4.37 s | 4.36 s | 4.3k+ | {'doc_text': 20, 'doc_kv': 54} | -0.2% |
| 10 Gbps | 1x | 3.06 s | 2.71 s | 2.89 s | 2.71 s | 2.71 s | 2.71 s | 2.70 s | 3.5k+ | {'doc_text': 15, 'doc_kv': 59} | -0.0% |
| 10 Gbps | re-prefill 1.84x, answer 2.03x | 4.94 s | 3.72 s | 4.20 s | 3.75 s | 3.72 s | 3.72 s | 3.72 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | 1x | 3.06 s | 2.38 s | 2.38 s | 2.38 s | 2.38 s | 2.38 s | 2.38 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | re-prefill 1.84x, answer 2.03x | 4.94 s | 3.39 s | 3.39 s | 3.39 s | 3.39 s | 3.39 s | 3.39 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |

By length + load vs the better fixed format of each setting: more than 1% faster at 1 of 12 settings (3 Gbps at re-prefill 1.84x, answer 2.03x), more than 1% slower at 0, within 1% elsewhere. Each policy against the best fixed format of each setting (which fixed format that is changes), over all 12 settings:

| policy | worst | mean |
|---|---|---|
| always doc_text | +45.8% | +11.1% |
| always doc_kv | +182.0% | +36.3% |
| length-blind | +13.0% | +3.6% |
| by length | +9.7% | +0.9% |
| by length + load | +0.0% | -0.2% |
| profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | +7.3% | +1.5% |
| oracle | +0.0% | -0.2% |

## Escalate on low receiver confidence: answer quality and latency on documents (MultiFieldQA, single document, Qwen3-0.6B, T4; held-out half)

Send the cache; when the receiver's confidence in its answer is below a threshold set on the fit half (escalate the q least confident there), the sender's notes follow and the receiver answers from them; an escalated document pays for both. Random = escalating as many held-out documents at random (2000 draws: mean F1, 5-95% range); P = share of random draws with at least the policy's F1.

| link | signal | q | escalated | mean F1 | mean e2e | random escalation: F1 | P |
|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | always doc_kv | - | 0% | 0.345 | 2.45 s | - | - |
| unshaped, RTT 2 ms | always notes | - | 100% | 0.374 | 6.34 s | - | - |
| unshaped, RTT 2 ms | oracle | - | 34% | 0.426 | 4.22 s | - | - |
| unshaped, RTT 2 ms | least likely answer token | 0.1 | 16% | 0.362 | 3.17 s | 0.350 (0.332-0.370) | 0.149 |
| unshaped, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.360 | 4.07 s | 0.354 (0.330-0.378) | 0.327 |
| unshaped, RTT 2 ms | least likely answer token | 0.5 | 55% | 0.360 | 5.18 s | 0.361 (0.335-0.386) | 0.527 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.1 | 12% | 0.348 | 2.93 s | 0.348 (0.333-0.366) | 0.472 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.25 | 22% | 0.349 | 3.37 s | 0.352 (0.331-0.373) | 0.577 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.5 | 38% | 0.347 | 3.99 s | 0.356 (0.332-0.380) | 0.731 |
| 6000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.345 | 3.17 s | - | - |
| 6000 Mbps, RTT 2 ms | always notes | - | 100% | 0.374 | 7.06 s | - | - |
| 6000 Mbps, RTT 2 ms | oracle | - | 34% | 0.426 | 4.94 s | - | - |
| 6000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 16% | 0.362 | 3.89 s | 0.350 (0.332-0.369) | 0.146 |
| 6000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 32% | 0.360 | 4.79 s | 0.355 (0.332-0.379) | 0.343 |
| 6000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 55% | 0.360 | 5.89 s | 0.361 (0.337-0.386) | 0.488 |
| 6000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 12% | 0.348 | 3.65 s | 0.348 (0.332-0.365) | 0.480 |
| 6000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 22% | 0.349 | 4.09 s | 0.352 (0.331-0.372) | 0.586 |
| 6000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 38% | 0.347 | 4.70 s | 0.356 (0.332-0.381) | 0.694 |

## Long-document QA: which hand-off wins per document length (HotpotQA, multi-passage, T4, 250 items, Qwen3-1.7B)

The sender reads a LongBench-E hotpotqa set of passages plus the question; the receiver gets only the question and the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; doc_kv_noinstr = without the sender's instruction span. Mean per bucket, on the documents every format measured on that link finished (n); F1 / EM as LongBench scores them.

| link | doc tokens | n | notes: e2e, F1 | doc_text: e2e, F1 | doc_kv: e2e, F1 | doc_kv_noinstr: e2e, F1 | fastest | best F1 |
|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 1 | 2.7 s, 0.17 | 0.6 s, 1.00 | 0.5 s, 1.00 | 1.2 s, 1.00 | doc_kv | doc_text |
| unshaped, RTT 2 ms | 2-4k | 25 | 5.1 s, 0.55 | 1.5 s, 0.48 | 1.2 s, 0.48 | 2.8 s, 0.44 | doc_kv | notes |
| unshaped, RTT 2 ms | 4-8k | 89 | 5.9 s, 0.53 | 2.6 s, 0.49 | 2.0 s, 0.49 | 4.8 s, 0.46 | doc_kv | notes |
| unshaped, RTT 2 ms | 8-16k | 135 | 10.4 s, 0.48 | 6.9 s, 0.42 | 4.7 s, 0.42 | 9.9 s, 0.43 | doc_kv | notes |
| 4000 Mbps, RTT 2 ms | 1-2k | 1 | - | 0.6 s, 1.00 | 0.7 s, 1.00 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 2-4k | 25 | - | 1.5 s, 0.48 | 1.7 s, 0.48 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 4-8k | 89 | - | 2.6 s, 0.49 | 2.8 s, 0.49 | - | doc_text | doc_text |
| 4000 Mbps, RTT 2 ms | 8-16k | 135 | - | 6.9 s, 0.42 | 6.5 s, 0.42 | - | doc_kv | doc_text |

The links as the cache transfers saw them (doc_kv: payload bytes x 8 / transfer time, median; a setting netem cannot hold delivers less than its label):

| link | transfers | goodput | of set |
|---|---|---|---|
| unshaped, RTT 2 ms | 250 | 11.72 Gbps | - |
| 4000 Mbps, RTT 2 ms | 250 | 3.96 Gbps | 99% |

Per-message choice (fit on half the items, scored on the other half, alternating within each length bucket; formats within 0.05 F1 of the best on the fitted half):

| link | held-out items | allowed | per-message: e2e, F1, picks | best fixed: e2e, F1 | per-message vs best fixed |
|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 124 | notes | 8.3 s, 0.51, {'notes': 124} | notes 8.3 s, 0.51 | +0% e2e [+0%, +0%], +0.00 F1 |
| 4000 Mbps, RTT 2 ms | 124 | doc_text, doc_kv | 4.6 s, 0.48, {'doc_text': 55, 'doc_kv': 69} | doc_kv 4.7 s, 0.48 | -2% e2e [-2%, -1%], +0.00 F1 |

(Brackets: 95% interval over 2000 resamples of the held-out documents.)

Latency / F1 trade-off with 95% intervals (2000 resamples of the documents; paired = against doc_text on the same documents and resamples):

| link | documents | format | mean e2e | mean F1 | paired: F1 - doc_text | paired: e2e / doc_text |
|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 250 | notes | 8.23 s [7.70, 8.76] | 0.504 [0.446, 0.562] | +0.048 [-0.006, +0.102] | 1.71x [1.60, 1.81] |
| unshaped, RTT 2 ms | 250 | doc_text | 4.81 s [4.47, 5.16] | 0.456 [0.401, 0.512] | - | - |
| unshaped, RTT 2 ms | 250 | doc_kv | 3.35 s [3.12, 3.57] | 0.456 [0.401, 0.512] | +0.000 [+0.000, +0.000] | 0.70x [0.69, 0.70] |
| unshaped, RTT 2 ms | 250 | doc_kv_noinstr | 7.34 s [6.93, 7.75] | 0.445 [0.390, 0.499] | -0.011 [-0.033, +0.012] | 1.53x [1.49, 1.56] |
| 4000 Mbps, RTT 2 ms | 250 | doc_text | 4.79 s [4.45, 5.14] | 0.456 [0.401, 0.512] | - | - |
| 4000 Mbps, RTT 2 ms | 250 | doc_kv | 4.67 s [4.38, 4.97] | 0.456 [0.401, 0.512] | +0.000 [+0.000, +0.000] | 0.97x [0.97, 0.98] |

Per document length: KV time / doc_text time on the same documents (below 1: sending the cache wins), with 95% intervals:

| link | doc tokens | documents | doc_kv / doc_text | doc_kv_noinstr / doc_text |
|---|---|---|---|---|
| unshaped, RTT 2 ms | 2-4k | 25 | 0.80x [0.77, 0.83] (n=25) | 1.84x [1.70, 1.97] (n=25) |
| unshaped, RTT 2 ms | 4-8k | 89 | 0.75x [0.74, 0.76] (n=89) | 1.81x [1.77, 1.85] (n=89) |
| unshaped, RTT 2 ms | 8-16k | 135 | 0.68x [0.67, 0.68] (n=135) | 1.44x [1.41, 1.48] (n=135) |
| 4000 Mbps, RTT 2 ms | 2-4k | 25 | 1.13x [1.11, 1.16] (n=25) | - |
| 4000 Mbps, RTT 2 ms | 4-8k | 89 | 1.08x [1.07, 1.08] (n=89) | - |
| 4000 Mbps, RTT 2 ms | 8-16k | 135 | 0.94x [0.94, 0.95] (n=135) | - |

## Controller on long-document QA: recompute or send, per document (replay, HotpotQA, multi-passage, Qwen3-1.7B, T4; 124 held-out documents)

Held out: 124 documents of 1348-15994 tokens; profiles fit on the other 126 (the other half of each length bucket). Choice: doc_text (the receiver re-prefills) or doc_kv (it loads the cache): the same state, so the same answers. Mean end-to-end time per document = measured compute + modeled link (2 ms + bytes / goodput) + receiver load (its re-prefill and answer, each x its slowdown: the primary set's, measured on its loaded passes (this set has none)). Length-blind = one mean compute time per format (the midterm's profile); by length = the by-length profile at load 1; + load = told the load; oracle = the faster per document, known afterwards. 'doc_kv wins at' = document lengths the by-length + load profile would send as KV. profile from MultiFieldQA, single document, Qwen3-1.7B, T4 = by length + load with the profile fit on that set's fit half: does a profile carry over?

| goodput | receiver load | always doc_text | always doc_kv | length-blind | by length | by length + load | profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | oracle | doc_kv wins at | by length + load: picks | vs best fixed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Gbps | 1x | 4.83 s | 10.76 s | 4.84 s | 4.83 s | 4.83 s | 4.83 s | 4.83 s | never | {'doc_text': 124, 'doc_kv': 0} | +0.0% |
| 1 Gbps | re-prefill 1.84x, answer 2.03x | 7.13 s | 11.21 s | 7.14 s | 7.13 s | 7.13 s | 7.13 s | 7.13 s | never | {'doc_text': 124, 'doc_kv': 0} | +0.0% |
| 2 Gbps | 1x | 4.83 s | 6.71 s | 4.96 s | 4.83 s | 4.83 s | 4.83 s | 4.83 s | never | {'doc_text': 124, 'doc_kv': 0} | +0.0% |
| 2 Gbps | re-prefill 1.84x, answer 2.03x | 7.13 s | 7.16 s | 7.19 s | 7.13 s | 6.87 s | 6.87 s | 6.87 s | 10.8k+ | {'doc_text': 83, 'doc_kv': 41} | -3.7% |
| 3 Gbps | 1x | 4.83 s | 5.35 s | 5.06 s | 4.83 s | 4.83 s | 4.83 s | 4.83 s | never | {'doc_text': 124, 'doc_kv': 0} | +0.0% |
| 3 Gbps | re-prefill 1.84x, answer 2.03x | 7.13 s | 5.80 s | 7.04 s | 7.13 s | 5.80 s | 5.80 s | 5.80 s | 2.9k+ | {'doc_text': 3, 'doc_kv': 121} | +0.0% |
| 5 Gbps | 1x | 4.83 s | 4.27 s | 4.64 s | 4.27 s | 4.27 s | 4.27 s | 4.27 s | 4.8k+ | {'doc_text': 20, 'doc_kv': 104} | -0.1% |
| 5 Gbps | re-prefill 1.84x, answer 2.03x | 7.13 s | 4.72 s | 5.96 s | 4.81 s | 4.72 s | 4.72 s | 4.72 s | every length | {'doc_text': 0, 'doc_kv': 124} | +0.0% |
| 10 Gbps | 1x | 4.83 s | 3.46 s | 3.46 s | 3.46 s | 3.46 s | 3.46 s | 3.46 s | every length | {'doc_text': 0, 'doc_kv': 124} | +0.0% |
| 10 Gbps | re-prefill 1.84x, answer 2.03x | 7.13 s | 3.91 s | 3.91 s | 3.91 s | 3.91 s | 3.91 s | 3.91 s | every length | {'doc_text': 0, 'doc_kv': 124} | +0.0% |
| 20 Gbps | 1x | 4.83 s | 3.05 s | 3.05 s | 3.05 s | 3.05 s | 3.05 s | 3.05 s | every length | {'doc_text': 0, 'doc_kv': 124} | +0.0% |
| 20 Gbps | re-prefill 1.84x, answer 2.03x | 7.13 s | 3.51 s | 3.51 s | 3.51 s | 3.51 s | 3.51 s | 3.51 s | every length | {'doc_text': 0, 'doc_kv': 124} | +0.0% |

By length + load vs the better fixed format of each setting: more than 1% faster at 1 of 12 settings (2 Gbps at re-prefill 1.84x, answer 2.03x), more than 1% slower at 0, within 1% elsewhere. Each policy against the best fixed format of each setting (which fixed format that is changes), over all 12 settings:

| policy | worst | mean |
|---|---|---|
| always doc_text | +103.5% | +30.9% |
| always doc_kv | +122.8% | +19.2% |
| length-blind | +26.1% | +5.4% |
| by length | +22.9% | +2.1% |
| by length + load | +0.0% | -0.3% |
| profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | +0.0% | -0.3% |
| oracle | +0.0% | -0.3% |

## Escalate on low receiver confidence: answer quality and latency on documents (HotpotQA, multi-passage, Qwen3-1.7B, T4; held-out half)

Send the cache; when the receiver's confidence in its answer is below a threshold set on the fit half (escalate the q least confident there), the sender's notes follow and the receiver answers from them; an escalated document pays for both. Random = escalating as many held-out documents at random (2000 draws: mean F1, 5-95% range); P = share of random draws with at least the policy's F1.

| link | signal | q | escalated | mean F1 | mean e2e | random escalation: F1 | P |
|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | always doc_kv | - | 0% | 0.475 | 3.35 s | - | - |
| unshaped, RTT 2 ms | always notes | - | 100% | 0.514 | 11.65 s | - | - |
| unshaped, RTT 2 ms | oracle | - | 24% | 0.592 | 5.80 s | - | - |
| unshaped, RTT 2 ms | least likely answer token | 0.1 | 10% | 0.482 | 4.34 s | 0.479 (0.462-0.496) | 0.378 |
| unshaped, RTT 2 ms | least likely answer token | 0.25 | 26% | 0.484 | 5.70 s | 0.486 (0.461-0.511) | 0.539 |
| unshaped, RTT 2 ms | least likely answer token | 0.5 | 47% | 0.471 | 7.26 s | 0.494 (0.466-0.521) | 0.910 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.1 | 10% | 0.475 | 4.27 s | 0.479 (0.462-0.497) | 0.658 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.25 | 27% | 0.481 | 5.53 s | 0.486 (0.460-0.512) | 0.603 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.5 | 47% | 0.474 | 7.21 s | 0.494 (0.466-0.522) | 0.879 |
| 4000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.475 | 4.69 s | - | - |
| 4000 Mbps, RTT 2 ms | always notes | - | 100% | 0.514 | 12.98 s | - | - |
| 4000 Mbps, RTT 2 ms | oracle | - | 24% | 0.592 | 7.13 s | - | - |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 10% | 0.482 | 5.67 s | 0.479 (0.461-0.497) | 0.387 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 26% | 0.484 | 7.03 s | 0.485 (0.461-0.510) | 0.538 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 47% | 0.471 | 8.59 s | 0.494 (0.467-0.522) | 0.919 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 10% | 0.475 | 5.60 s | 0.479 (0.462-0.497) | 0.669 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 27% | 0.481 | 6.87 s | 0.486 (0.460-0.510) | 0.643 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 47% | 0.474 | 8.54 s | 0.493 (0.465-0.521) | 0.871 |

## Long-document QA: which hand-off wins per document length (MultiFieldQA, single document, T4, 148 items, Qwen3-4B)

The sender reads a LongBench-E multifieldqa_en document plus the question; the receiver gets only the question and the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; doc_kv_noinstr = without the sender's instruction span. Mean per bucket, on the documents every format measured on that link finished (n); F1 / EM as LongBench scores them.

| link | doc tokens | n | notes: e2e, F1 | doc_text: e2e, F1 | doc_kv: e2e, F1 | doc_kv_noinstr: e2e, F1 | fastest | best F1 |
|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 6.8 s, 0.41 | 2.9 s, 0.40 | 2.4 s, 0.40 | 2.8 s, 0.41 | doc_kv | doc_kv_noinstr |
| unshaped, RTT 2 ms | 2-4k | 30 | 6.3 s, 0.67 | 3.5 s, 0.66 | 2.6 s, 0.66 | 3.5 s, 0.65 | doc_kv | notes |
| unshaped, RTT 2 ms | 4-8k | 48 | 11.4 s, 0.50 | 8.2 s, 0.54 | 5.8 s, 0.54 | 8.5 s, 0.55 | doc_kv | doc_kv_noinstr |
| unshaped, RTT 2 ms | 8-16k | 62 | 15.9 s, 0.48 | 15.6 s, 0.49 | 10.5 s, 0.49 | 16.3 s, 0.50 | doc_kv | doc_kv_noinstr |
| 1000 Mbps, RTT 2 ms | 1-2k | 8 | - | 2.9 s, 0.40 | 4.2 s, 0.40 | - | doc_text | doc_text |
| 1000 Mbps, RTT 2 ms | 2-4k | 30 | - | 3.5 s, 0.66 | 5.9 s, 0.66 | - | doc_text | doc_text |
| 1000 Mbps, RTT 2 ms | 4-8k | 48 | - | 8.1 s, 0.54 | 12.4 s, 0.54 | - | doc_text | doc_text |
| 1000 Mbps, RTT 2 ms | 8-16k | 62 | - | 15.5 s, 0.49 | 21.6 s, 0.49 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 1-2k | 8 | - | 2.9 s, 0.40 | 3.2 s, 0.40 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 2-4k | 30 | - | 3.5 s, 0.66 | 4.0 s, 0.66 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 4-8k | 48 | - | 8.1 s, 0.54 | 8.7 s, 0.54 | - | doc_text | doc_text |
| 2000 Mbps, RTT 2 ms | 8-16k | 62 | - | 15.5 s, 0.49 | 15.4 s, 0.49 | - | doc_kv | doc_text |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | - | 2.9 s, 0.40 | 2.7 s, 0.40 | - | doc_kv | doc_text |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | - | 3.5 s, 0.66 | 3.1 s, 0.66 | - | doc_kv | doc_text |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | - | 8.2 s, 0.54 | 6.9 s, 0.54 | - | doc_kv | doc_text |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | - | 15.5 s, 0.49 | 12.3 s, 0.49 | - | doc_kv | doc_text |

The links as the cache transfers saw them (doc_kv: payload bytes x 8 / transfer time, median; a setting netem cannot hold delivers less than its label):

| link | transfers | goodput | of set |
|---|---|---|---|
| unshaped, RTT 2 ms | 148 | 9.33 Gbps | - |
| 1000 Mbps, RTT 2 ms | 148 | 0.99 Gbps | 99% |
| 2000 Mbps, RTT 2 ms | 148 | 1.98 Gbps | 99% |
| 4000 Mbps, RTT 2 ms | 148 | 3.96 Gbps | 99% |

Per-message choice (fit on half the items, scored on the other half, alternating within each length bucket; formats within 0.05 F1 of the best on the fitted half):

| link | held-out items | allowed | per-message: e2e, F1, picks | best fixed: e2e, F1 | per-message vs best fixed |
|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 74 | notes, doc_text, doc_kv, doc_kv_noinstr | 7.0 s, 0.50, {'doc_text': 3, 'doc_kv': 71} | doc_kv 7.0 s, 0.50 | +0% e2e [+0%, +1%], +0.00 F1 |
| 1000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 10.1 s, 0.50, {'doc_text': 74} | doc_text 10.1 s, 0.50 | +0% e2e [+0%, +0%], +0.00 F1 |
| 2000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 10.0 s, 0.50, {'doc_text': 53, 'doc_kv': 21} | doc_text 10.1 s, 0.50 | -1% e2e [-2%, -0%], +0.00 F1 |
| 4000 Mbps, RTT 2 ms | 74 | doc_text, doc_kv | 8.3 s, 0.50, {'doc_text': 8, 'doc_kv': 66} | doc_kv 8.2 s, 0.50 | +0% e2e [+0%, +1%], +0.00 F1 |

(Brackets: 95% interval over 2000 resamples of the held-out documents.)

Latency / F1 trade-off with 95% intervals (2000 resamples of the documents; paired = against doc_text on the same documents and resamples):

| link | documents | format | mean e2e | mean F1 | paired: F1 - doc_text | paired: e2e / doc_text |
|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 148 | notes | 12.01 s [10.98, 13.07] | 0.522 [0.470, 0.574] | -0.013 [-0.050, +0.025] | 1.20x [1.11, 1.29] |
| unshaped, RTT 2 ms | 148 | doc_text | 10.03 s [9.09, 10.98] | 0.535 [0.482, 0.585] | - | - |
| unshaped, RTT 2 ms | 148 | doc_kv | 6.92 s [6.30, 7.55] | 0.535 [0.482, 0.585] | +0.000 [+0.000, +0.000] | 0.69x [0.68, 0.70] |
| unshaped, RTT 2 ms | 148 | doc_kv_noinstr | 10.44 s [9.51, 11.39] | 0.540 [0.487, 0.592] | +0.005 [-0.005, +0.016] | 1.04x [1.03, 1.05] |
| 1000 Mbps, RTT 2 ms | 148 | doc_text | 9.99 s [9.05, 10.93] | 0.535 [0.482, 0.585] | - | - |
| 1000 Mbps, RTT 2 ms | 148 | doc_kv | 14.49 s [13.31, 15.69] | 0.535 [0.482, 0.585] | +0.000 [+0.000, +0.000] | 1.45x [1.43, 1.47] |
| 2000 Mbps, RTT 2 ms | 148 | doc_text | 10.01 s [9.07, 10.95] | 0.535 [0.482, 0.585] | - | - |
| 2000 Mbps, RTT 2 ms | 148 | doc_kv | 10.24 s [9.38, 11.13] | 0.535 [0.482, 0.585] | +0.000 [+0.000, +0.000] | 1.02x [1.01, 1.03] |
| 4000 Mbps, RTT 2 ms | 148 | doc_text | 10.03 s [9.09, 10.98] | 0.535 [0.482, 0.585] | - | - |
| 4000 Mbps, RTT 2 ms | 148 | doc_kv | 8.13 s [7.42, 8.85] | 0.535 [0.482, 0.585] | +0.000 [+0.000, +0.000] | 0.81x [0.80, 0.82] |

Per document length: KV time / doc_text time on the same documents (below 1: sending the cache wins), with 95% intervals:

| link | doc tokens | documents | doc_kv / doc_text | doc_kv_noinstr / doc_text |
|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 8 | 0.83x [0.76, 0.87] (n=8) | 0.98x [0.95, 1.00] (n=8) |
| unshaped, RTT 2 ms | 2-4k | 30 | 0.73x [0.71, 0.75] (n=30) | 0.99x [0.97, 1.01] (n=30) |
| unshaped, RTT 2 ms | 4-8k | 48 | 0.71x [0.69, 0.72] (n=48) | 1.05x [1.02, 1.07] (n=48) |
| unshaped, RTT 2 ms | 8-16k | 62 | 0.68x [0.66, 0.69] (n=62) | 1.05x [1.03, 1.06] (n=62) |
| 1000 Mbps, RTT 2 ms | 1-2k | 8 | 1.47x [1.34, 1.65] (n=8) | - |
| 1000 Mbps, RTT 2 ms | 2-4k | 30 | 1.69x [1.63, 1.75] (n=30) | - |
| 1000 Mbps, RTT 2 ms | 4-8k | 48 | 1.53x [1.50, 1.56] (n=48) | - |
| 1000 Mbps, RTT 2 ms | 8-16k | 62 | 1.39x [1.38, 1.41] (n=62) | - |
| 2000 Mbps, RTT 2 ms | 1-2k | 8 | 1.11x [1.08, 1.16] (n=8) | - |
| 2000 Mbps, RTT 2 ms | 2-4k | 30 | 1.15x [1.13, 1.16] (n=30) | - |
| 2000 Mbps, RTT 2 ms | 4-8k | 48 | 1.07x [1.06, 1.08] (n=48) | - |
| 2000 Mbps, RTT 2 ms | 8-16k | 62 | 0.99x [0.98, 1.00] (n=62) | - |
| 4000 Mbps, RTT 2 ms | 1-2k | 8 | 0.94x [0.91, 0.95] (n=8) | - |
| 4000 Mbps, RTT 2 ms | 2-4k | 30 | 0.88x [0.87, 0.89] (n=30) | - |
| 4000 Mbps, RTT 2 ms | 4-8k | 48 | 0.84x [0.83, 0.85] (n=48) | - |
| 4000 Mbps, RTT 2 ms | 8-16k | 62 | 0.79x [0.78, 0.80] (n=62) | - |

## Controller on long-document QA: recompute or send, per document (replay, MultiFieldQA, single document, Qwen3-4B, T4; 74 held-out documents)

Held out: 74 documents of 1301-14851 tokens; profiles fit on the other 74 (the other half of each length bucket). Choice: doc_text (the receiver re-prefills) or doc_kv (it loads the cache): the same state, so the same answers. Mean end-to-end time per document = measured compute + modeled link (2 ms + bytes / goodput) + receiver load (its re-prefill and answer, each x its slowdown: the primary set's, measured on its loaded passes (this set has none)). Length-blind = one mean compute time per format (the midterm's profile); by length = the by-length profile at load 1; + load = told the load; oracle = the faster per document, known afterwards. 'doc_kv wins at' = document lengths the by-length + load profile would send as KV. profile from MultiFieldQA, single document, Qwen3-1.7B, T4 = by length + load with the profile fit on that set's fit half: does a profile carry over?

| goodput | receiver load | always doc_text | always doc_kv | length-blind | by length | by length + load | profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | oracle | doc_kv wins at | by length + load: picks | vs best fixed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Gbps | 1x | 10.14 s | 14.56 s | 10.53 s | 10.14 s | 10.14 s | 10.14 s | 10.14 s | never | {'doc_text': 74, 'doc_kv': 0} | +0.0% |
| 1 Gbps | re-prefill 1.84x, answer 2.03x | 15.67 s | 16.65 s | 15.87 s | 15.67 s | 15.55 s | 15.67 s | 15.55 s | 11.9k+ | {'doc_text': 65, 'doc_kv': 9} | -0.7% |
| 2 Gbps | 1x | 10.14 s | 10.33 s | 10.38 s | 9.99 s | 9.99 s | 10.14 s | 9.99 s | 10.0k+ | {'doc_text': 60, 'doc_kv': 14} | -1.5% |
| 2 Gbps | re-prefill 1.84x, answer 2.03x | 15.67 s | 12.42 s | 15.20 s | 14.18 s | 12.42 s | 14.40 s | 12.42 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 3 Gbps | 1x | 10.14 s | 8.92 s | 9.51 s | 8.92 s | 8.92 s | 10.14 s | 8.92 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 3 Gbps | re-prefill 1.84x, answer 2.03x | 15.67 s | 11.01 s | 12.87 s | 11.01 s | 11.01 s | 11.01 s | 11.01 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 5 Gbps | 1x | 10.14 s | 7.79 s | 7.79 s | 7.79 s | 7.79 s | 7.98 s | 7.79 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 5 Gbps | re-prefill 1.84x, answer 2.03x | 15.67 s | 9.88 s | 9.88 s | 9.88 s | 9.88 s | 9.88 s | 9.88 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 10 Gbps | 1x | 10.14 s | 6.95 s | 6.95 s | 6.95 s | 6.95 s | 6.95 s | 6.95 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 10 Gbps | re-prefill 1.84x, answer 2.03x | 15.67 s | 9.03 s | 9.03 s | 9.03 s | 9.03 s | 9.03 s | 9.03 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | 1x | 10.14 s | 6.52 s | 6.52 s | 6.52 s | 6.52 s | 6.52 s | 6.52 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |
| 20 Gbps | re-prefill 1.84x, answer 2.03x | 15.67 s | 8.61 s | 8.61 s | 8.61 s | 8.61 s | 8.61 s | 8.61 s | every length | {'doc_text': 0, 'doc_kv': 74} | +0.0% |

By length + load vs the better fixed format of each setting: more than 1% faster at 1 of 12 settings (2 Gbps at 1x), more than 1% slower at 0, within 1% elsewhere. Each policy against the best fixed format of each setting (which fixed format that is changes), over all 12 settings:

| policy | worst | mean |
|---|---|---|
| always doc_text | +82.0% | +35.7% |
| always doc_kv | +43.5% | +4.3% |
| length-blind | +22.4% | +4.4% |
| by length | +14.2% | +1.1% |
| by length + load | +0.0% | -0.2% |
| profile from MultiFieldQA, single document, Qwen3-1.7B, T4 | +16.0% | +2.7% |
| oracle | +0.0% | -0.2% |

## Escalate on low receiver confidence: answer quality and latency on documents (MultiFieldQA, single document, Qwen3-4B, T4; held-out half)

Send the cache; when the receiver's confidence in its answer is below a threshold set on the fit half (escalate the q least confident there), the sender's notes follow and the receiver answers from them; an escalated document pays for both. Random = escalating as many held-out documents at random (2000 draws: mean F1, 5-95% range); P = share of random draws with at least the policy's F1.

| link | signal | q | escalated | mean F1 | mean e2e | random escalation: F1 | P |
|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | always doc_kv | - | 0% | 0.503 | 7.02 s | - | - |
| unshaped, RTT 2 ms | always notes | - | 100% | 0.508 | 18.76 s | - | - |
| unshaped, RTT 2 ms | oracle | - | 31% | 0.561 | 11.05 s | - | - |
| unshaped, RTT 2 ms | least likely answer token | 0.1 | 9% | 0.503 | 8.53 s | 0.504 (0.491-0.516) | 0.544 |
| unshaped, RTT 2 ms | least likely answer token | 0.25 | 24% | 0.498 | 10.47 s | 0.504 (0.487-0.522) | 0.746 |
| unshaped, RTT 2 ms | least likely answer token | 0.5 | 65% | 0.529 | 15.22 s | 0.506 (0.486-0.526) | 0.023 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.1 | 9% | 0.509 | 7.96 s | 0.504 (0.491-0.516) | 0.240 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.25 | 28% | 0.509 | 10.35 s | 0.505 (0.486-0.523) | 0.357 |
| unshaped, RTT 2 ms | mean log-probability of the answer | 0.5 | 61% | 0.529 | 14.49 s | 0.507 (0.487-0.526) | 0.029 |
| 1000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.503 | 14.61 s | - | - |
| 1000 Mbps, RTT 2 ms | always notes | - | 100% | 0.508 | 26.35 s | - | - |
| 1000 Mbps, RTT 2 ms | oracle | - | 31% | 0.561 | 18.63 s | - | - |
| 1000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 9% | 0.503 | 16.12 s | 0.504 (0.491-0.516) | 0.536 |
| 1000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 24% | 0.498 | 18.06 s | 0.504 (0.487-0.522) | 0.728 |
| 1000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 65% | 0.529 | 22.81 s | 0.507 (0.487-0.526) | 0.030 |
| 1000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 9% | 0.509 | 15.55 s | 0.504 (0.491-0.516) | 0.255 |
| 1000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 28% | 0.509 | 17.94 s | 0.505 (0.487-0.523) | 0.358 |
| 1000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 61% | 0.529 | 22.08 s | 0.507 (0.486-0.528) | 0.041 |
| 2000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.503 | 10.35 s | - | - |
| 2000 Mbps, RTT 2 ms | always notes | - | 100% | 0.508 | 22.09 s | - | - |
| 2000 Mbps, RTT 2 ms | oracle | - | 31% | 0.561 | 14.38 s | - | - |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 9% | 0.503 | 11.86 s | 0.504 (0.491-0.516) | 0.542 |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 24% | 0.498 | 13.80 s | 0.505 (0.487-0.521) | 0.763 |
| 2000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 65% | 0.529 | 18.56 s | 0.506 (0.486-0.525) | 0.026 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 9% | 0.509 | 11.29 s | 0.504 (0.492-0.516) | 0.240 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 28% | 0.509 | 13.68 s | 0.505 (0.485-0.523) | 0.384 |
| 2000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 61% | 0.529 | 17.82 s | 0.506 (0.486-0.527) | 0.036 |
| 4000 Mbps, RTT 2 ms | always doc_kv | - | 0% | 0.503 | 8.23 s | - | - |
| 4000 Mbps, RTT 2 ms | always notes | - | 100% | 0.508 | 19.97 s | - | - |
| 4000 Mbps, RTT 2 ms | oracle | - | 31% | 0.561 | 12.26 s | - | - |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.1 | 9% | 0.503 | 9.74 s | 0.504 (0.491-0.516) | 0.541 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.25 | 24% | 0.498 | 11.68 s | 0.505 (0.487-0.523) | 0.743 |
| 4000 Mbps, RTT 2 ms | least likely answer token | 0.5 | 65% | 0.529 | 16.44 s | 0.507 (0.487-0.527) | 0.034 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.1 | 9% | 0.509 | 9.17 s | 0.504 (0.491-0.516) | 0.231 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.25 | 28% | 0.509 | 11.56 s | 0.504 (0.485-0.523) | 0.355 |
| 4000 Mbps, RTT 2 ms | mean log-probability of the answer | 0.5 | 61% | 0.529 | 15.70 s | 0.507 (0.486-0.527) | 0.034 |

## Controller live on long-document QA (held-out documents)

Per link and receiver load: the controller's picks and mean end-to-end time and F1; best fixed / oracle = the formats it could pick, measured on the same documents in a fixed-format run at the same link and load (- when there is none); link and load = its own estimates (median over decisions, last decision); decision = median per message, re-probes included.

| link | receiver | n | oom | picks | live: e2e, F1 | paired n: live e2e, F1 | best fixed: e2e | live - best fixed (95% CI) | oracle (lower bound): e2e | link estimate | re-prefill load factor (median, last) | decision | re-probes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L4, Qwen3-1.7B, MultiFieldQA: unshaped, RTT 2 ms | none | 74 | 0 | {'doc_text': 34, 'doc_kv': 40} | 2.48 s, 0.44 | 74: 2.48 s, 0.44 | doc_text 2.45 s | +0.03 s (-0.02 to +0.10) | 2.44 s | 8.74 Gbps | 0.49, 0.40 | 0.0 ms | 0 |
| L4, Qwen3-1.7B, MultiFieldQA: unshaped, RTT 2 ms | prefill-loop | 74 | 0 | {'doc_text': 63, 'doc_kv': 11} | 3.94 s, 0.44 | 74: 3.94 s, 0.44 | doc_text 3.88 s | +0.06 s (+0.02 to +0.11) | 3.88 s | 3.97 Gbps | 0.94, 0.84 | 0.0 ms | 2, 258 ms total |
| L4, Qwen3-1.7B, MultiFieldQA: 4000 Mbps, RTT 2 ms | none | 74 | 0 | {'doc_text': 74} | 2.47 s, 0.44 | 74: 2.47 s, 0.44 | doc_text 2.45 s | +0.02 s (+0.01 to +0.03) | 2.45 s | 3.97 Gbps | 0.53, 0.45 | 0.0 ms | 5, 644 ms total |
| L4, Qwen3-1.7B, MultiFieldQA: 4000 Mbps, RTT 2 ms | prefill-loop | 74 | 0 | {'doc_text': 66, 'doc_kv': 8} | 3.91 s, 0.44 | 74: 3.91 s, 0.44 | doc_text 3.86 s | +0.05 s (+0.02 to +0.09) | 3.86 s | 3.96 Gbps | 0.95, 0.83 | 0.0 ms | 3, 386 ms total |
| L40S, Qwen3-1.7B, MultiFieldQA: unshaped, RTT 2 ms | none | 74 | 0 | {'doc_text': 54, 'doc_kv': 20} | 1.38 s, 0.44 | 74: 1.38 s, 0.44 | doc_text 1.23 s | +0.15 s (+0.06 to +0.26) | 1.23 s | 9.96 Gbps | 0.15, 0.13 | 0.1 ms | 2, 101 ms total |
| L40S, Qwen3-1.7B, MultiFieldQA: unshaped, RTT 2 ms | prefill-loop | 74 | 0 | {'doc_text': 54, 'doc_kv': 20} | 1.54 s, 0.44 | 74: 1.54 s, 0.44 | doc_text 1.41 s | +0.14 s (+0.07 to +0.21) | 1.41 s | 7.73 Gbps | 0.24, 0.21 | 0.1 ms | 2, 146 ms total |
| L40S, Qwen3-1.7B, MultiFieldQA: 8000 Mbps, RTT 2 ms | none | 74 | 0 | {'doc_text': 54, 'doc_kv': 20} | 1.39 s, 0.44 | 74: 1.39 s, 0.44 | doc_text 1.24 s | +0.15 s (+0.08 to +0.23) | 1.24 s | 7.83 Gbps | 0.15, 0.13 | 0.0 ms | 2, 146 ms total |
| L40S, Qwen3-1.7B, MultiFieldQA: 8000 Mbps, RTT 2 ms | prefill-loop | 74 | 0 | {'doc_text': 54, 'doc_kv': 20} | 1.54 s, 0.44 | 74: 1.54 s, 0.44 | doc_text 1.41 s | +0.13 s (+0.07 to +0.21) | 1.41 s | 7.79 Gbps | 0.24, 0.21 | 0.1 ms | 2, 145 ms total |
| T4, Qwen3-1.7B, MultiFieldQA: unshaped, RTT 2 ms | none | 74 | 0 | {'doc_text': 2, 'doc_kv': 72} | 3.41 s, 0.44 | 74: 3.41 s, 0.44 | doc_kv 3.54 s | -0.14 s (-0.21 to -0.04) | 3.54 s | 15.14 Gbps | 1.26, 0.52 | 0.0 ms | 0 |
| T4, Qwen3-1.7B, MultiFieldQA: unshaped, RTT 2 ms | prefill-loop | 74 | 0 | {'doc_text': 7, 'doc_kv': 67} | 5.81 s, 0.44 | 74: 5.81 s, 0.44 | doc_text 7.07 s | -1.27 s (-1.54 to -1.01) | 6.99 s | 3.96 Gbps | 1.52, 1.39 | 0.0 ms | 0 |
| T4, Qwen3-1.7B, MultiFieldQA: 4000 Mbps, RTT 2 ms | none | 74 | 0 | {'doc_text': 54, 'doc_kv': 20} | 4.46 s, 0.44 | 74: 4.46 s, 0.44 | doc_text 4.53 s | -0.07 s (-0.13 to -0.01) | 4.43 s | 3.96 Gbps | 1.00, 0.92 | 0.0 ms | 0 |
| T4, Qwen3-1.7B, MultiFieldQA: 4000 Mbps, RTT 2 ms | prefill-loop | 74 | 0 | {'doc_text': 5, 'doc_kv': 69} | 5.80 s, 0.44 | 74: 5.80 s, 0.44 | doc_kv 5.72 s | +0.08 s (+0.01 to +0.19) | 5.72 s | 3.96 Gbps | 1.64, 1.32 | 0.0 ms | 0 |

## Controller live under changing link and load (70 held-out documents, schedule 14:0:none,14:2000:none,14:3000:prefill-loop,14:3000:none,14:0:none)

Conditions changed between messages (scripts/longqa_dynamic.sh). Fixed pass: doc_text and doc_kv for every document; static / told: the live controller's profile replayed on the fixed pass, told the first segment's / each segment's conditions as measured there (goodput from the doc_kv transfers, load = observed / predicted receiver time); live controller: a separate run on the same documents and schedule, told nothing. Mean end-to-end time per message.

| segment | n | measured goodput | load factor | always doc_text | always doc_kv | static (starting conditions) | told | live controller | oracle | live picks: doc_kv | live estimates: goodput, load (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0: unshaped, none | 14 | 12.62 Gbps | 1.24x | 3.06 s | 2.68 s | 2.68 s | 2.68 s | 3.09 s | 2.66 s | 0 | 2.79 Gbps, 1.11x |
| 1: 2 Gbps, none | 14 | 1.98 Gbps | 1.13x | 3.64 s | 5.21 s | 5.21 s | 3.64 s | 3.66 s | 3.64 s | 0 | 1.98 Gbps, 1.12x |
| 2: 3 Gbps, prefill-loop | 14 | 2.97 Gbps | 2.09x | 5.61 s | 5.05 s | 5.05 s | 5.05 s | 5.20 s | 5.05 s | 5 | 2.97 Gbps, 1.55x |
| 3: 3 Gbps, none | 14 | 2.97 Gbps | 0.96x | 4.84 s | 5.48 s | 5.48 s | 4.84 s | 4.91 s | 4.84 s | 1 | 2.97 Gbps, 1.16x |
| 4: unshaped, none | 14 | 2.97 Gbps | 0.90x | 6.44 s | 7.04 s | 7.04 s | 6.44 s | 6.50 s | 6.44 s | 0 | 2.97 Gbps, 1.06x |
| total | 70 | | | 330 s (+4.3%) | 356 s (+12.5%) | 356 s (+12.5%) | 317 s (+0.1%) | 327 s (+3.3%) | 317 s (+0.0%) | | |

Live controller: 8 re-probes (1223 ms in all), median decision 0.0 ms. Totals in brackets: over the oracle.

## Controller live under changing link and load (70 held-out documents, schedule 14:2000:prefill-loop,14:0:none,14:3000:none,14:0:prefill-loop,14:2000:none)

Conditions changed between messages (scripts/longqa_dynamic.sh). Fixed pass: doc_text and doc_kv for every document; static / told: the live controller's profile replayed on the fixed pass, told the first segment's / each segment's conditions as measured there (goodput from the doc_kv transfers, load = observed / predicted receiver time); live controller: a separate run on the same documents and schedule, told nothing. Mean end-to-end time per message.

| segment | n | measured goodput | load factor | always doc_text | always doc_kv | static (starting conditions) | told | live controller | oracle | live picks: doc_kv | live estimates: goodput, load (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0: 2 Gbps, prefill-loop | 14 | 1.98 Gbps | 2.16x | 4.80 s | 5.33 s | 4.94 s | 4.94 s | 4.80 s | 4.80 s | 0 | 1.98 Gbps, 1.80x |
| 1: unshaped, none | 14 | 1.98 Gbps | 1.13x | 3.64 s | 5.21 s | 4.56 s | 3.64 s | 3.66 s | 3.64 s | 0 | 1.98 Gbps, 1.17x |
| 2: 3 Gbps, none | 14 | 2.97 Gbps | 1.13x | 3.62 s | 4.16 s | 3.80 s | 3.64 s | 3.74 s | 3.62 s | 1 | 2.97 Gbps, 1.12x |
| 3: unshaped, prefill-loop | 14 | 2.97 Gbps | 1.89x | 7.72 s | 6.99 s | 7.17 s | 6.99 s | 7.17 s | 6.99 s | 10 | 2.97 Gbps, 1.61x |
| 4: 2 Gbps, none | 14 | 1.98 Gbps | 0.90x | 6.44 s | 8.54 s | 8.05 s | 6.44 s | 6.76 s | 6.44 s | 2 | 2.47 Gbps, 1.14x |
| total | 70 | | | 367 s (+2.9%) | 423 s (+18.6%) | 399 s (+11.9%) | 359 s (+0.6%) | 366 s (+2.5%) | 357 s (+0.0%) | | |

Live controller: 7 re-probes (863 ms in all), median decision 0.0 ms. Totals in brackets: over the oracle.

## Drift check: the same documents again, just before the live controller

Again / first = the drift run over the fixed run hours earlier, same documents, format, link and machines; median of per-document ratios, 95% bootstrap interval over documents.

| pair | model | link | format | n | e2e: again / first (95% CI) | transfer: again / first (95% CI) | identical answers |
|---|---|---|---|---|---|---|---|
| L4 | Qwen3-1.7B | 4000 Mbps, RTT 2 ms | doc_kv | 19 | 0.997 (0.995-1.000) | 1.000 (1.000-1.000) | 100% |
| L4 | Qwen3-1.7B | 4000 Mbps, RTT 2 ms | doc_text | 19 | 0.989 (0.985-0.993) | 1.016 (1.005-1.027) | 100% |
| L40S | Qwen3-1.7B | 8000 Mbps, RTT 2 ms | doc_kv | 19 | 0.997 (0.994-1.014) | 0.990 (0.982-1.017) | 100% |
| L40S | Qwen3-1.7B | 8000 Mbps, RTT 2 ms | doc_text | 19 | 0.998 (0.990-1.006) | 1.005 (0.996-1.021) | 100% |
| T4 | Qwen3-1.7B | 4000 Mbps, RTT 2 ms | doc_kv | 19 | 1.002 (1.001-1.006) | 1.000 (1.000-1.000) | 100% |
| T4 | Qwen3-1.7B | 4000 Mbps, RTT 2 ms | doc_text | 19 | 1.000 (0.997-1.002) | 1.007 (0.993-1.018) | 100% |

## What a document's answer depends on

The receiver answers greedily, so the same state must give the same answer: pairs of the same document (model, dataset, link, load, GPU) differing only in the thing compared.

| comparison | expected | pairs | identical answers | same F1 | mean F1 change |
|---|---|---|---|---|---|
| cache vs re-read: doc_kv vs doc_text | identical | 4644 | 4644 (100%) | 100% | 0.000 |
| each shaped link vs unshaped | identical | 6465 | 6465 (100%) | 100% | 0.000 |
| receiver under GPU load vs alone | identical | 2125 | 2125 (100%) | 100% | 0.000 |
| controller live vs the fixed run | identical | 888 | 888 (100%) | 100% | 0.000 |
| L4 / L40S vs T4 | close (other GPU kernels round differently) | 2534 | 2507 (99%) | 99% | 0.002 |

Answers at the token cap (the receiver's answer limit; such an answer may be cut short):

| model | dataset | format | answers | at the cap |
|---|---|---|---|---|
| Qwen3-0.6B | MultiFieldQA, single document | doc_kv | 148 | 7.4% |
| Qwen3-0.6B | MultiFieldQA, single document | doc_text | 148 | 7.4% |
| Qwen3-1.7B | HotpotQA, multi-passage | doc_kv | 250 | 8.0% |
| Qwen3-1.7B | HotpotQA, multi-passage | doc_text | 250 | 8.0% |
| Qwen3-1.7B | MultiFieldQA, single document | doc_kv | 444 | 16.9% |
| Qwen3-1.7B | MultiFieldQA, single document | doc_text | 444 | 16.9% |
| Qwen3-4B | MultiFieldQA, single document | doc_kv | 148 | 20.3% |
| Qwen3-4B | MultiFieldQA, single document | doc_text | 148 | 20.3% |
| Qwen3-8B | MultiFieldQA, single document | doc_kv | 148 | 10.8% |
| Qwen3-8B | MultiFieldQA, single document | doc_text | 148 | 10.8% |
