# Midterm results

Qwen3-1.7B fp16, 2x g4dn.xlarge (T4), GSM8K test items 1-99 (99 items finished by every format; item 0 dropped as warmup).

## Per-format summary (medians)

| format | acc (95% CI) | payload | sender gen | encode | decode | judger | compute total |
|---|---|---|---|---|---|---|---|
| text | 0.89 (0.81-0.94) | 0.00 MB | 52.6 s | 0 ms | 0 ms | 12.8 s | 64.8 s |
| kv_full | 0.78 (0.69-0.85) | 61.13 MB | 1.4 s | 96 ms | 64 ms | 17.4 s | 19.0 s |
| kv_int8 | 0.81 (0.72-0.87) | 31.04 MB | 1.3 s | 372 ms | 224 ms | 17.3 s | 19.4 s |
| kv_int4 | 0.65 (0.55-0.73) | 17.19 MB | 1.3 s | 387 ms | 211 ms | 18.9 s | 20.7 s |
| kv_topk | 0.88 (0.80-0.93) | 15.37 MB | 1.3 s | 95 ms | 8 ms | 22.5 s | 23.9 s |
| kv_latent_only | 0.85 (0.76-0.91) | 1.61 MB | 1.3 s | 53 ms | 2 ms | 23.3 s | 24.7 s |

## Measured link (tc netem, a->b)

| set bw | rtt | latency term | goodput |
|---|---|---|---|
| unshaped | 2 ms | 3.9 ms | 3332 Mbps |
| unshaped | 50 ms | 39.7 ms | 555 Mbps |
| 10 Mbps | 2 ms | 2.6 ms | 10 Mbps |
| 10 Mbps | 50 ms | 49.3 ms | 10 Mbps |
| 25 Mbps | 2 ms | 0.5 ms | 25 Mbps |
| 25 Mbps | 50 ms | 48.8 ms | 25 Mbps |
| 50 Mbps | 2 ms | 1.0 ms | 49 Mbps |
| 50 Mbps | 50 ms | 48.4 ms | 49 Mbps |
| 100 Mbps | 2 ms | 0.3 ms | 98 Mbps |
| 100 Mbps | 50 ms | 48.4 ms | 98 Mbps |
| 250 Mbps | 2 ms | 1.4 ms | 242 Mbps |
| 250 Mbps | 50 ms | 50.3 ms | 243 Mbps |
| 500 Mbps | 2 ms | 1.1 ms | 474 Mbps |
| 500 Mbps | 50 ms | 45.5 ms | 418 Mbps |
| 1000 Mbps | 2 ms | 1.2 ms | 908 Mbps |
| 1000 Mbps | 50 ms | 36.0 ms | 436 Mbps |
| 2500 Mbps | 2 ms | 1.1 ms | 2011 Mbps |
| 2500 Mbps | 50 ms | 34.3 ms | 467 Mbps |

## Crossover vs text (ideal link: transfer = bytes*8/bw)

KV format f beats text above bw* = 8(B_f - B_text) / (C_text - C_f).

| format | median payload | compute saved vs text | bw* |
|---|---|---|---|
| kv_full | 61.13 MB | 50.4 s | 9.7 Mbps |
| kv_int8 | 31.04 MB | 49.2 s | 5.0 Mbps |
| kv_int4 | 17.19 MB | 47.9 s | 2.9 Mbps |
| kv_topk | 15.37 MB | 47.0 s | 2.6 Mbps |
| kv_latent_only | 1.61 MB | 43.5 s | 0.3 Mbps |

## Jev fidelity signal

AUC of Jev P(needs full fidelity) for predicting a wrong answer (all items):

| format | AUC | error rate |
|---|---|---|
| text | 0.71 | 0.11 |
| kv_full | 0.71 | 0.22 |
| kv_int8 | 0.67 | 0.19 |
| kv_int4 | 0.63 | 0.35 |
| kv_topk | 0.70 | 0.12 |
| kv_latent_only | 0.63 | 0.15 |

Jev latency: median 136 ms (charged to every jev@ decision).

## Controller replay (profile: 49 even items; eval: 50 odd items)

cost@tol keeps formats within tol of the best profiled accuracy, then picks the fastest predicted. Allowed: cost@0: text; cost@0.1: text, kv_topk, kv_latent_only; cost@0.2: text, kv_full, kv_int8, kv_topk, kv_latent_only; cost@1: text, kv_full, kv_int8, kv_int4, kv_topk, kv_latent_only.

| rtt | bw | policy | mean e2e | accuracy | mean MB | picks |
|---|---|---|---|---|---|---|
| 2 | 10 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 2 | 10 | fixed:kv_full | 74.5 s | 0.78 | 62.9 |  |
| 2 | 10 | fixed:kv_int8 | 50.0 s | 0.84 | 31.9 |  |
| 2 | 10 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 2 | 10 | cost@0.1 | 31.7 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 2 | 10 | cost@0.2 | 31.7 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 2 | 10 | cost@1 | 31.7 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 2 | 10 | jev@top20% | 44.7 s | 0.80 | 1.2 | {'text': 13, 'kv_latent_only': 37} |
| 2 | 10 | random@top20% | 38.0 s | 0.82 | 1.3 | {'text': 10, 'kv_latent_only': 40} |
| 2 | 10 | jev@top40% | 57.6 s | 0.84 | 0.7 | {'text': 28, 'kv_latent_only': 22} |
| 2 | 10 | random@top40% | 45.8 s | 0.82 | 1.0 | {'text': 20, 'kv_latent_only': 30} |
| 2 | 10 | oracle | 30.4 s | 0.94 | 6.5 | {'kv_int8': 2, 'kv_int4': 7, 'kv_topk': 4, 'kv_latent_only': 37} |
| 2 | 25 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 2 | 25 | fixed:kv_full | 44.1 s | 0.78 | 62.9 |  |
| 2 | 25 | fixed:kv_int8 | 34.6 s | 0.84 | 31.9 |  |
| 2 | 25 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 2 | 25 | cost@0.1 | 30.9 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 2 | 25 | cost@0.2 | 30.9 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 2 | 25 | cost@1 | 30.9 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 2 | 25 | jev@top20% | 44.2 s | 0.80 | 1.2 | {'text': 13, 'kv_latent_only': 37} |
| 2 | 25 | random@top20% | 37.3 s | 0.82 | 1.3 | {'text': 10, 'kv_latent_only': 40} |
| 2 | 25 | jev@top40% | 57.3 s | 0.84 | 0.7 | {'text': 28, 'kv_latent_only': 22} |
| 2 | 25 | random@top40% | 45.3 s | 0.82 | 1.0 | {'text': 20, 'kv_latent_only': 30} |
| 2 | 25 | oracle | 26.8 s | 0.94 | 11.5 | {'kv_int8': 6, 'kv_int4': 10, 'kv_topk': 10, 'kv_latent_only': 24} |
| 2 | 50 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 2 | 50 | fixed:kv_full | 34.0 s | 0.78 | 62.9 |  |
| 2 | 50 | fixed:kv_int8 | 29.4 s | 0.84 | 31.9 |  |
| 2 | 50 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 2 | 50 | cost@0.1 | 28.6 s | 0.88 | 15.0 | {'kv_topk': 48, 'kv_latent_only': 2} |
| 2 | 50 | cost@0.2 | 29.2 s | 0.88 | 18.7 | {'kv_int8': 13, 'kv_topk': 35, 'kv_latent_only': 2} |
| 2 | 50 | cost@1 | 27.3 s | 0.68 | 17.2 | {'kv_int4': 49, 'kv_latent_only': 1} |
| 2 | 50 | jev@top20% | 42.9 s | 0.72 | 12.4 | {'text': 13, 'kv_int4': 36, 'kv_latent_only': 1} |
| 2 | 50 | random@top20% | 35.5 s | 0.74 | 13.7 | {'text': 10, 'kv_int4': 39, 'kv_latent_only': 1} |
| 2 | 50 | jev@top40% | 57.1 s | 0.80 | 7.2 | {'text': 28, 'kv_int4': 21, 'kv_latent_only': 1} |
| 2 | 50 | random@top40% | 42.8 s | 0.78 | 10.2 | {'text': 20, 'kv_int4': 29, 'kv_latent_only': 1} |
| 2 | 50 | oracle | 24.4 s | 0.94 | 18.1 | {'kv_full': 1, 'kv_int8': 14, 'kv_int4': 10, 'kv_topk': 12, 'kv_latent_only': 13} |
| 2 | 100 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 2 | 100 | fixed:kv_full | 28.9 s | 0.78 | 62.9 |  |
| 2 | 100 | fixed:kv_int8 | 26.8 s | 0.84 | 31.9 |  |
| 2 | 100 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 2 | 100 | cost@0.1 | 27.5 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 2 | 100 | cost@0.2 | 26.8 s | 0.84 | 31.9 | {'kv_int8': 50} |
| 2 | 100 | cost@1 | 26.8 s | 0.84 | 31.9 | {'kv_int8': 50} |
| 2 | 100 | jev@top20% | 41.2 s | 0.82 | 23.3 | {'text': 13, 'kv_int8': 37} |
| 2 | 100 | random@top20% | 34.9 s | 0.86 | 25.6 | {'text': 10, 'kv_int8': 40} |
| 2 | 100 | jev@top40% | 55.5 s | 0.88 | 13.7 | {'text': 28, 'kv_int8': 22} |
| 2 | 100 | random@top40% | 43.6 s | 0.86 | 19.3 | {'text': 20, 'kv_int8': 30} |
| 2 | 100 | oracle | 22.9 s | 0.94 | 20.1 | {'kv_full': 1, 'kv_int8': 19, 'kv_int4': 9, 'kv_topk': 9, 'kv_latent_only': 12} |
| 2 | 250 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 2 | 250 | fixed:kv_full | 25.9 s | 0.78 | 62.9 |  |
| 2 | 250 | fixed:kv_int8 | 25.3 s | 0.84 | 31.9 |  |
| 2 | 250 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 2 | 250 | cost@0.1 | 26.8 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 2 | 250 | cost@0.2 | 25.9 s | 0.78 | 62.9 | {'kv_full': 50} |
| 2 | 250 | cost@1 | 25.9 s | 0.78 | 62.9 | {'kv_full': 50} |
| 2 | 250 | jev@top20% | 40.8 s | 0.82 | 45.9 | {'text': 13, 'kv_full': 37} |
| 2 | 250 | random@top20% | 34.5 s | 0.82 | 50.3 | {'text': 10, 'kv_full': 40} |
| 2 | 250 | jev@top40% | 55.5 s | 0.88 | 27.0 | {'text': 28, 'kv_full': 22} |
| 2 | 250 | random@top40% | 42.8 s | 0.82 | 38.0 | {'text': 20, 'kv_full': 30} |
| 2 | 250 | oracle | 21.9 s | 0.94 | 22.8 | {'kv_full': 4, 'kv_int8': 16, 'kv_int4': 10, 'kv_topk': 11, 'kv_latent_only': 9} |
| 2 | 500 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 2 | 500 | fixed:kv_full | 24.9 s | 0.78 | 62.9 |  |
| 2 | 500 | fixed:kv_int8 | 24.8 s | 0.84 | 31.9 |  |
| 2 | 500 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 2 | 500 | cost@0.1 | 26.5 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 2 | 500 | cost@0.2 | 24.9 s | 0.78 | 62.9 | {'kv_full': 50} |
| 2 | 500 | cost@1 | 24.9 s | 0.78 | 62.9 | {'kv_full': 50} |
| 2 | 500 | jev@top20% | 40.0 s | 0.82 | 45.9 | {'text': 13, 'kv_full': 37} |
| 2 | 500 | random@top20% | 33.6 s | 0.82 | 50.3 | {'text': 10, 'kv_full': 40} |
| 2 | 500 | jev@top40% | 55.1 s | 0.88 | 27.0 | {'text': 28, 'kv_full': 22} |
| 2 | 500 | random@top40% | 42.2 s | 0.82 | 38.0 | {'text': 20, 'kv_full': 30} |
| 2 | 500 | oracle | 21.5 s | 0.94 | 27.0 | {'kv_full': 9, 'kv_int8': 13, 'kv_int4': 10, 'kv_topk': 10, 'kv_latent_only': 8} |
| 2 | 1000 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 2 | 1000 | fixed:kv_full | 24.3 s | 0.78 | 62.9 |  |
| 2 | 1000 | fixed:kv_int8 | 24.5 s | 0.84 | 31.9 |  |
| 2 | 1000 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 2 | 1000 | cost@0.1 | 26.4 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 2 | 1000 | cost@0.2 | 24.3 s | 0.78 | 62.9 | {'kv_full': 50} |
| 2 | 1000 | cost@1 | 24.3 s | 0.78 | 62.9 | {'kv_full': 50} |
| 2 | 1000 | jev@top20% | 39.7 s | 0.82 | 45.9 | {'text': 13, 'kv_full': 37} |
| 2 | 1000 | random@top20% | 33.2 s | 0.82 | 50.3 | {'text': 10, 'kv_full': 40} |
| 2 | 1000 | jev@top40% | 54.9 s | 0.88 | 27.0 | {'text': 28, 'kv_full': 22} |
| 2 | 1000 | random@top40% | 41.9 s | 0.82 | 38.0 | {'text': 20, 'kv_full': 30} |
| 2 | 1000 | oracle | 21.2 s | 0.94 | 29.6 | {'kv_full': 12, 'kv_int8': 13, 'kv_int4': 9, 'kv_topk': 8, 'kv_latent_only': 8} |
| 2 | 2500 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 2 | 2500 | fixed:kv_full | 24.0 s | 0.78 | 62.9 |  |
| 2 | 2500 | fixed:kv_int8 | 24.4 s | 0.84 | 31.9 |  |
| 2 | 2500 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 2 | 2500 | cost@0.1 | 26.3 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 2 | 2500 | cost@0.2 | 24.0 s | 0.78 | 62.9 | {'kv_full': 50} |
| 2 | 2500 | cost@1 | 24.0 s | 0.78 | 62.9 | {'kv_full': 50} |
| 2 | 2500 | jev@top20% | 39.5 s | 0.82 | 45.9 | {'text': 13, 'kv_full': 37} |
| 2 | 2500 | random@top20% | 33.0 s | 0.82 | 50.3 | {'text': 10, 'kv_full': 40} |
| 2 | 2500 | jev@top40% | 54.7 s | 0.88 | 27.0 | {'text': 28, 'kv_full': 22} |
| 2 | 2500 | random@top40% | 41.7 s | 0.82 | 38.0 | {'text': 20, 'kv_full': 30} |
| 2 | 2500 | oracle | 21.1 s | 0.94 | 30.2 | {'kv_full': 13, 'kv_int8': 12, 'kv_int4': 9, 'kv_topk': 8, 'kv_latent_only': 8} |
| 50 | 10 | fixed:text | 71.9 s | 0.86 | 0.0 |  |
| 50 | 10 | fixed:kv_full | 74.5 s | 0.78 | 62.9 |  |
| 50 | 10 | fixed:kv_int8 | 50.0 s | 0.84 | 31.9 |  |
| 50 | 10 | cost@0 | 71.9 s | 0.86 | 0.0 | {'text': 50} |
| 50 | 10 | cost@0.1 | 31.8 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 50 | 10 | cost@0.2 | 31.8 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 50 | 10 | cost@1 | 31.8 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 50 | 10 | jev@top20% | 44.8 s | 0.80 | 1.2 | {'text': 13, 'kv_latent_only': 37} |
| 50 | 10 | random@top20% | 38.0 s | 0.82 | 1.3 | {'text': 10, 'kv_latent_only': 40} |
| 50 | 10 | jev@top40% | 57.6 s | 0.84 | 0.7 | {'text': 28, 'kv_latent_only': 22} |
| 50 | 10 | random@top40% | 45.9 s | 0.82 | 1.0 | {'text': 20, 'kv_latent_only': 30} |
| 50 | 10 | oracle | 30.5 s | 0.94 | 6.5 | {'kv_int8': 2, 'kv_int4': 7, 'kv_topk': 4, 'kv_latent_only': 37} |
| 50 | 25 | fixed:text | 71.9 s | 0.86 | 0.0 |  |
| 50 | 25 | fixed:kv_full | 44.1 s | 0.78 | 62.9 |  |
| 50 | 25 | fixed:kv_int8 | 34.6 s | 0.84 | 31.9 |  |
| 50 | 25 | cost@0 | 71.9 s | 0.86 | 0.0 | {'text': 50} |
| 50 | 25 | cost@0.1 | 31.0 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 50 | 25 | cost@0.2 | 31.0 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 50 | 25 | cost@1 | 31.0 s | 0.82 | 1.6 | {'kv_latent_only': 50} |
| 50 | 25 | jev@top20% | 44.2 s | 0.80 | 1.2 | {'text': 13, 'kv_latent_only': 37} |
| 50 | 25 | random@top20% | 37.4 s | 0.82 | 1.3 | {'text': 10, 'kv_latent_only': 40} |
| 50 | 25 | jev@top40% | 57.3 s | 0.84 | 0.7 | {'text': 28, 'kv_latent_only': 22} |
| 50 | 25 | random@top40% | 45.4 s | 0.82 | 1.0 | {'text': 20, 'kv_latent_only': 30} |
| 50 | 25 | oracle | 26.9 s | 0.94 | 11.5 | {'kv_int8': 6, 'kv_int4': 10, 'kv_topk': 10, 'kv_latent_only': 24} |
| 50 | 50 | fixed:text | 71.9 s | 0.86 | 0.0 |  |
| 50 | 50 | fixed:kv_full | 34.0 s | 0.78 | 62.9 |  |
| 50 | 50 | fixed:kv_int8 | 29.5 s | 0.84 | 31.9 |  |
| 50 | 50 | cost@0 | 71.9 s | 0.86 | 0.0 | {'text': 50} |
| 50 | 50 | cost@0.1 | 28.7 s | 0.88 | 15.0 | {'kv_topk': 48, 'kv_latent_only': 2} |
| 50 | 50 | cost@0.2 | 29.2 s | 0.88 | 18.7 | {'kv_int8': 13, 'kv_topk': 35, 'kv_latent_only': 2} |
| 50 | 50 | cost@1 | 27.3 s | 0.68 | 17.2 | {'kv_int4': 49, 'kv_latent_only': 1} |
| 50 | 50 | jev@top20% | 42.9 s | 0.72 | 12.4 | {'text': 13, 'kv_int4': 36, 'kv_latent_only': 1} |
| 50 | 50 | random@top20% | 35.5 s | 0.74 | 13.7 | {'text': 10, 'kv_int4': 39, 'kv_latent_only': 1} |
| 50 | 50 | jev@top40% | 57.2 s | 0.80 | 7.2 | {'text': 28, 'kv_int4': 21, 'kv_latent_only': 1} |
| 50 | 50 | random@top40% | 42.8 s | 0.78 | 10.2 | {'text': 20, 'kv_int4': 29, 'kv_latent_only': 1} |
| 50 | 50 | oracle | 24.5 s | 0.94 | 18.1 | {'kv_full': 1, 'kv_int8': 14, 'kv_int4': 10, 'kv_topk': 12, 'kv_latent_only': 13} |
| 50 | 100 | fixed:text | 71.9 s | 0.86 | 0.0 |  |
| 50 | 100 | fixed:kv_full | 29.0 s | 0.78 | 62.9 |  |
| 50 | 100 | fixed:kv_int8 | 26.9 s | 0.84 | 31.9 |  |
| 50 | 100 | cost@0 | 71.9 s | 0.86 | 0.0 | {'text': 50} |
| 50 | 100 | cost@0.1 | 27.6 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 50 | 100 | cost@0.2 | 26.9 s | 0.84 | 31.9 | {'kv_int8': 50} |
| 50 | 100 | cost@1 | 26.9 s | 0.84 | 31.9 | {'kv_int8': 50} |
| 50 | 100 | jev@top20% | 41.2 s | 0.82 | 23.3 | {'text': 13, 'kv_int8': 37} |
| 50 | 100 | random@top20% | 35.0 s | 0.86 | 25.6 | {'text': 10, 'kv_int8': 40} |
| 50 | 100 | jev@top40% | 55.5 s | 0.88 | 13.7 | {'text': 28, 'kv_int8': 22} |
| 50 | 100 | random@top40% | 43.7 s | 0.86 | 19.3 | {'text': 20, 'kv_int8': 30} |
| 50 | 100 | oracle | 22.9 s | 0.94 | 20.1 | {'kv_full': 1, 'kv_int8': 19, 'kv_int4': 9, 'kv_topk': 9, 'kv_latent_only': 12} |
| 50 | 250 | fixed:text | 71.9 s | 0.86 | 0.0 |  |
| 50 | 250 | fixed:kv_full | 25.9 s | 0.78 | 62.9 |  |
| 50 | 250 | fixed:kv_int8 | 25.3 s | 0.84 | 31.9 |  |
| 50 | 250 | cost@0 | 71.9 s | 0.86 | 0.0 | {'text': 50} |
| 50 | 250 | cost@0.1 | 26.8 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 50 | 250 | cost@0.2 | 25.9 s | 0.78 | 62.9 | {'kv_full': 50} |
| 50 | 250 | cost@1 | 25.9 s | 0.78 | 62.9 | {'kv_full': 50} |
| 50 | 250 | jev@top20% | 40.8 s | 0.82 | 45.9 | {'text': 13, 'kv_full': 37} |
| 50 | 250 | random@top20% | 34.5 s | 0.82 | 50.3 | {'text': 10, 'kv_full': 40} |
| 50 | 250 | jev@top40% | 55.6 s | 0.88 | 27.0 | {'text': 28, 'kv_full': 22} |
| 50 | 250 | random@top40% | 42.8 s | 0.82 | 38.0 | {'text': 20, 'kv_full': 30} |
| 50 | 250 | oracle | 21.9 s | 0.94 | 22.8 | {'kv_full': 4, 'kv_int8': 16, 'kv_int4': 10, 'kv_topk': 11, 'kv_latent_only': 9} |
| 50 | 500 | fixed:text | 71.9 s | 0.86 | 0.0 |  |
| 50 | 500 | fixed:kv_full | 25.0 s | 0.78 | 62.9 |  |
| 50 | 500 | fixed:kv_int8 | 24.9 s | 0.84 | 31.9 |  |
| 50 | 500 | cost@0 | 71.9 s | 0.86 | 0.0 | {'text': 50} |
| 50 | 500 | cost@0.1 | 26.6 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 50 | 500 | cost@0.2 | 25.0 s | 0.78 | 62.9 | {'kv_full': 50} |
| 50 | 500 | cost@1 | 25.0 s | 0.78 | 62.9 | {'kv_full': 50} |
| 50 | 500 | jev@top20% | 40.2 s | 0.82 | 45.9 | {'text': 13, 'kv_full': 37} |
| 50 | 500 | random@top20% | 33.8 s | 0.82 | 50.3 | {'text': 10, 'kv_full': 40} |
| 50 | 500 | jev@top40% | 55.2 s | 0.88 | 27.0 | {'text': 28, 'kv_full': 22} |
| 50 | 500 | random@top40% | 42.3 s | 0.82 | 38.0 | {'text': 20, 'kv_full': 30} |
| 50 | 500 | oracle | 21.6 s | 0.94 | 25.0 | {'kv_full': 7, 'kv_int8': 14, 'kv_int4': 10, 'kv_topk': 10, 'kv_latent_only': 9} |
| 50 | 1000 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 50 | 1000 | fixed:kv_full | 25.0 s | 0.78 | 62.9 |  |
| 50 | 1000 | fixed:kv_int8 | 24.9 s | 0.84 | 31.9 |  |
| 50 | 1000 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 50 | 1000 | cost@0.1 | 26.6 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 50 | 1000 | cost@0.2 | 25.0 s | 0.78 | 62.9 | {'kv_full': 50} |
| 50 | 1000 | cost@1 | 25.0 s | 0.78 | 62.9 | {'kv_full': 50} |
| 50 | 1000 | jev@top20% | 40.1 s | 0.82 | 45.9 | {'text': 13, 'kv_full': 37} |
| 50 | 1000 | random@top20% | 33.8 s | 0.82 | 50.3 | {'text': 10, 'kv_full': 40} |
| 50 | 1000 | jev@top40% | 55.2 s | 0.88 | 27.0 | {'text': 28, 'kv_full': 22} |
| 50 | 1000 | random@top40% | 42.3 s | 0.82 | 38.0 | {'text': 20, 'kv_full': 30} |
| 50 | 1000 | oracle | 21.5 s | 0.94 | 26.3 | {'kv_full': 8, 'kv_int8': 14, 'kv_int4': 10, 'kv_topk': 10, 'kv_latent_only': 8} |
| 50 | 2500 | fixed:text | 71.8 s | 0.86 | 0.0 |  |
| 50 | 2500 | fixed:kv_full | 24.9 s | 0.78 | 62.9 |  |
| 50 | 2500 | fixed:kv_int8 | 24.8 s | 0.84 | 31.9 |  |
| 50 | 2500 | cost@0 | 71.8 s | 0.86 | 0.0 | {'text': 50} |
| 50 | 2500 | cost@0.1 | 26.5 s | 0.88 | 15.8 | {'kv_topk': 50} |
| 50 | 2500 | cost@0.2 | 24.9 s | 0.78 | 62.9 | {'kv_full': 50} |
| 50 | 2500 | cost@1 | 24.9 s | 0.78 | 62.9 | {'kv_full': 50} |
| 50 | 2500 | jev@top20% | 40.1 s | 0.82 | 45.9 | {'text': 13, 'kv_full': 37} |
| 50 | 2500 | random@top20% | 33.7 s | 0.82 | 50.3 | {'text': 10, 'kv_full': 40} |
| 50 | 2500 | jev@top40% | 55.1 s | 0.88 | 27.0 | {'text': 28, 'kv_full': 22} |
| 50 | 2500 | random@top40% | 42.2 s | 0.82 | 38.0 | {'text': 20, 'kv_full': 30} |
| 50 | 2500 | oracle | 21.5 s | 0.94 | 27.0 | {'kv_full': 9, 'kv_int8': 13, 'kv_int4': 10, 'kv_topk': 10, 'kv_latent_only': 8} |

## Validation: measured e2e vs compute-pass + link model

| fmt | bw | n | measured mean | predicted mean | error | measured xfer | predicted xfer |
|---|---|---|---|---|---|---|---|
| kv_full | 25 | 10 | 44.6 s | 44.8 s | +0% | 20.64 s | 20.64 s |
| kv_full | 1000 | 10 | 24.6 s | 24.7 s | +1% | 0.57 s | 0.56 s |
| kv_int8 | 25 | 10 | 37.4 s | 37.6 s | +1% | 10.48 s | 10.48 s |
| kv_int8 | 1000 | 10 | 27.1 s | 27.4 s | +1% | 0.28 s | 0.29 s |
| text | 25 | 10 | 74.7 s | 73.5 s | -2% | 0.00 s | 0.00 s |
| text | 1000 | 10 | 74.0 s | 73.5 s | -1% | 0.00 s | 0.00 s |

## Accuracy audit: answers without \boxed{}

Without \boxed{} the grader takes the last number in the answer.

| format | acc | boxed | acc among boxed | acc among unboxed | unboxed in Critic template |
|---|---|---|---|---|---|
| text | 0.89 | 1.00 | 0.89 | - | 0/0 |
| kv_full | 0.78 | 0.59 | 0.84 | 0.68 | 39/41 |
| kv_int8 | 0.81 | 0.66 | 0.88 | 0.68 | 30/34 |
| kv_int4 | 0.65 | 0.28 | 0.89 | 0.55 | 69/71 |
| kv_topk | 0.88 | 0.96 | 0.92 | 0.00 | 0/4 |
| kv_latent_only | 0.85 | 0.90 | 0.94 | 0.00 | 0/10 |

## Send state vs recompute, per context length (256-16384 tokens, medians)

Receiver either re-prefills n tokens of text or loads their KV cache: numerically equivalent state (test_kv_of_text: ~3e-5 relative KV difference in fp32; identical answers on its 2-question, 64-token check). Break-even = goodput above which sending KV is faster, 8 (B - 4n) / (P - F) for a floor F spent outside the link. Ceilings: testbed max single-stream goodput (RTT 2 ms) 3.3 Gbps.

| tokens | KV fp16 | re-prefill P | codec E+D | PCIe copies | int8 KV | int8 E+D | int8 error | break-even: codec | pinned | zero-copy | int8 | receiver 2x slower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 29 MB | 43 ms | 34 ms | 9 ms | 15 MB | 54 ms | 0.0127 | 26.8 Gbps | 7.0 Gbps | 5.5 Gbps | never | 4.6 Gbps |
| 512 | 59 MB | 78 ms | 147 ms | 18 ms | 30 MB | 97 ms | 0.0130 | never | 7.9 Gbps | 6.1 Gbps | never | 58.8 Gbps |
| 1024 | 117 MB | 160 ms | 293 ms | 37 ms | 60 MB | 262 ms | 0.0133 | never | 7.6 Gbps | 5.9 Gbps | never | 34.3 Gbps |
| 2048 | 235 MB | 338 ms | 580 ms | 73 ms | 119 MB | 522 ms | 0.0134 | never | 7.1 Gbps | 5.6 Gbps | never | 19.6 Gbps |
| 4096 | 470 MB | 751 ms | 1161 ms | 146 ms | 239 MB | 1035 ms | 0.0137 | never | 6.2 Gbps | 5.0 Gbps | never | 11.1 Gbps |
| 8192 | 940 MB | 1790 ms | 2336 ms | 292 ms | 477 MB | 2079 ms | 0.0137 | never | 5.0 Gbps | 4.2 Gbps | never | 6.0 Gbps |
| 16384 | 1879 MB | 5036 ms | 4682 ms | 584 ms | 954 MB | 4176 ms | 0.0137 | 42.4 Gbps | 3.4 Gbps | 3.0 Gbps | 8.9 Gbps | 2.8 Gbps |

Where sending KV wins (break-even at or below a ceiling), out of 7 context lengths:

| path | 3.3 Gbps ceiling |
|---|---|
| fp16 KV via host memory (measured codec) | none |
| fp16 KV, pinned PCIe copies only | none |
| fp16 KV, zero-copy bound | n >= 16384 (1/7) |
| int8 KV quantized on GPU (timing only) | none |

Cost model for a controller (least squares over the medians; n in tokens, k = 1000 tokens): re-prefill(n) = 15.0 ms + 131.2 ms/k * n + 10.689 ms/k^2 * n^2; codec(n) = -12.1 ms + 286.6 ms/k * n; KV = 114.7 KB/token fp16, 58.2 KB/token int8.

Across 2 hosts (ip-172-31-90-38, ip-172-31-90-60), per-host re-prefill medians are within 1.2% of the pooled median at every context length.

## Measured hand-offs across machines (medians)

text = token ids over TCP + receiver re-prefill; kv = encode + transfer + decode, a -> b on the netem-shaped link. Predicted = local bench medians + bwpass link model, the composition behind the break-even figure.

| link | tokens | text measured | text predicted | kv measured | kv predicted | kv transfer | faster |
|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 256 | 45 ms | 47 ms | 132 ms | 108 ms | 68 ms | text |
| unshaped, RTT 2 ms | 1024 | 164 ms | 164 ms | 677 ms | 579 ms | 276 ms | text |
| unshaped, RTT 2 ms | 4096 | 757 ms | 755 ms | 2746 ms | 2293 ms | 1106 ms | text |
| unshaped, RTT 2 ms | 16384 | 5075 ms | 5040 ms | 12215 ms | 9198 ms | 4406 ms | text |
| 1000 Mbps, RTT 2 ms | 256 | 45 ms | 44 ms | 339 ms | 294 ms | 259 ms | text |
| 1000 Mbps, RTT 2 ms | 1024 | 163 ms | 161 ms | 1431 ms | 1329 ms | 1033 ms | text |
| 1000 Mbps, RTT 2 ms | 4096 | 760 ms | 752 ms | 5767 ms | 5303 ms | 4128 ms | text |
| 1000 Mbps, RTT 2 ms | 16384 | 5089 ms | 5038 ms | 24416 ms | 21245 ms | 16528 ms | text |
