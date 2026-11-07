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

## Send state vs recompute, per context length (256-16384 tokens, medians, Qwen3-1.7B)

Receiver either re-prefills n tokens of text or loads their KV cache: numerically equivalent state (test_kv_of_text: ~3e-5 relative KV difference in fp32; identical answers on its 2-question, 64-token check). Break-even = goodput above which sending KV is faster, 8 (B - 4n) / (P - F) for a floor F spent outside the link; [brackets] = 90% bootstrap interval over reps and hosts (1000 resamples). Ceilings: agents' transport, 1 TCP stream (bwpass, RTT 2 ms) 3.3 Gbps; iperf3, 1 TCP stream (unshaped link) 4.9 Gbps; low-copy KV over 8 TCP streams (measured, unshaped) 20.6 Gbps.

| tokens | KV fp16 | re-prefill P | codec E+D | low-copy E+D | PCIe copies | int8 KV | int8 E+D | int8 error | break-even: codec | low-copy | pinned | zero-copy | int8 | receiver 2x slower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 29 MB | 47 ms | 42 ms | 10 ms | 9 ms | 15 MB | 28 ms | 0.0127 | 46.6 Gbps [13.3-inf] | 6.4 Gbps [5.8-7.2] | 6.3 Gbps | 5.0 Gbps [4.6-5.5] | 6.3 Gbps | 4.6 Gbps |
| 512 | 59 MB | 78 ms | 81 ms | 19 ms | 18 ms | 30 MB | 63 ms | 0.0130 | never | 8.0 Gbps [8.0-8.1] | 7.9 Gbps | 6.0 Gbps [6.0-6.1] | 15.9 Gbps | 6.3 Gbps |
| 1024 | 117 MB | 160 ms | 297 ms | 38 ms | 37 ms | 60 MB | 247 ms | 0.0133 | never | 7.7 Gbps [7.7-7.8] | 7.6 Gbps | 5.9 Gbps [5.9-5.9] | never | 42.1 Gbps |
| 2048 | 235 MB | 335 ms | 590 ms | 76 ms | 73 ms | 119 MB | 529 ms | 0.0134 | never | 7.3 Gbps [7.2-7.3] | 7.2 Gbps | 5.6 Gbps [5.6-5.6] | never | 23.6 Gbps |
| 4096 | 470 MB | 743 ms | 1183 ms | 152 ms | 146 ms | 239 MB | 1050 ms | 0.0137 | never | 6.4 Gbps [6.3-6.4] | 6.3 Gbps | 5.1 Gbps [5.0-5.1] | never | 12.4 Gbps |
| 8192 | 940 MB | 1785 ms | 2379 ms | 304 ms | 292 ms | 477 MB | 2110 ms | 0.0137 | never | 5.1 Gbps [5.0-5.1] | 5.0 Gbps | 4.2 Gbps [4.2-4.2] | never | 6.3 Gbps |
| 16384 | 1879 MB | 5069 ms | 4777 ms | 608 ms | 579 ms | 954 MB | 4268 ms | 0.0137 | 51.5 Gbps [47.5-86.5] | 3.4 Gbps [3.4-3.4] | 3.3 Gbps | 3.0 Gbps [3.0-3.0] | 9.5 Gbps | 2.8 Gbps |

Qwen3-4B, same method (the agents run Qwen3-1.7B):

| tokens | KV fp16 | re-prefill P | codec E+D | low-copy E+D | break-even: codec | low-copy | zero-copy |
|---|---|---|---|---|---|---|---|
| 256 | 38 MB | 96 ms | 67 ms | 13 ms | 10.4 Gbps [7.5-inf] | 3.6 Gbps [3.6-3.7] | 3.2 Gbps [3.1-3.2] |
| 512 | 75 MB | 183 ms | 194 ms | 25 ms | never | 3.8 Gbps [3.8-3.8] | 3.3 Gbps [3.3-3.3] |
| 1024 | 151 MB | 368 ms | 385 ms | 49 ms | never | 3.8 Gbps [3.8-3.8] | 3.3 Gbps [3.3-3.3] |
| 2048 | 302 MB | 775 ms | 772 ms | 97 ms | 837.9 Gbps [207.7-inf] | 3.6 Gbps [3.5-3.6] | 3.1 Gbps [3.1-3.1] |
| 4096 | 604 MB | 1779 ms | 1532 ms | 194 ms | 19.6 Gbps [18.3-20.4] | 3.0 Gbps [3.0-3.1] | 2.7 Gbps [2.7-2.7] |
| 8192 | 1208 MB | 4483 ms | 3075 ms | 390 ms | 6.9 Gbps [6.6-7.2] | 2.4 Gbps [2.3-2.4] | 2.2 Gbps [2.1-2.2] |

Where sending KV wins (break-even at or below a ceiling), out of the context lengths measured per model:

| path | 3.3 Gbps ceiling | 4.9 Gbps ceiling | 20.6 Gbps ceiling |
|---|---|---|---|
| Qwen3-1.7B: fp16 KV, agents' codec (measured) | none | none | none |
| Qwen3-1.7B: fp16 KV, low-copy path (measured) | none | n >= 16384 (1/7) | n >= 256 (7/7) |
| Qwen3-1.7B: fp16 KV, pinned PCIe copies only | none | n >= 16384 (1/7) | n >= 256 (7/7) |
| Qwen3-1.7B: fp16 KV, zero-copy bound | n >= 16384 (1/7) | n >= 8192 (2/7) | n >= 256 (7/7) |
| Qwen3-1.7B: int8 KV quantized on GPU (timing only) | none | none | n >= 256 (3/7) |
| Qwen3-4B: fp16 KV, low-copy path (measured) | n >= 4096 (2/6) | n >= 256 (6/6) | n >= 256 (6/6) |
| Qwen3-4B: fp16 KV, zero-copy bound | n >= 256 (6/6) | n >= 256 (6/6) | n >= 256 (6/6) |

Cost model for a controller (least squares over the medians; n in tokens, k = 1000 tokens):

- Qwen3-1.7B: re-prefill(n) = 18.4 ms + 127.1 ms/k * n + 11.044 ms/k^2 * n^2; codec(n) = -28.2 ms + 293.6 ms/k * n; low-copy(n) = 0.1 ms + 37.1 ms/k * n; KV = 114.7 KB/token fp16, 58.2 KB/token int8
- Qwen3-4B: re-prefill(n) = 13.7 ms + 315.5 ms/k * n + 28.093 ms/k^2 * n^2; codec(n) = -8.4 ms + 376.6 ms/k * n; low-copy(n) = -0.2 ms + 47.6 ms/k * n; KV = 147.5 KB/token fp16, 74.9 KB/token int8

Across 2 hosts (ip-172-31-90-38, ip-172-31-90-60), per-host re-prefill medians are within 8.7% of the pooled median at every context length.

iperf3 a -> b, on the same netem setting as the hand-offs: iperf_run2_bw0_P1 4.92 Gbps (1 stream); iperf_run2_bw0_P8 22.12 Gbps (8 streams); iperf_run2_bw1000_P1 0.98 Gbps (1 stream); iperf_run2_bw1000_P8 0.34 Gbps (8 streams).

## Where the codec's time goes (medians)

The agents' kv_full path step by step (encode: stack, GPU -> pageable host, tensor -> bytes; decode: bytes -> bytearray, pageable host -> GPU, cache rebuild; the transport's receive join adds one more copy, inside t_xfer), against the low-copy path (kvnet.fastkv: per-layer copies into one pinned buffer, and back) and bare pinned PCIe copies of the stacked cache.

| tokens | stack on GPU | GPU -> host | -> bytes | -> bytearray | host -> GPU | rebuild cache | steps total | codec E+D | low-copy E+D | PCIe copies |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 1 ms | 14 ms | 14 ms | 5 ms | 6 ms | 2 ms | 42 ms | 42 ms | 10 ms | 9 ms |
| 512 | 1 ms | 12 ms | 44 ms | 11 ms | 13 ms | 2 ms | 82 ms | 81 ms | 19 ms | 18 ms |
| 1024 | 2 ms | 90 ms | 87 ms | 87 ms | 25 ms | 2 ms | 293 ms | 297 ms | 38 ms | 37 ms |
| 2048 | 4 ms | 180 ms | 173 ms | 172 ms | 50 ms | 3 ms | 582 ms | 590 ms | 76 ms | 73 ms |
| 4096 | 8 ms | 361 ms | 347 ms | 345 ms | 100 ms | 6 ms | 1166 ms | 1183 ms | 152 ms | 146 ms |
| 8192 | 16 ms | 722 ms | 696 ms | 694 ms | 198 ms | 12 ms | 2338 ms | 2379 ms | 304 ms | 292 ms |
| 16384 | 31 ms | 1446 ms | 1397 ms | 1392 ms | 396 ms | 24 ms | 4687 ms | 4777 ms | 608 ms | 579 ms |

## Measured hand-offs across machines (medians)

text = token ids over TCP + receiver re-prefill; kv = the agents' codec (encode + transfer + decode); low-copy = kvnet.fastkv pack + one stream + unpack; striped = the same over 8 streams. a -> b on the netem-shaped link. Predicted: text and kv = local bench medians + bwpass link model (the agents' transport); low-copy and striped = local pack + unpack + bwpass latency term + bytes / iperf3 goodput on that link (1 stream; striped on the unshaped link: 8 streams; striped on a shaped link: 1 stream, as netem's rate caps the aggregate). [brackets] = 90% bootstrap interval of the measured median over reps (1000 resamples; with 3 reps it is close to their range).

| link | tokens | text measured | text predicted | kv measured | kv predicted | low-copy measured | low-copy predicted | striped measured | striped predicted | striped goodput | fastest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 256 | 45 ms [45-45] | 50 ms | 144 ms [144-145] | 116 ms | 59 ms [59-59] | 62 ms | 25 ms [24-26] | 24 ms | 15.6 Gbps | KV, low-copy, striped |
| unshaped, RTT 2 ms | 1024 | 163 ms [162-163] | 164 ms | 570 ms [569-571] | 583 ms | 229 ms [229-231] | 233 ms | 87 ms [86-90] | 85 ms | 19.3 Gbps | KV, low-copy, striped |
| unshaped, RTT 2 ms | 4096 | 748 ms [748-756] | 747 ms | 2278 ms [2274-2278] | 2314 ms | 912 ms [912-912] | 920 ms | 323 ms [321-355] | 326 ms | 21.9 Gbps | KV, low-copy, striped |
| unshaped, RTT 2 ms | 16384 | 5042 ms [5018-5046] | 5073 ms | 9126 ms [9097-9132] | 9293 ms | 3646 ms [3646-3646] | 3670 ms | 1338 ms [1271-1399] | 1291 ms | 20.6 Gbps | KV, low-copy, striped |
| 1000 Mbps, RTT 2 ms | 256 | 45 ms [45-45] | 48 ms | 335 ms [335-336] | 301 ms | 249 ms [249-249] | 250 ms | 249 ms [249-249] | 250 ms | 1.0 Gbps | text, receiver re-prefills |
| 1000 Mbps, RTT 2 ms | 1024 | 162 ms [162-164] | 161 ms | 1330 ms [1329-1330] | 1333 ms | 987 ms [987-987] | 994 ms | 988 ms [987-988] | 994 ms | 1.0 Gbps | text, receiver re-prefills |
| 1000 Mbps, RTT 2 ms | 4096 | 747 ms [747-747] | 744 ms | 5302 ms [5297-5304] | 5324 ms | 3940 ms [3940-3940] | 3972 ms | 3940 ms [3940-3940] | 3972 ms | 1.0 Gbps | text, receiver re-prefills |
| 1000 Mbps, RTT 2 ms | 16384 | 5011 ms [5008-5046] | 5071 ms | 21245 ms [21231-21247] | 21340 ms | 15756 ms [15756-15756] | 15885 ms | 15754 ms [15754-15754] | 15885 ms | 1.0 Gbps | text, receiver re-prefills |

Prediction error |predicted - measured| / measured, worst over links at 1k-16k tokens: text 1%, agents' codec 2%, low-copy 2%, striped 4%.

iperf3 with 8 streams on the 1000 Mbps, RTT 2 ms link measured 0.34 Gbps, below its 1-stream 0.98 Gbps; the striped hand-offs reached 0.99 Gbps there: treated as anomalous and not used.

## Per-message choice over context lengths (replay on the measured hand-offs)

Mean measured hand-off time per message over a mix of context lengths. Fixed = every message one way; per-message = for each message the path with the lowest predicted time at its length (local floors + link models, as in the table above); oracle = the lowest measured time. Mixes: uniform 256/1k/4k/16k; mostly short + long tail (35% 1k, 35% 4k, 30% 16k).

| link | paths | mix | always text | always codec KV | always low-copy KV | always striped KV | per-message | oracle | per-message vs best fixed | per-message picks |
|---|---|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1 stream | uniform 256/1k/4k/16k | 1.50 s | 3.03 s | 1.21 s | - | 1.15 s | 1.15 s | -5% vs low-copy KV | 256, 1k, 4k: text; 16k: low-copy KV |
| unshaped, RTT 2 ms | 1 stream | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.83 s | 3.73 s | 1.49 s | - | 1.41 s | 1.41 s | -5% vs low-copy KV | 1k, 4k: text; 16k: low-copy KV |
| unshaped, RTT 2 ms | with striping | uniform 256/1k/4k/16k | 1.50 s | 3.03 s | 1.21 s | 0.44 s | 0.44 s | 0.44 s | = striped KV | 256, 1k, 4k, 16k: striped KV |
| unshaped, RTT 2 ms | with striping | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.83 s | 3.73 s | 1.49 s | 0.55 s | 0.55 s | 0.55 s | = striped KV | 1k, 4k, 16k: striped KV |
| 1000 Mbps, RTT 2 ms | 1 stream | uniform 256/1k/4k/16k | 1.49 s | 7.05 s | 5.23 s | - | 1.49 s | 1.49 s | = text | 256, 1k, 4k, 16k: text |
| 1000 Mbps, RTT 2 ms | 1 stream | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.82 s | 8.69 s | 6.45 s | - | 1.82 s | 1.82 s | = text | 1k, 4k, 16k: text |
| 1000 Mbps, RTT 2 ms | with striping | uniform 256/1k/4k/16k | 1.49 s | 7.05 s | 5.23 s | 5.23 s | 1.49 s | 1.49 s | = text | 256, 1k, 4k, 16k: text |
| 1000 Mbps, RTT 2 ms | with striping | mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1.82 s | 8.69 s | 6.45 s | 6.45 s | 1.82 s | 1.82 s | = text | 1k, 4k, 16k: text |

- unshaped, RTT 2 ms, 1 stream, uniform 256/1k/4k/16k: per-message beats the best fixed path (low-copy KV) by 5%.
- unshaped, RTT 2 ms, 1 stream, mostly short + long tail: per-message beats the best fixed path (low-copy KV) by 5%.
- unshaped, RTT 2 ms, with striping, uniform 256/1k/4k/16k: one path (striped KV) wins at every length, so per-message equals it.
- unshaped, RTT 2 ms, with striping, mostly short + long tail: one path (striped KV) wins at every length, so per-message equals it.
- 1000 Mbps, RTT 2 ms, 1 stream, uniform 256/1k/4k/16k: one path (text) wins at every length, so per-message equals it.
- 1000 Mbps, RTT 2 ms, 1 stream, mostly short + long tail: one path (text) wins at every length, so per-message equals it.
- 1000 Mbps, RTT 2 ms, with striping, uniform 256/1k/4k/16k: one path (text) wins at every length, so per-message equals it.
- 1000 Mbps, RTT 2 ms, with striping, mostly short + long tail: one path (text) wins at every length, so per-message equals it.

## Per-message choice vs fixed paths across link goodput (modeled, fig8)

text = re-prefill + latency; low-copy KV = pack + unpack + latency + bytes / goodput; per-message = the faster per length. Local bench medians; mean hand-off time per message.

| mix | goodput | always text | always low-copy KV | per-message | per-message vs best fixed |
|---|---|---|---|---|---|
| uniform 256/1k/4k/16k | 1 Gbps | 1.51 s | 5.20 s | 1.51 s | +0% |
| uniform 256/1k/4k/16k | 2 Gbps | 1.51 s | 2.70 s | 1.51 s | +0% |
| uniform 256/1k/4k/16k | 5 Gbps | 1.51 s | 1.20 s | 1.14 s | -5% |
| uniform 256/1k/4k/16k | 10 Gbps | 1.51 s | 0.71 s | 0.71 s | +0% |
| uniform 256/1k/4k/16k | 25 Gbps | 1.51 s | 0.41 s | 0.41 s | +0% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 1 Gbps | 1.84 s | 6.41 s | 1.84 s | +0% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 2 Gbps | 1.84 s | 3.33 s | 1.84 s | +0% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 5 Gbps | 1.84 s | 1.48 s | 1.40 s | -5% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 10 Gbps | 1.84 s | 0.87 s | 0.87 s | +0% |
| mostly short + long tail (35% 1k, 35% 4k, 30% 16k) | 25 Gbps | 1.84 s | 0.50 s | 0.50 s | +0% |

uniform 256/1k/4k/16k: per-message beats both fixed paths by more than 1% only at 3.5-6.0 Gbps, by at most 9% (at 3.8 Gbps).

mostly short + long tail: per-message beats both fixed paths by more than 1% only at 3.5-6.3 Gbps, by at most 9% (at 4.0 Gbps).

## Receiver under load (prefill-loop: kvnet.gpu_load on the same GPU, medians)

unloaded -> loaded (ratio). Break-even = goodput above which sending KV beats re-prefill; [2x model] = the break-even if re-prefill were simply twice as slow, as the earlier modeled column assumed.

| tokens | re-prefill | low-copy floor | codec floor | break-even, low-copy | break-even, zero-copy |
|---|---|---|---|---|---|
| 1024 | 160 ms -> 308 ms (1.93x) | 38 ms -> 39 ms (1.03x) | 297 ms -> 303 ms (1.02x) | 7.7 Gbps -> 3.5 Gbps [2x model 3.3 Gbps] | 5.9 Gbps -> 3.1 Gbps [2x model 2.9 Gbps] |
| 4096 | 743 ms -> 1386 ms (1.87x) | 152 ms -> 161 ms (1.06x) | 1183 ms -> 1201 ms (1.02x) | 6.4 Gbps -> 3.1 Gbps [2x model 2.8 Gbps] | 5.1 Gbps -> 2.7 Gbps [2x model 2.5 Gbps] |

Stressor on ip-172-31-90-38: 0.17 requests/s (372 tokens/s) during the loaded bench, 0.18 requests/s before it.

Stressor on ip-172-31-90-60: 0.17 requests/s (374 tokens/s) during the loaded bench, 0.18 requests/s before it.

Under this load re-prefill slowed 1.87-1.93x and the low-copy floor 1.03-1.06x; the low-copy break-even fell at 2 of 2 lengths (loaded / unloaded 0.45-0.48x), so load moves the break-even toward sending KV.

## Network share of end-to-end time (compute pass + bwpass link model, RTT 2 ms)

Transport = encode + transfer + decode, mean per question; share = mean transport / mean end-to-end.

| format | payload | 10 Mbps: transport of e2e | 100 Mbps: transport of e2e | 1000 Mbps: transport of e2e |
|---|---|---|---|---|
| text | 0.0 MB | 0.0 s of 74.1 s (0%) | 0.0 s of 74.1 s (0%) | 0.0 s of 74.1 s (0%) |
| kv_full | 61.1 MB | 50.8 s of 74.4 s (68%) | 5.3 s of 28.9 s (18%) | 0.7 s of 24.3 s (3%) |
| kv_int8 | 31.0 MB | 26.3 s of 50.7 s (52%) | 3.2 s of 27.5 s (12%) | 0.9 s of 25.2 s (4%) |
| kv_int4 | 17.2 MB | 14.9 s of 40.5 s (37%) | 2.1 s of 27.7 s (7%) | 0.8 s of 26.4 s (3%) |
| kv_topk | 15.4 MB | 12.8 s of 39.8 s (32%) | 1.4 s of 28.4 s (5%) | 0.2 s of 27.3 s (1%) |
| kv_latent_only | 1.6 MB | 1.4 s of 31.9 s (4%) | 0.2 s of 30.8 s (1%) | 0.1 s of 30.6 s (0%) |

## Controller, live (per-message choice inside kvnet.agent, held-out items)

The sender asks the controller before reasoning; the link is estimated online (probe at connect, then every transfer), not given. Replay = compute pass (causal pass for kv_drop_* picks) + bwpass link model for the same items and picks; agreement = same pick as with the link known, re-run with profile `profiles/qwen3-1.7b_t4_causal.json`; best fixed = fastest fixed format on these items (replay). Results here are latency, picks, agreement and overhead; accuracy carries its Wilson 95% interval and, at ~10 items per link, cannot compare formats.

| link | n | link estimate | picks | live e2e | replay e2e | live acc (95% CI) | agreement | best fixed (replay) | decision | probe |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 Mbps, RTT 2 ms | 10 | 10 Mbps | {'kv_latent_only': 10} | 24.5 s | 24.5 s | 0.80 [0.49-0.94] | 100% | kv_latent_only 24.5 s, acc 0.80 [0.49-0.94] | 3.2 ms | 218 ms |
| 100 Mbps, RTT 2 ms | 10 | 99 Mbps | {'kv_drop_critic': 10} | 23.1 s | 24.0 s | 0.90 [0.60-0.98] | 100% | kv_latent_only 23.3 s, acc 0.80 [0.49-0.94] | 3.3 ms | 114 ms |
| 1000 Mbps, RTT 2 ms | 10 | 981 Mbps | {'kv_drop_critic': 10} | 20.2 s | 21.0 s | 0.90 [0.60-0.98] | 100% | kv_drop_critic 21.0 s, acc 0.90 [0.60-0.98] | 3.3 ms | 212 ms |

## Sustained bandwidth (iperf_sustain_P8: iperf3 a -> b, 8 streams, 300 s)

Per 10 s interval: min 16.9 / median 17.6 / max 18.2 Gbps (whole run 17.6 Gbps).

Sustained for 5.0 min at a median 17.6 Gbps, never below 10 Gbps.

## Causal test: does the Critic's prompt make the Judger copy its template? (100 items, Qwen3-1.7B)

The sender's latent cache is [prompt][latent steps] per agent (Planner, Critic, Refiner). kv_drop_critic removes the Critic's prompt span; kv_drop_planner (control) removes the Planner's except the first 4 attention-sink positions; kv_drop_prompts keeps only the sinks and the latent steps. Kept keys are re-rotated. All formats of an item share one sender generation. Main outcome: boxed share and accuracy among boxed answers; accuracy second. lost/gained = kv_full yes and this format no / the reverse; p = exact McNemar (accuracy among boxed: on the items boxed under both).

| format | n | boxed | boxed: lost/gained (p) | acc among boxed | acc among boxed: lost/gained (p) | acc (95% CI) | acc: lost/gained (p) | payload | positions kept | dropped |
|---|---|---|---|---|---|---|---|---|---|---|
| kv_full | 100 | 0.59 | - | 0.83 | - | 0.77 (0.68-0.84) | - | 61.3 MB | 534.5 | 0.0 |
| kv_drop_critic | 100 | 0.96 | 1/38 (p = 1.46e-10) | 0.89 | 2/3 (p = 1) | 0.86 (0.78-0.91) | 2/11 (p = 0.0225) | 39.9 MB | 348.0 | 186.5 |
| kv_drop_planner | 100 | 0.92 | 0/33 (p = 2.33e-10) | 0.90 | 0/7 (p = 0.0156) | 0.88 (0.80-0.93) | 2/13 (p = 0.00739) | 45.1 MB | 393.0 | 141.5 |
| kv_drop_prompts | 100 | 0.94 | 2/37 (p = 2.84e-09) | 0.90 | 2/6 (p = 0.289) | 0.85 (0.77-0.91) | 5/13 (p = 0.0963) | 3.9 MB | 34.0 | 500.5 |

Why answers are unboxed: Critic template anywhere in the answer; unfinished = thinking never closed (token cap); plan-style = after </think>, Planner/Refiner-style headings or a step list instead of an answer.

| format | unboxed | Critic template | plan-style | unfinished | other | Critic template, all answers | template: dropped/added (p) |
|---|---|---|---|---|---|---|---|
| kv_full | 41 | 39 | 0 | 2 | 0 | 0.94 | - |
| kv_drop_critic | 4 | 0 | 0 | 4 | 0 | 0.00 | 94/0 (p = 1.01e-28) |
| kv_drop_planner | 8 | 7 | 0 | 1 | 0 | 0.63 | 32/1 (p = 7.92e-09) |
| kv_drop_prompts | 6 | 0 | 0 | 5 | 1 | 0.00 | 94/0 (p = 1.01e-28) |

The control is not size-matched: kv_drop_critic drops a median 186 positions, kv_drop_planner 142 (1.32x); a pure size effect would show up in both, scaled.

No fallback to plan-style output after kv_drop_critic: 0 plan-style unboxed answers (kv_full: 0).

Boxed share, kv_full -> drop: Critic's prompt 59% -> 96%, p = 1.46e-10; Planner's prompt (control) 59% -> 92%, p = 2.33e-10. Critic-template share: 94% -> 0%, p = 1.01e-28 vs 94% -> 63%, p = 7.92e-09. At p < 0.05 on the boxed share: the effect is not specific to the Critic's prompt.

Reproducibility: this run's kv_full vs the compute pass's kv_full on the same 99 items: identical answer on 99, same final answer on 99.

## Long-document QA: which hand-off wins per document length (19 items, Qwen3-1.7B)

The sender reads a LongBench-E multifieldqa_en document plus the question; the receiver gets only the question and the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; doc_kv_noinstr = without the sender's instruction span. Mean per bucket; F1 / EM as LongBench scores them.

| link | doc tokens | n | notes: e2e, F1 | doc_text: e2e, F1 | doc_kv: e2e, F1 | doc_kv_noinstr: e2e, F1 | fastest | best F1 |
|---|---|---|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 1-2k | 4 | 3.2 s, 0.63 | 1.5 s, 0.50 | 1.6 s, 0.50 | 2.4 s, 0.50 | doc_text | notes |
| unshaped, RTT 2 ms | 2-4k | 5 | 5.2 s, 0.59 | 1.8 s, 0.57 | 2.0 s, 0.57 | 3.4 s, 0.57 | doc_text | notes |
| unshaped, RTT 2 ms | 4-8k | 5 | 6.3 s, 0.64 | 3.0 s, 0.41 | 3.3 s, 0.41 | 5.7 s, 0.42 | doc_text | notes |
| unshaped, RTT 2 ms | 8-16k | 5 | 10.7 s, 0.48 | 6.8 s, 0.35 | 6.9 s, 0.35 | 11.6 s, 0.35 | doc_text | notes |
| 1000 Mbps, RTT 2 ms | 1-2k | 4 | 3.2 s, 0.63 | 1.5 s, 0.50 | 2.8 s, 0.50 | 3.5 s, 0.50 | doc_text | notes |
| 1000 Mbps, RTT 2 ms | 2-4k | 5 | 5.3 s, 0.59 | 1.8 s, 0.57 | 4.2 s, 0.57 | 5.6 s, 0.57 | doc_text | notes |
| 1000 Mbps, RTT 2 ms | 4-8k | 5 | 6.4 s, 0.64 | 3.0 s, 0.41 | 7.4 s, 0.41 | 9.9 s, 0.42 | doc_text | notes |
| 1000 Mbps, RTT 2 ms | 8-16k | 5 | 10.7 s, 0.48 | 6.8 s, 0.35 | 14.0 s, 0.35 | 18.8 s, 0.35 | doc_text | notes |

Per-message choice (fit on even items, scored on odd; formats within 0.05 F1 of the best on even items):

| link | odd items | allowed | per-message: e2e, F1, picks | best fixed: e2e, F1 | per-message vs best fixed |
|---|---|---|---|---|---|
| unshaped, RTT 2 ms | 10 | notes | 7.9 s, 0.53, {'notes': 10} | notes 7.9 s, 0.53 | +0% e2e, +0.00 F1 |
| 1000 Mbps, RTT 2 ms | 10 | notes | 8.0 s, 0.53, {'notes': 10} | notes 8.0 s, 0.53 | +0% e2e, +0.00 F1 |
