# Final run results (T4 and L4 pairs), for the final presentation

As of 2026-12-01 (Jev added the same evening). This document is the readable digest. Every number below comes from
`analysis/summary.md`, the full report written by `scripts/analyze_final.sh` over `results/final_raw/` (T4 pair) and
`results/final_raw_l4/` (L4 pair). When a number here and `analysis/summary.md` disagree, summary.md wins.

Project: Network-Aware Transport for KV-Cache Communication Between LLM Agents (CS2430, Yash Ravipati, Soham Gupta,
Dhruv Patel). Agents run LatentMAS split across two machines: host **a** runs Planner, Critic and Refiner (the
sender) and host **b** runs the Judger (the receiver). The question is when the sender should hand off **text**
(small, but the receiver re-reads / recomputes it) or its **KV cache** (no recompute, but tens of MB to GBs over the
network), and whether a **controller** can choose per message from the link and the receiver's load.

---

## 0. Status and provenance

| | status |
|---|---|
| T4 pair (`g4dn.xlarge`, NVIDIA T4 16 GB) | **done**: all 22 steps, 2026-11-30 03:58 to 2026-12-01 10:40 UTC (includes a 4.4 h stop, below) |
| L4 pair (`g6.xlarge`, NVIDIA L4 24 GB) | **done**: all steps, 2026-12-01 10:41 to 13:52 UTC |
| L40S pair (`g6e.xlarge`, NVIDIA L40S 48 GB) | **not run**: AWS has had no `g6e.xlarge` capacity in any us-east-1 zone since 13:52 UTC Dec 1 (146 tries by 15:44 UTC Dec 2). The coordinator retries every 10 min. us-east-2 and us-west-2 have permissions and security groups; their GPU quota requests (8 vCPU) are still open. |
| Jev comparison (`kvnet.jev`, laptop) | **done** 2026-12-01: 200 GSM8K items (101-300), `results/final_raw/jev.jsonl`; analysis rerun with it (PR #59 fixed an import-order bug in `kvnet.jev`; no effect on other results) |

What is still missing until the L40S pair runs: Qwen3-8B (GSM8K and documents), the two extra GSM8K accuracy draws
(seeds 43 and 44, so GSM8K accuracy is currently one draw), and the third GPU in the cross-hardware comparison.

**Data checks.** `kvnet.verify` (`analysis/verify.txt`): every file each session writes is present, every row parses,
every format finished the same items, no negative or missing times. Its one flag: the T4 session ran on three
commits (39bb0ab, 27d7cd4, 1d5b015) because of two fixes made mid-run. Neither changes any measured value:

- PR #57 (27d7cd4): the local benchmark skips context sizes whose host-RAM need exceeds what the 16 GB T4 host has
  (0.6B at 32k tokens was killed by the kernel). Only the 32k size is absent; all sizes up to 16k are measured.
- PR #58 (1d5b015): `codec.select` compacts the cache one layer at a time (the whole-cache version ran the T4 sender
  out of host RAM on 15k-token documents). The output is bit-identical (tested on every compacting format, fp16 and
  bf16); only host memory use changed. The HotpotQA step resumed from where it stopped.

Item sets: GSM8K test items 101-300 (none used in any midterm analysis). Documents: LongBench-E MultiFieldQA-en
(148 of 149 documents of 1k-16k tokens finished by every format) and HotpotQA (250 of 251). Each run's warmup item 0
is dropped.

---

## 1. Headline findings

1. **The KV accuracy gap is causally explained, and fixable.** With the full cache, 94% of the Judger's GSM8K answers
   copy the Critic's "Feedback:" template and accuracy is 81% (text hand-off: 86%). Removing only the Critic's prompt
   span from the cache takes copying to 0% and accuracy to **90%** (McNemar p = 0.0005, Holm-adjusted 0.007).
   Size-matched random removals leave copying at 91-95%. Keeping only the latent steps (3.9 MB instead of 62 MB)
   scores 89%. (fig01)
2. **A simple break-even model predicts when sending the cache beats recomputing, across GPUs.** From each machine's
   local timings, break-even = 8(B - 4n)/(re-prefill - hand-off floor). It agreed with the measured cross-machine
   hand-off on **8 of 8** (GPU, length) points. On T4 with Qwen3-1.7B the cache wins above 7.3-8.1 Gbps for short
   contexts and above 3.4 Gbps at 16k tokens; Qwen3-4B: 2.4-3.8 Gbps. (fig02)
3. **Faster GPUs need faster networks.** The L4 recomputes 1.3-2.6x faster than the T4, which raises the 1.7B break-even to
   8.7-18 Gbps. Measured across machines, sending the cache was **1.5-3.9x faster than recomputing on T4** but
   **0.63-1.12x on L4** (its ~9 Gbps link is below its break-even at most lengths). (fig02, fig03)
4. **Sending the cache is lossless.** On long documents, cache and re-read gave identical answers on **3,164 of 3,164**
   paired documents; crossing the network never changed a GSM8K answer (120 of 120). The choice is purely a latency
   choice, and the winner flips with the link: on T4, MultiFieldQA, 1.7B, the cache is 0.79x the re-read time on the
   unshaped link (10.2 Gbps measured), 1.01x at 4 Gbps, 1.38x at 2 Gbps. (fig04)
5. **The controller is robust rather than dramatically faster.** Live on held-out documents it is within ~0.15 s of the
   best fixed format (picked with hindsight) in 7 of 8 conditions and **1.27 s (18%) faster** with a busy T4 receiver.
   Under link and load that change mid-run it lands **2.5-3.3% over the oracle**, versus 12.5-18.6% for always sending the
   cache. In replay over 12 link/load settings its worst case is +0.0% over the best fixed format, versus +60% (always
   re-read) and +109% (always send). (fig05, fig06, fig08)
6. **A busy receiver halves the bandwidth needed.** A GPU stressor on the receiver slows recomputation 1.84-1.91x but the
   low-copy hand-off only 1.03-1.06x, so the break-even drops from 7.8 to 3.6 Gbps (1k tokens) and 6.4 to 3.1 Gbps (4k).
   (fig09)
7. **The link is real.** The T4 pair sustained a median **14.9 Gbps** for 5 minutes with 8 streams (minimum 13.5): the
   midterm's worry that it falls to the 5 Gbps baseline did not happen. One TCP stream caps at ~5 Gbps (AWS per-flow
   limit). The L4 pair sustained 9.1 Gbps. Shaped links delivered 96-111% of their setting.
8. **Jev's fidelity signal is real but rarely pays off as a router.** Jev's score (one ~115 ms call per question)
   predicts which GSM8K questions a format gets wrong with AUC 0.62-0.78 (0.5 = chance). Sending its top-scored
   questions to the most accurate format beats sending as many random questions only at 100 Mbps (+5-6 accuracy
   points, p <= 0.01); at 25 Mbps-2.5 Gbps it ties chance and at 10 Mbps it is worse, and it is slightly slower
   everywhere: it predicts how hard a question is (AUC 0.77 even for the text hand-off), not how much it needs full
   fidelity. (fig10)

---

## 2. Setup

| | |
|---|---|
| Machines | 2x `g4dn.xlarge` (T4 16 GB, 16 GB RAM, "up to 25 Gbps"); 2x `g6.xlarge` (L4 24 GB, "up to 10 Gbps"); same AZ, private network, no placement group |
| Models | Qwen3-1.7B (all agents; fp16), plus Qwen3-0.6B and Qwen3-4B for send-vs-recompute and documents |
| Tasks | GSM8K (Planner/Critic/Refiner -> Judger, sampled answers, seed 42); long-document QA (sender reads the document, receiver answers greedily) |
| Links | `tc netem` shaping on a -> b: 10 Mbps to 6 Gbps (T4) / 8 Gbps (L4), RTT 2 ms or 50 ms; unshaped |
| Transports | the agents' original codec (serialize, one TCP stream); low-copy `kvnet.fastkv` (per-layer copies into one pinned buffer); striped (low-copy over 8 TCP streams); pipelined (layers sent as each copy lands) |
| Metrics | GSM8K accuracy (boxed answer, else last number; Wilson / bootstrap CIs, paired McNemar); document F1 / EM (LongBench scoring); end-to-end and per-part times (medians unless stated) |

GSM8K message formats (what the sender hands the Judger):

| format | what is sent |
|---|---|
| `text` | the agents' written reasoning (text pipeline) |
| `kv_full` | the latent pipeline's full KV cache (fp16) |
| `kv_int8`, `kv_int4` | the same, quantized |
| `kv_topk` | 25% of positions by attention score (SnapKV-like), keys re-rotated |
| `kv_latent_only` | only the attention sinks and the latent-step positions |
| `kv_drop_critic` / `_planner` / `_prompts` | the cache without the Critic's / Planner's / every agent's prompt span |
| `kv_drop_random` / `_randspan` | size-matched controls: as many positions as `kv_drop_critic`, from other agents' prompts, scattered / contiguous |
| `chain_text`, `chain_kv`, `chain_kv_int8` | KV-of-text: agents write text into one shared cache; ship the token ids (receiver re-prefills) or the cache |

Document formats: `doc_text` (token ids; the receiver re-prefills), `doc_kv` (the sender's cache of the document),
`doc_kv_noinstr` (the cache without the sender's instruction span), `notes` (the sender's written notes).

---

## 3. Results by experiment

### 3.1 GSM8K formats (T4, Qwen3-1.7B, 200 items) — fig07

| format | accuracy (95% CI) | payload | compute per question | accuracy among boxed answers |
|---|---|---|---|---|
| text | 0.86 (0.81-0.91) | 0 MB | 64.2 s | 0.86 |
| kv_full | 0.81 (0.74-0.85) | 61.8 MB | 17.8 s | 0.87 |
| kv_int8 | 0.80 (0.74-0.85) | 31.4 MB | 19.0 s | 0.85 |
| kv_int4 | 0.59 (0.53-0.66) | 17.4 MB | 19.3 s | 0.89 |
| kv_topk | 0.86 (0.81-0.91) | 15.5 MB | 22.4 s | 0.87 |
| kv_latent_only | 0.86 (0.81-0.90) | 1.6 MB | 26.9 s | 0.88 |
| kv_drop_critic | 0.90 (0.84-0.93) | 40.3 MB | (same generation) | |
| kv_drop_prompts | 0.89 (0.83-0.92) | 3.9 MB | (same generation) | |

- The ~3x compute gap (64 s vs 18-27 s) is the **reasoning method**: the text pipeline's agents write ~52 s of text,
  the latent pipeline thinks in 10 latent steps. It is not a network effect, and the report must say so.
- Every KV format scores 0.85-0.89 **among boxed answers**: the low headline accuracies of full/int8/int4 come from answers
  that copy the Critic template and never box a number (69/70, 68/68, 134/135 of their unboxed answers).
- Escalation rule (send `kv_latent_only`; if the answer is unboxed, redo as text): 0.86 -> 0.88 accuracy for 3% of items
  escalated, better than escalating the same number of random items (P = 0.003).

### 3.2 Causal test: why the Judger copies the Critic's template — fig01

All formats of an item share one sender generation; only the positions shipped differ. Paired against `kv_full`
(lost / gained = items right under one and wrong under the other).

| format | Critic template in answers | boxed | accuracy | lost / gained vs kv_full (p, Holm) |
|---|---|---|---|---|
| kv_full | 94% | 65% | 0.81 | - |
| kv_drop_critic | **0%** | 99% | **0.90** | 4 / 22 (p = 0.0005, Holm 0.007) |
| kv_drop_prompts | 0% | 98% | 0.89 | 5 / 21 (p = 0.0025, Holm 0.03) |
| kv_drop_planner (control) | 64% | 92% | 0.84 | 12 / 20 (p = 0.22, n.s.) |
| kv_drop_randspan (size-matched) | 91% | 85% | 0.83 | 11 / 16 (n.s.) |
| kv_drop_random (size-matched) | 95% | 73% | 0.78 | 17 / 12 (n.s.) |

Direct comparisons: drop-Critic vs drop-Planner, template 0% vs 64% (p = 6e-39); vs the scattered size-matched control,
0% vs 96% (p = 6e-58); vs the contiguous one, 0% vs 90% (p = 7e-55). The Critic's prompt specifically, not the amount
removed, makes the Judger copy. This is upstream LatentMAS behavior: the networked output matches upstream exactly
(parity test).

### 3.3 Send the cache vs recompute — fig02, fig03

Break-even link speed (low-copy path, medians, 90% bootstrap intervals in summary.md), from local timings:

| tokens | T4 0.6B | T4 1.7B | T4 4B | L4 0.6B | L4 1.7B | L4 4B |
|---|---|---|---|---|---|---|
| 256 | 7.9 | 7.3 | 3.6 | 9.1 | 8.7 | 6.0 |
| 1k | 23.9 | 7.8 | 3.8 | 76.1 | 18.0 | 7.1 |
| 4k | 14.3 | 6.4 | 3.0 | 35.3 | 13.5 | 6.2 |
| 8k | 9.4 | 5.1 | 2.4 | 22.5 | 10.7 | 5.3 |
| 16k | 5.3 | 3.4 | - | 14.6 | 8.7 | - |

(Gbps. 4B stops at 8k: two copies of a 16k-token 4B cache do not fit a T4 next to the weights.) Bigger models have a
lower bar (more compute per byte of cache); faster GPUs a higher one.

Measured hand-offs across machines (Qwen3-1.7B, unshaped, 8 striped streams): speedup of sending the cache over
recomputing.

| tokens | T4 (achieved goodput) | L4 (achieved goodput) |
|---|---|---|
| 256 | 1.79x (15.5 Gbps) | 1.12x (9.2 Gbps) |
| 1k | 1.52x (13.7 Gbps) | 0.63x (9.7 Gbps) |
| 4k | 2.10x (18.3 Gbps) | 0.77x (9.7 Gbps) |
| 16k | 3.87x (21.4 Gbps) | 0.96x (8.5 Gbps) |

Transport engineering (T4, 1.7B):

- The agents' original codec never beats recomputing on any link we have (its encode + decode alone exceeds
  re-prefill up to 8k tokens). The low-copy path cuts encode + decode about 8x (16k tokens: 4,834 ms -> 605 ms; bare
  PCIe copies take 580 ms).
- Pipelining (send each layer as its copy lands) saves another 28-34% at 2 ms RTT; -5% to +7% at 50 ms RTT or 1 Gbps.
- At 50 ms RTT striping hurts mid-size messages (0.49-0.53x speedup at 1k-4k tokens: 8 streams reached 2.6 Gbps, one
  stream 3.9-4.7 Gbps).
- Prediction error of the link model on measured hand-offs (1k-16k tokens): text 2%, codec 33%, low-copy 10%,
  striped 58% worst case (striping at 50 ms is the outlier).

### 3.4 The network

| measurement | T4 pair | L4 pair |
|---|---|---|
| 1 TCP stream, unshaped | 5.0 Gbps | ~5 Gbps (4.97 at an 8 Gbps setting) |
| 8 streams, sustained 300 s | median 14.9 Gbps (min 13.5, max 17.9) | 9.1 Gbps |
| shaped links delivered (8 streams) | 101-111% of setting | 111% of setting |
| RTT 50 ms, unshaped, 1 stream | tuned TCP 1.99 Gbps vs Ubuntu defaults 0.62 Gbps | |

The run tunes TCP (256 MB buffer ceilings, no slow-start restart after idle) on every host; the midterm used defaults.

### 3.5 Receiver under load — fig09

A GPU stressor next to the receiver (`kvnet.gpu_load`, 2048-token prefill + decode in a loop):

| tokens | re-prefill idle -> busy | low-copy floor | break-even idle -> busy |
|---|---|---|---|
| 1k | 159 -> 303 ms (1.91x) | 1.03x | 7.8 -> 3.6 Gbps |
| 4k | 741 -> 1363 ms (1.84x) | 1.06x | 6.4 -> 3.1 Gbps |

On long documents the same stressor doubles the Judger's answer time (2.03-2.05x per token) and slows re-prefill 1.83-1.85x.

### 3.6 Long-document QA — fig04

Mean end-to-end time per document, paired against re-reading (`doc_text`) on the same documents; ratio below 1 =
sending the cache is faster. F1 is identical for `doc_kv` and `doc_text` by construction (identical answers).

| set (pair, model) | docs | F1 (doc_text = doc_kv) | notes F1 (paired vs text) | cache / re-read time by link |
|---|---|---|---|---|
| MultiFieldQA, T4, 1.7B | 148 | 0.456 | 0.475 (+0.019 [-0.030, +0.069]) | 2 Gbps 1.38x · 4 Gbps 1.01x · 6 Gbps 0.89x · unshaped (10.2) 0.79x |
| MultiFieldQA, T4, 4B | 148 | 0.535 | 0.522 (-0.013 [-0.050, +0.025]) | 1 Gbps 1.45x · 2 Gbps 1.02x · 4 Gbps 0.81x · unshaped (9.3) 0.69x |
| MultiFieldQA, T4, 0.6B | 148 | 0.379 | 0.381 (+0.002, n.s.) | 6 Gbps 1.04x · unshaped (17.1) 0.80x |
| HotpotQA, T4, 1.7B | 250 | 0.456 | 0.504 (+0.048 [-0.006, +0.102]) | 4 Gbps 0.97x · unshaped (11.7) 0.70x |
| MultiFieldQA, L4, 1.7B | 148 | 0.458 | 0.469 (+0.011, n.s.) | 2 Gbps 2.05x · 4 Gbps 1.37x · 8 Gbps 1.05x · unshaped (8.6) 1.02x |

- Longer documents favor the cache: on T4 / 1.7B / unshaped the ratio falls from 0.91x (1-2k tokens) to 0.76x (8-16k).
- `notes` (the sender writes notes; the receiver reads them) is 1.2-2.0x slower than re-reading and its F1 gain is
  not significant on any set (HotpotQA +0.048 comes closest). The midterm's 20-document pilot (.58 vs .46) does
  not hold up at full size.
- `doc_kv_noinstr` (cache without the sender's instruction) is slower (it is compacted on the host) and no more accurate.
- Answers at the token cap (may be cut short): 1.7B MultiFieldQA 16.9%, 4B 20.3%, 0.6B 7.4%, HotpotQA 8.0%; the same
  share for both formats (identical answers), so it does not bias the comparison, but it caps F1.
- Escalating to notes when the receiver is unsure (low answer probability) is **not** informative: F1 is no better than
  escalating the same number of documents at random (P = 0.3-0.7). Oracle escalation would reach F1 0.547.

### 3.7 The controller — fig05, fig06, fig08

**GSM8K, replay** (profile on 100 even items, scored on 100 odd items; mean end-to-end): with a 10% accuracy tolerance it
picks `kv_drop_critic` at 100 Mbps-2.5 Gbps (21.5-24.8 s, accuracy 0.91, vs text 72.9 s / 0.87), `kv_topk` at 25 Mbps
(37.0 s, 0.85) and mostly `kv_drop_prompts` at 10 Mbps (42.8 s, 0.86); the same at 2 ms and 50 ms RTT.

**GSM8K, live** (10 held-out items per link): same picks as replay 100% of the time; 0% slower than the best fixed format at
100 and 1000 Mbps, 8% slower at 10 Mbps; decisions take 3.4 ms, link probes 113-217 ms. Live accuracy (0.70-0.90 on 10 items)
cannot separate formats.

**Documents, replay** (T4, 1.7B, 74 held-out documents, 12 settings of link 1-20 Gbps x receiver idle / busy):

| policy | mean over best fixed | worst over best fixed |
|---|---|---|
| always doc_text | +19.2% | +60.4% |
| always doc_kv | +17.6% | +109.3% |
| length-blind | +3.9% | +18.8% |
| by length | +1.3% | +13.3% |
| by length + receiver load | -0.1% | +0.0% |

**Documents, live** (74 held-out documents per condition; best fixed picked afterwards on the same documents):

| pair, link, receiver | picks (text / kv) | live - best fixed |
|---|---|---|
| T4, unshaped, idle | 2 / 72 | -0.14 s (-4%) |
| T4, unshaped, busy | 7 / 67 | **-1.27 s (-18%)** |
| T4, 4 Gbps, idle | 54 / 20 | -0.07 s (-2%) |
| T4, 4 Gbps, busy | 5 / 69 | +0.08 s (+1%) |
| L4, unshaped, idle | 34 / 40 | +0.03 s (+1%) |
| L4, unshaped, busy | 63 / 11 | +0.06 s (+2%) |
| L4, 4 Gbps, idle | 74 / 0 | +0.02 s (+1%) |
| L4, 4 Gbps, busy | 66 / 8 | +0.05 s (+1%) |

The L4 runs use the **T4's** profile: the online load estimates absorb the faster GPU, at a cost of 1-2%.

**Changing link and load, live** (T4, 70 held-out documents, 5 segments of 14, conditions changed between messages;
total time over the oracle):

| policy | schedule 1 | schedule 2 |
|---|---|---|
| always doc_text | +4.3% | +2.9% |
| always doc_kv | +12.5% | +18.6% |
| fixed at starting conditions | +12.5% | +11.9% |
| **live controller (told nothing)** | **+3.3%** | **+2.5%** |
| told each segment's conditions | +0.1% | +0.6% |

Simulated over 21 schedules (`kvnet.dynsim`, the same controller code on measured per-document costs), total over the
told policy: always text +20.1% mean / +40.3% worst; always cache +17.1% / +63.1%; the controller with re-probing
**+1.5% / +3.0%**.

**Per-message choice over context lengths** (replay on measured hand-offs, mixes of 256-16k tokens): choosing per message
beats the best single path by 5% on a one-stream link; with striping one path wins at every length. At 50 ms RTT with
striping the prediction picked the wrong path (+44-47% over the best fixed): the model over-predicts striped goodput at
long RTT. Modeled across goodput, per-message choice beats both fixed paths only between 3.5 and 6.3 Gbps, by at most 8-9%.

### 3.8 KV-of-text (send the cache of written text) — summary.md section "KV-of-text"

Same accuracy (chain_text 0.86, chain_kv 0.85, chain_kv_int8 0.85; 100 items). Over the real link (10 items) the fp16
cache hand-off is 2.56x faster than shipping tokens + re-prefill (106 ms vs 270 ms); int8 is 8x slower (its codec
encode/decode). On the modeled agents' codec link the token path always wins (its floor exceeds the 305 ms re-prefill).

### 3.9 Sanity and validation

- Measured end-to-end vs compute pass + link model: within 0-3% (8 format/link checks).
- Crossing the network never changed an answer: GSM8K 120/120, documents 3,164/3,164 (cache vs re-read), 4,245/4,245
  (shaped vs unshaped), 1,385/1,385 (loaded vs idle), 592/592 (controller vs fixed). L4 vs T4: 99% identical (GPU kernels
  round differently).
- Drift check (same documents re-run hours later, just before the live controller): end-to-end ratio 0.99-1.00, transfer
  1.00-1.02, answers 100% identical, on both pairs.
- Per-host re-prefill medians within 1.9% of the pooled median at every length.

### 3.10 Jev fidelity signal (GSM8K) — fig10

Jev (TypeSafe System One) answers, per question text only, "would a lossy hand-off likely cause a wrong answer?";
P(needs full fidelity) is cached per question, and its call time (median 115 ms) is charged to every decision that uses it.

AUC of Jev's score for predicting a wrong answer (200 items):

| format | text | kv_full | kv_int8 | kv_int4 | kv_topk | kv_latent_only |
|---|---|---|---|---|---|---|
| AUC | 0.77 | 0.73 | 0.71 | 0.62 | 0.78 | 0.78 |
| error rate | 0.14 | 0.20 | 0.20 | 0.41 | 0.14 | 0.14 |

Routing (held-out half, RTT 2 ms): questions Jev scores above the training half's top-q quantile go to the most accurate
format (cost@0), the rest to the fastest (cost@1); compared with routing the same number of random questions (2000 draws).

| link | q | Jev accuracy | random accuracy (5-95%) | P(random at least as accurate) | Jev mean e2e vs random |
|---|---|---|---|---|---|
| 10 Mbps | 20% / 40% | 0.71 / 0.73 | 0.75 / 0.78 | 1.00 / 1.00 | +1.0 / +1.8 s |
| 25-50 Mbps | 20% / 40% | 0.67 / 0.72 | 0.66 / 0.72 | 0.45 / 0.60 | +1.3-1.9 s |
| 100 Mbps | 20% / 40% | **0.84 / 0.88** | 0.79 (0.77-0.82) / 0.82 (0.79-0.85) | **0.01 / 0.00** | +0.7 / +0.9 s |
| 250 Mbps-2.5 Gbps | 20% / 40% | 0.91 / 0.90 | 0.90 / 0.90 | 0.42 / 0.51 | +2.5-3.2 s |

Reading: the signal carries information (AUC well above 0.5, a bit higher than the midterm's 0.63-0.71), but it
predicts failure about equally well for the text hand-off (0.77) as for the lossy caches: it measures how **hard** a
question is, not how much that question **needs full fidelity**. Hard questions tend to fail under every format, so
sending them to the most accurate one recovers few answers. Routing gains only at 100 Mbps, and costs 0.7-3.2 s per
question everywhere (the call plus slower picks).

---

## 4. Midterm vs final

| claim | midterm (T4, 1.7B, items 1-99, one draw) | final |
|---|---|---|
| text vs kv_full accuracy | 0.89 vs 0.78 | 0.86 vs 0.81 (new items 101-300) |
| why KV loses accuracy | suspected template leakage | causal: removing the Critic's prompt -> 0% copying, 0.90 accuracy |
| break-even, 1.7B, T4 | 6.4-8.0 Gbps (256-4k), 3.4 at 16k | 6.4-8.1 Gbps, 3.4 at 16k (reproduced) |
| break-even across GPUs | T4 only | T4 and L4; L4's is 1.2-2.6x higher for 1.7B; formula 8/8 vs measured |
| striped hand-off speedup | 1.8-3.8x | 1.5-3.9x (T4); 0.63-1.12x (L4) |
| bandwidth | 17.6 Gbps burst over 5 min; feared 5 Gbps sustained | 14.9 Gbps median sustained over 5 min |
| controller | replay within 2.3% of best comparable fixed | live on GSM8K and documents, under load, changing conditions, on other hardware |
| Jev signal | AUC 0.63-0.71, 136 ms per call | AUC 0.62-0.78, 115 ms; routing beats random only at 100 Mbps |
| notes vs re-reading (documents) | .58 vs .46 F1 (20-document pilot) | not significant at full size (148 + 250 documents) |
| documents | 20-document pilot, 2 links | 148 MultiFieldQA + 250 HotpotQA documents, 3 models, 2 GPUs, up to 5 links, loaded |

---

## 5. Caveats (say these before someone asks)

- Links are emulated with `netem` between two machines in one AWS availability zone, not a real WAN; one sender and one
  receiver; models up to 4B (8B only if the L40S pair runs).
- GSM8K accuracy is one sampled draw per item until the L40S pair adds seeds 43 and 44; differences of a few points
  between formats are within the CIs (except the causal-test contrasts, which are paired and significant).
- The GSM8K compute speedup is the latent reasoning method, not the network.
- "Best fixed" baselines are chosen after the fact on the same items: optimistic for the baseline.
- The controller's average gains are small (it mostly ties the best fixed choice); its value is never choosing badly.
- 17-20% of 1.7B/4B document answers hit the answer token cap (same for both formats).
- The live GSM8K controller ran on 10 items per link.

## 6. Pending (L40S pair)

When the L40S pair runs (~27 h), re-run `scripts/analyze_final.sh`, copy `results/final/summary.md` to
`final_results/analysis/`, and run `uv run python final_results/make_figures.py`: fig02/fig03 gain an L40S panel / bars
automatically. It adds: Qwen3-8B GSM8K (all formats and the causal test, three draws) and documents; GSM8K accuracy over
three draws for 1.7B; L40S break-even and the controller with the T4 profile on a third GPU. (Jev is done: rerunning
the analysis keeps it.)

## 7. Suggested presentation order

1. Problem and setup (agents on two machines; text vs cache hand-off).
2. fig02 + fig03: when sending the cache wins, and how the answer changes with the GPU (the networking result).
3. fig09: receiver load shifts the break-even.
4. fig04: long documents, lossless, the winner flips with the link.
5. fig05 / fig06 / fig08: the controller: robust, near-oracle under changing conditions.
6. fig01 + fig07: the causal finding about LatentMAS and what it means for accuracy.
6b. fig10: Jev as an external fidelity signal: it predicts difficulty, so routing on it rarely beats chance.
7. Midterm vs final table, caveats, and what L40S / 8B will add.

## 8. Figure index (`figures/`, data behind each in `data/`)

| figure | takeaway |
|---|---|
| fig01_causal_template_copying | removing only the Critic's prompt stops template copying and raises accuracy 81% -> 90% |
| fig02_breakeven_across_gpus | break-even link speed by context length, model and GPU, against each pair's own link |
| fig03_measured_handoff_speedup | measured cache vs recompute: 1.5-3.9x faster on T4, 0.63-1.12x on L4 |
| fig04_long_docs_cache_vs_reread | documents: identical answers; time ratio vs link goodput, by model and GPU |
| fig05_controller_changing_conditions | live and simulated: controller within ~3% of oracle when conditions change |
| fig06_controller_live_documents | live controller vs best fixed, 8 conditions on T4 and L4 |
| fig07_gsm8k_formats | GSM8K accuracy vs message size, and compute per question |
| fig08_controller_replay_robustness | mean and worst overhead of each policy over 12 link/load settings |
| fig09_receiver_load_breakeven | a busy receiver slows recompute ~1.9x and halves the break-even |
| fig10_jev_signal_and_routing | Jev predicts wrong answers (AUC 0.62-0.78, also for text: difficulty, not fidelity need); routing on it beats chance only at 100 Mbps |

The full analysis's own 32 figures (more detailed, all sections) are in `analysis/figures/`.
