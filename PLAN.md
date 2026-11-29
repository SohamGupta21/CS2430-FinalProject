# Design record and next steps

Companion to [`README.md`](README.md): *why* the system looks the way it does, what changed from the
proposal, and where the post-midterm work stands. How to run things: [`docs/experiments.md`](docs/experiments.md).

## Research questions (from the proposal)

1. When does each format (text, full KV, compressed KV) win end-to-end across real machines?
2. Can a runtime layer pick the right format per message?
3. Is a fast decision model (Jev) useful for that choice, after counting its own latency?

Answers so far: README "Headline results" and [`results/midterm/summary.md`](results/midterm/summary.md).

## Key design decisions

| decision | why |
|---|---|
| Reuse LatentMAS unmodified (submodule), cut at the agent boundary | Upstream already hands `past_key_values` agent-to-agent in one process; splitting there keeps prompts, data, grading and latent steps identical to the paper. `kvnet/lm.py` only stubs vLLM (absent on Mac) and lifts a model-name whitelist. |
| Sender = Planner+Critic+Refiner, receiver = Judger | Minlan: "start with 2 agents". The Judger is the only consumer of the whole cache. |
| Sender writes the results record | It holds encode/transfer timings; the receiver replies with its own timings. No cross-machine clock comparison. |
| `t_xfer` = first byte out → ack back | Same-clock measurement; overstates one-way time by ~RTT/2, applied identically to every format. |
| Cheap GPUs (T4) and a small model (Qwen3-1.7B) | Minlan: cheaper GPUs expose the network cost. 1.7B has a large KV per parameter (112 KB/token in fp16). |
| fp16 on T4, not upstream bf16 | T4 emulates bf16: prefill 7× slower. fp16 stays finite on Qwen3-1.7B. |
| Judger cap 2048 tokens (upstream GSM8K setting) | At 512 the KV Judger was cut off mid-thought → accuracy biased against KV. |
| Position-dropping codecs re-rotate keys (RoPE) | Keys carry their original rotation; after dropping positions the Judger continues at the compacted length. Without re-rotation: gibberish, 0% accuracy. Checked against HF's own `Qwen3RotaryEmbedding`. |
| Latent-only keeps 4 "sink" tokens | Without the first tokens the model loses its attention anchor (StreamingLLM). |
| Compute pass + bandwidth pass, composed | Compute doesn't depend on the link; measuring it once per format instead of per bandwidth cut GPU time ~5×. Spot check confirms ±2%. |
| Controller replay: fit on even items, evaluate on odd | No in-sample numbers. |
| Jev compared against random routing of the same number of items (2,000 draws) | Jev only gets credit if it beats chance. |
| Security | Receiver has no auth: binds loopback by default; on AWS the `kvnet` SG allows only intra-group traffic + SSH from the owner's IP. Frames are size-capped; decode validates dtype, shape and zstd frame size. |

## What changed from the proposal

- **Network matters less than hypothesized** for this model: text's cost is the sender *writing*
  reasoning (~50 s), not the receiver re-reading it. Full KV beats text above ~10 Mbps.
- **Text vs KV is written vs latent reasoning**, not one message in two encodings. Hence the
  KV-of-text format below.
- **Jev is a hardness signal, not a fidelity signal** (equal AUC on text). At the same number of routed items, random
  routing is at least as fast in ≥96% of 2,000 draws and Jev is never significantly more accurate, so the controller
  keeps the simple cost rule (the midterm report's open "final call").
- For the midterm, the controller and evaluation ended up built by Soham (originally Yash's and Dhruv's tasks).
  After the midterm, Yash built the items below, including the ones assigned to Dhruv and Soham (PRs #9–#14).

## Post-midterm work (owners as in the midterm report's plan)

Done before the midterm: KV-of-text (send state vs recompute), online bandwidth estimation, striping over
several TCP streams, receiver load on the hand-off, Qwen3-4B timing.

Everything below is built and tested off AWS and waits on the final session, a fresh one in which every result of the
final report is measured again (none comes from the midterm's files): [`docs/experiments.md`](docs/experiments.md#4-the-final-runs-in-order)
lists it in order (~62.5 h, one pair after another: T4, then an L4 and an L40S pair, the professor's advice to evaluate across machines and
models; Qwen3-0.6B to 8B). Beyond the items below it covers: GSM8K on 200 new items (101-300) with
every format and the causal controls in one pass; KV-of-text end to end (the midterm timed synthetic tokens);
multi-passage QA (HotpotQA, the report's "pulling evidence from several sources") and a second model (Qwen3-4B) on
documents; and escalation on the receiver's own output (an unboxed GSM8K answer, low answer confidence on documents),
the report's "consider answer quality and latency". Future work: summarization, more than two GPUs, and the split
hand-off (the receiver re-prefills a prefix while the rest of the cache streams in; modeled 4-20% faster end to end
near the break-even, where the either-or choice gains ~1%).

1. **Long-document QA, full run** (Dhruv). All 149 documents, the low-copy transport with stripes, and links
   whose goodput puts the break-even inside the 1k–16k range (roughly 3–6 Gbps), so the length decides the winner.
   `scripts/longqa_full.sh`: every format unshaped (the parts that do not depend on the link), then doc_text +
   doc_kv at 6 / 4 / 2 Gbps; an optional loaded pass checks the replay's assumption that answers slow like
   re-prefill. netem has not been checked above 2.5 Gbps, so `scripts/link_check.sh` runs first. analyze reports the
   latency / F1 trade-off with 95% bootstrap intervals over documents (paired against doc_text, overall and per
   length bucket), the confidence intervals the midterm report promised.
2. **Controller on long documents** (Yash). A by-length profile (each time part a function of document tokens), a
   receiver-load factor (given or estimated from replies), link-change detection and re-probing, a
   bucket-balanced held-out split, the replay in `analyze --longqa`, and `scripts/longqa_controller.sh` for the
   live run. Pilot replay: per-document headroom is ~1%; the better fixed format flips with link and load, and
   the by-length + load controller stays within 2% of it where the midterm controller misses by up to 14%.
3. **Changing link and load** (Yash). Simulated in `kvnet.dynsim` (analyze's fig13): the live estimators replayed
   on the pilot's held-out documents under a schedule of link and load changes. Over 21 schedules, the controller
   with jump detection and re-probing is 1.2% over one told the true conditions (worst 3.4%; answer tokens counted);
   always doc_text is 10% over (worst 23%), tuned once for the starting conditions 14% (worst 63%). Re-probing
   matters most: doc_text's payloads are too small to measure the link, so without it a controller that switched to
   text never sees the link recover (worst 12%). The sweep found no setting clearly better than the defaults (jump 2x,
   re-probe after 30 s, EWMA 0.3). Live version: `kvnet.agent --schedule n:bw:load,...` changes the link (the
   sender's own netem) and the receiver's load (a control frame; the receiver must allow it and only starts
   `kvnet.gpu_load`) between messages, by message position, so every policy meets the same conditions on the same
   documents. `scripts/longqa_dynamic.sh` runs a fixed pass (always-text, always-KV, oracle) and a controller pass;
   analyze `--longqa_dynamic` adds static and told replays and fig14.
4. **Size-matched random-span control** for the causal test (Yash + Soham). `kv_drop_random` (scattered) and
   `kv_drop_randspan` (one run) drop exactly as many positions as `kv_drop_critic`, from the Planner's and
   Refiner's prompts only, seeded per item; analyze pairs each with `kv_drop_critic`. The midterm showed dropping
   the Planner's prompt also raised the boxed share (59% -> 92%) but left the template at 63% (Critic's: 0%); the
   controls separate size (boxed share) from content (template).
5. **Transport** (Soham). The low-copy path is the agents' default (`--transport fast`; the scripts that reproduce
   midterm passes pin `codec`), pipelined on CUDA (`--pipeline auto`: the sender sends each layer once its GPU ->
   host copy lands, the receiver copies each layer to the GPU as its bytes arrive; records carry which side
   pipelined). `handoff_bench` measures the pipelined hand-off next to the others (analyze: "Pipelined hand-off"),
   `scripts/tcp_tune.sh` raises the buffer ceilings for 50 ms RTT, `RTT=50 scripts/bench_pass.sh` measures the
   hand-offs themselves at 50 ms (one stream vs striping; analyze: "Round-trip time"), and `scripts/link_check.sh` measures what netem
   actually delivers at 2-6 Gbps and 50 ms. Its CUDA path has not run on a GPU yet (the GPU self-test was only dry-run on CPU), so
   the final runs start with `scripts/selftest.sh all` on a host and freeze the transport after the benchmark.
6. Open from before: a per-message accuracy signal (the oracle's headroom is accuracy, and Jev is a hardness
   signal); >2 agents, ARC/MBPP. Future work for the report. Closed without a run: `--latent_space_realign` (for the
   text vs KV accuracy gap) is a no-op here. It maps output-embedding space to input-embedding space, and Qwen3-0.6B,
   1.7B and 4B tie the two matrices: on Qwen3-0.6B's weights the realignment matrix is the identity to 1e-7, so the
   gap cannot come from (or be closed by) it on these models.

## Cost and infrastructure notes

- AWS us-east-1, account quotas: On-Demand G = 8 vCPUs, Spot G = 8 vCPUs (2 machines each).
- Midterm run ≈ $10; the final session ≈ $150 (docs/experiments.md, section 4). Stopped machines cost ≈ $0.02/hr (disks). `scripts/aws.sh down` deletes them.
- g4dn capacity varies by zone; `scripts/aws.sh up` tries each zone until both machines fit in one.
