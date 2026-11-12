# Design record and next steps

Companion to [`README.md`](README.md): *why* the system looks the way it does, what changed from the
proposal, and what to do next. Task history with owners and dependencies: [`tasks.json`](tasks.json).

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
| Jev compared against random routing at the same fraction | Jev only gets credit if it beats chance. |
| Security | Receiver has no auth: binds loopback by default; on AWS the `kvnet` SG allows only intra-group traffic + SSH from the owner's IP. Frames are size-capped; decode validates dtype, shape and zstd frame size. |

## What changed from the proposal

- **Network matters less than hypothesized** for this model: text's cost is the sender *writing*
  reasoning (~50 s), not the receiver re-reading it. Full KV beats text above ~10 Mbps.
- **Text vs KV is written vs latent reasoning**, not one message in two encodings. Hence the
  KV-of-text format below.
- **Jev is a hardness signal, not a fidelity signal** (equal AUC on text).
- Controller and evaluation ended up built by Soham (originally Yash / Dhruv tasks).

## Next steps (after the midterm; owners as in the midterm report's plan)

Done before the midterm: KV-of-text (send state vs recompute), online bandwidth estimation, striping over
several TCP streams, receiver load on the hand-off, Qwen3-4B timing.

1. **Long-document QA, full run** (Dhruv): all 149 documents, the low-copy transport with stripes, and links
   whose goodput puts the break-even inside the 1k–16k range (roughly 3–6 Gbps), so the length decides the winner.
   Ready to run (branch `longqa-full-run`): `scripts/longqa_full.sh`, every format unshaped (the parts that do not
   depend on the link), then doc_text + doc_kv at 6 / 4 / 2 Gbps, ~2 h; optional loaded pass (analyze: "Receiver
   load on long documents", which checks the replay's assumption that answers slow like re-prefill). First
   `scripts/link_check.sh "6000:2 4000:2 2000:2"`: netem has not been checked above 2.5 Gbps.
2. **Controller on long documents** (Yash). Built (branch `controller-longqa`): a by-length profile (each time part
   a function of document tokens), a receiver-load factor (given or estimated from replies), link-change detection
   and re-probing, a bucket-balanced held-out split, the replay in `analyze --longqa`, and
   `scripts/longqa_controller.sh` for the live run (not run yet). Pilot replay: per-document headroom is ~1%; the
   better fixed format flips with link and load, and the by-length + load controller stays within 2% of it where
   the midterm controller misses by up to 14%. Refit the profile on the full run's fold 0, then run it live.
3. **Changing link and load** (Yash). Simulated (`kvnet.dynsim`, analyze's fig13): the live estimators replayed
   on the pilot's held-out documents under a schedule of link and load changes. Over 21 schedules, the controller
   with jump detection and re-probing is 1.2% over one told the true conditions (worst 3.4%; answer tokens counted);
   always doc_text is 10% over (worst 23%), tuned once for the starting conditions 14% (worst 63%). Re-probing
   matters most: doc_text's payloads are too small to measure the link, so without it a controller that switched to
   text never sees the link recover (worst 12%). The sweep found no setting clearly better than the defaults (jump 2x,
   re-probe after 30 s, EWMA 0.3). Live version built (branch `controller-live-dynamic`, loopback-tested):
   `kvnet.agent --schedule n:bw:load,...` changes the link (the sender's own netem) and the receiver's load (a
   control frame; the receiver must allow it and only starts `kvnet.gpu_load`) between messages, by message
   position, so every policy meets the same conditions on the same documents; `scripts/longqa_dynamic.sh` runs a
   fixed pass (always-text, always-KV, oracle) and a controller pass; analyze `--longqa_dynamic` adds static / told
   replays and fig14. ~25 min of AWS.
4. **Size-matched random-span control** for the causal test (Yash + Soham). Built (branch `random-span-control`):
   `kv_drop_random` (scattered) and `kv_drop_randspan` (one run) drop exactly as many positions as `kv_drop_critic`,
   from the Planner's and Refiner's prompts only, seeded per item; analyze pairs each with `kv_drop_critic`. The
   midterm showed dropping the Planner's prompt also raised the boxed share (59% -> 92%) but left the template at 63%
   (Critic's: 0%); the controls separate size (boxed share) from content (template). Run: README, ~87 min of AWS.
5. **Transport** (Soham). Built (branch `transport-pipeline`, CPU-tested; GPU timings need AWS): the low-copy path
   is the agents' default (`--transport fast`; the scripts that reproduce midterm passes pin `codec`), pipelined on
   CUDA (`--pipeline auto`: the sender sends each layer once its GPU -> host copy lands, the receiver copies each
   layer to the GPU as its bytes arrive; records carry which side pipelined), `handoff_bench` measures the pipelined
   hand-off next to the others (analyze: "Pipelined hand-off"), `scripts/tcp_tune.sh` raises the buffer ceilings
   for 50 ms RTT, and `scripts/link_check.sh` measures what netem actually delivers at 3-6 Gbps and 50 ms. Next, on
   AWS: `test_agent_transport --device cuda` (pipelined both sides), `bench_pass.sh`, `link_check.sh` with and
   without TUNE=1; then freeze it before the final runs.
6. Open from before: a per-message accuracy signal (the oracle's headroom is accuracy, and Jev is a hardness
   signal); >2 agents, ARC/MBPP. Future work for the report. Closed without a run: `--latent_space_realign` (for the
   text vs KV accuracy gap) is a no-op here. It maps output-embedding space to input-embedding space, and Qwen3-0.6B,
   1.7B and 4B tie the two matrices: on Qwen3-0.6B's weights the realignment matrix is the identity to 1e-7, so the
   gap cannot come from (or be closed by) it on these models.

## Next AWS session: the final runs, in order

Everything below is built and tested off AWS; none of it has run (PRs #9-#13, merged bottom-up). About 6 h of both
machines, ~$6. Each step is resumable; the commands print their plan first.

| # | what | command | ~min | needs |
|---|---|---|---|---|
| 0 | hosts up, iperf3, GPU check | `scripts/aws.sh up && scripts/aws.sh sync` | 15 | |
| 1 | transport on the GPU: the pipelined path's CUDA events and uploads (`test_fastkv_cuda`), then both agents pipelined with the same answers | `aws.sh ssh a 'cd kvnet && ~/.local/bin/uv run python -m kvnet.test_transport_codec && ~/.local/bin/uv run python -m kvnet.test_agent_transport --device cuda'` | 7 | |
| 2 | what netem delivers: 3-6 Gbps; 50 ms with and without tuning | `scripts/link_check.sh "6000:2 4000:2 2000:2 0:50 1000:50"`, then `TUNE=1 scripts/link_check.sh "0:50 1000:50"` | 12 | |
| 3 | send vs recompute with the pipelined hand-off (a new TAG: the midterm's run2 files stay as they are) | `TAG=final scripts/bench_pass.sh` | 45 | 1 |
| | *freeze the transport here (un-draft #11, or drop it)* | | | |
| 4 | long documents, all 149 | `STEPS="all links load" scripts/longqa_full.sh` (links from step 2) | 145 | 2, freeze |
| 5 | refit the long-document profile on its fold 0; commit; sync | `controller fit --compute results/aws/a/lqfull_bw0.jsonl --out profiles/qwen3-1.7b_t4_longqa_full.json` | 5 | 4 |
| 6 | controller live, fixed links, alone and loaded | `PROFILE=profiles/qwen3-1.7b_t4_longqa_full.json scripts/longqa_controller.sh 149 "0 4000"` | 30 | 5 |
| 7 | controller live, changing link and load | `PROFILE=profiles/qwen3-1.7b_t4_longqa_full.json scripts/longqa_dynamic.sh` | 25 | 5 |
| 8 | size-matched causal controls | `STEPS=causal CAUSAL_TAG=causal_ctl CAUSAL_FMTS=kv_full,kv_drop_critic,kv_drop_random,kv_drop_randspan scripts/midterm_pass.sh` | 87 | |
| 9 | pull; check the committed midterm files did not change; analyze into `results/final/`; stop the hosts | `scripts/aws.sh pull && git status results/aws` (only new files), `scripts/analyze_final.sh`, `scripts/aws.sh stop` | 10 | all |

Step 8 needs only the GPUs, not the link, so it can run while you analyze 4-7. A second model (e.g. Qwen3-4B: ~8 GB of fp16
weights fit a T4, though not next to a second copy, so skip its `load` step) repeats step 4 with
`MODEL=Qwen/Qwen3-4B TAG=lqfull4b STEPS="all links"`, analyzed on its own:
`LQ_TAG=lqfull4b OUT=results/final_4b scripts/analyze_final.sh` (analyze refuses to mix models).

## Cost and infrastructure notes

- AWS us-east-1, account quotas: On-Demand G = 8 vCPUs, Spot G = 8 vCPUs (2 machines each).
- Midterm run ≈ $10. Stopped machines cost ≈ $0.02/hr (disks). `scripts/aws.sh down` deletes them.
- g4dn capacity varies by zone; `scripts/aws.sh up` tries each zone until both machines fit in one.
