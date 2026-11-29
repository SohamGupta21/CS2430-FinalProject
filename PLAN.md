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

## Next steps (ranked)

1. **KV-of-text format** — *implemented as `kv_text` (T12); needs a compute pass on AWS*: sender writes text as now, ships the KV cache of that text; Judger
   skips prefill. Same answers as text by construction → isolates the pure send-state vs recompute
   trade-off (the CacheGen/Mooncake question in an agent setting).
2. **`--latent_space_realign`** (LatentMAS option): may close the text vs KV accuracy gap on small models.
3. **Larger TCP buffers / parallel streams** for 50 ms RTT (`net.ipv4.tcp_wmem`), where goodput caps ~500 Mbps.
4. **Online bandwidth estimation** in the controller (EWMA of observed goodput) instead of a given link speed.
5. **Better per-message signal:** oracle routing reaches 0.94 accuracy at 21–30 s; ask Jev a
   *format-specific* question, or use the Judger's early-token confidence.
6. **Scale:** receiver load, >2 agents, ARC/MBPP, Qwen3-4B (fits a T4 in fp16).

## Cost and infrastructure notes

- AWS us-east-1, account quotas: On-Demand G = 8 vCPUs, Spot G = 8 vCPUs (2 machines each).
- Midterm run ≈ $10. Stopped machines cost ≈ $0.02/hr (disks). `scripts/aws.sh down` deletes them.
- g4dn capacity varies by zone; `scripts/aws.sh up` tries each zone until both machines fit in one.
