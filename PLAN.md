# Build plan: network-aware KV transport (2 agents)

## Core idea
LatentMAS already passes HF `past_key_values` between agents **in one process** (`methods/latent_mas.py`, `models.py:generate_latent_batch`). We cut it at the agent boundary:

```
Machine A (Planner)                         Machine B (Judger)
LatentMAS prompt -> latent steps / text     recv -> decode codec -> generate answer
   |                                          ^
   +-> controller.choose() -> codec.encode -> TCP ---(tc netem: bw, rtt)---+
```

Everything else (prompts, GSM8K loader, answer grading, latent realign) = reuse LatentMAS as-is.

## Repo layout (keep it this small)
| file | owner | what |
|---|---|---|
| `third_party/LatentMAS` | — | git submodule, untouched |
| `kvnet/codec.py` | Soham | `encode(msg, fmt) -> bytes`, `decode(bytes) -> past_kv or text` |
| `kvnet/transport.py` | Soham | TCP length-prefixed frames, timestamps both ends |
| `kvnet/agent.py` | Soham | `--role sender\|receiver`, loads model, runs one GSM8K item per msg |
| `kvnet/controller.py` | Yash | `choose(features, net) -> fmt`; baselines + cost model + Jev slot |
| `kvnet/sweep.py` + `plots.py` | Dhruv | drive sweeps, write JSONL, figures |
| `scripts/netem.sh` | Soham | `tc qdisc` bw/delay on receiver NIC |

## Formats (codec)
1. `text` — sender decodes reasoning, receiver re-prefills (text_mas path)
2. `kv_full` — raw cache tensors, native dtype (LatentMAS path)
3. `kv_int8` / `kv_int4` — per-token-per-head quant (reuse `quantize()` from HW1 server)
4. `kv_latent_only` — keep only latent-step KV (LatentMAS `--latent_only` already does this; = "latent compression" Minlan asked for)
5. `kv_topk` — sinks + most-attended + recent (SnapKV-style; last 8 keys proxy for queries — sender never sees judger queries)
- each KV format optionally + zstd (lossless) — flag, not a separate format

Sanity check: `kv_full` must give identical judger output to in-process LatentMAS (greedy). That test = the infra's correctness gate.

## Shared contract (integration point for all 3)
One JSONL line per message, written by **sender** (holds t_encode/t_xfer; receiver replies with answer + its timings → no cross-machine clocks):
```
{item_id, task, model, fmt, bw_mbps, rtt_ms, n_ctx_tokens, payload_bytes,
 t_sender_gen, t_encode, t_xfer, t_decode, t_recv_gen, t_e2e,
 correct, pred, gold, answer, controller}
```
Yash reads it to fit the cost model. Dhruv reads it to plot. Nobody touches the other's code.

## Hardware
- **AWS** (credits). 2× `g4dn.xlarge` (1× T4 16 GB, 4 vCPU, ~$0.53/hr on-demand), Deep Learning AMI (PyTorch, Ubuntu) → drivers + torch preinstalled, full root for `tc`.
- Placement: same region, same security group (allow TCP port for transport between the 2). Optional later: 2nd region for a real WAN data point.
- **Quota (requested 2026-10-09, us-east-1, PENDING):** On-Demand G = 8, G Spot = 8. Per cs243-site `infra.md`: new accounts can wait days–weeks.
- Per `infra.md`: AMI "Deep Learning OSS Nvidia Driver AMI" (Ubuntu), 100 GiB disk, security group w/ All-traffic inbound from itself. Spot for sweeps, on-demand for demos.
- Stop instances when idle; ~$1/hr for the pair.
- GPU: T4 = AWS's cheapest/slowest NVIDIA instance → matches Minlan's "cheaper GPUs" note. AWS NICs are fast (up to 25 Gbps), so the "slow network" comes from `tc netem` caps, not the hardware.
- Model: **Qwen3-1.7B** fp16 (~3.4 GB) main; **Qwen3-0.6B** for dev + second data point. Same Qwen3 family LatentMAS supports (realign matrix works).
  - Both: 28 layers × 8 KV heads × 128 dim → **112 KB/token** fp16. Big KV relative to compute → network cost dominates sooner = the problem we want to expose. 2k tokens ≈ 230 MB.
  - Caveat: slower GPU makes recompute (text) *more* expensive → helps KV. Slow network hurts KV. Crossover bw ≈ KV_bytes_per_token / prefill_s_per_token, so we report both GPU + bw.
- Dev loop: both roles on 1 machine over loopback, Qwen3-0.6B, CPU/MPS OK.

## Expected headline result (what midterm figure shows)
KV beats text when `payload/bw < (sender_gen_text - sender_gen_latent) + (recv_gen_text - recv_gen_kv)`. T4 loopback run: text's big cost is the **sender generating text** (8–13 s) not receiver prefill; KV msg ~0.23 MB/token in fp32 (Mac). Plot E2E latency vs bandwidth (10 Mbps → 10 Gbps), one line per format, crossover marked. Second panel: accuracy per format.

## Phases + estimates
1. Local loopback, `text` + `kv_fp16`, parity test passes — ~1 day
2. Remaining codecs + JSONL record — ~0.5 day
3. 2 VMs + netem script + one real cross-machine run — ~0.5 day
4. Controller stub (always-text, always-kv, cost model) — ~0.5 day (then Yash owns)
5. Sweep + plot stub producing midterm figure — ~0.5 day (then Dhruv owns)

Total infra ≈ 3 days solo, then the other two only extend their files.

## Unresolved questions
1. ~~GPUs~~ → AWS g4dn.xlarge ×2 (decided).
2. ~~Model~~ → Qwen3-1.7B main, Qwen3-0.6B dev (decided).
3. ~~Jev~~ → have access. Cost-model controller = baseline; Jev = 2nd controller, call latency counted in E2E (decided).
4. ~~Task~~ → GSM8K only for midterm (decided).

## Risks
- T4 has no native bf16; LatentMAS loads bf16 on CUDA → slow on T4. Likely need fp16 load for T7 (check LatentMAS quality in fp16).
- `t_xfer` measured sender-side (send → ack) = one-way + ~RTT/2. Subtract measured RTT when reporting.
