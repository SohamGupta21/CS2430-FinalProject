# Final report outline (draft)

Sources: `results/midterm/summary.md`, README "Known limitations". Numbers are midterm; swap in final runs (PLAN.md) where marked [final].

## 1. Intro
- Multi-agent LLMs hand off state: text (receiver re-prefills) vs KV cache (bytes on the wire).
- Question: when does sending state beat recomputing it, and can a per-message controller pick?
- Contributions: measured trade-off across links/lengths/load; low-copy + striped transport; cost-model controller (replay + live).

## 2. Setup
- Qwen3-1.7B fp16 (Qwen3-4B timing), 2x g4dn.xlarge T4, tc netem links (10 Mbps–2.5 Gbps, RTT 2/50 ms), measured goodput table.
- Workloads: GSM8K (99 items, LatentMAS Planner/Critic/Refiner/Judger); LongBench-E multifieldqa_en (19-doc pilot; 149 [final]).
- Formats: text, kv_full/int8/int4/topk/latent_only, KV-of-text chain_text/chain_kv/chain_kv_int8, doc_text/doc_kv.

## 3. Cost of each format (GSM8K)
- Accuracy vs payload (fig2): text 0.89, kv_full 0.78, kv_topk 0.88, kv_latent_only 0.85 @1.6 MB.
- Crossover bw* vs text: 0.3–9.7 Mbps; network share of e2e (≤4% at 1 Gbps).
- Caveat: text vs KV = written vs latent reasoning; KV-of-text isolates pure network trade-off [final: chain_* run].

## 4. Send state vs recompute per context length
- Re-prefill vs codec vs low-copy vs zero-copy, 256–16k tokens (fig6); fitted cost model.
- Where the codec's time goes; low-copy cuts E+D ~8x.
- Measured cross-machine hand-offs, prediction error ≤4% (fig7); striping ~20 Gbps; sustained 17.6 Gbps (fig9).
- Break-even: 1.7B needs ≥~5–20 Gbps; 4B wins from ~3.3 Gbps.

## 5. Receiver load
- Re-prefill 1.9x slower under load, low-copy ~1.05x; break-even halves (fig12).

## 6. Controller
- Replay (fig4): cost@tol, jev, random, oracle; jev fidelity AUC 0.63–0.71 ≈ random baseline.
- Per-message vs fixed (fig8): gains only 3.5–6 Gbps, ≤9%.
- Live: online link estimate, agreement with known-link picks, overhead.
- Long docs: by-length profile, load factor, link change [final: longqa_controller, longqa_dynamic].

## 7. Long-document QA (fig10)
- notes vs doc_text vs doc_kv(noinstr), F1/EM by length; winner by length [final: 149 docs, 6/4/2 Gbps].

## 8. Causal test (fig11)
- Dropping Critic prompt span: boxed 59%→96%, but Planner control 59%→92% → not Critic-specific.

## 9. Limitations (from README)
- Same model both agents; 2 agents only.
- GSM8K accuracy ±8 pts (99 items); long-doc QA pilot only.
- Receiver load measured for hand-off alone; controller replay models it; live run pending.
- Dynamic links/load simulated (`kvnet.dynsim`) with controller's own cost model: can't test that model.
- Replay told link speed; GSM8K KV length varies little, so choices track bandwidth; long-doc oracle headroom ~1%.
- Text vs KV conflates written vs latent reasoning.
- Sampling temp 0.6, seeded.

## 10. Related work, conclusion
- LatentMAS, KV compression/transfer (CacheGen etc.), disaggregated prefill.
- Takeaway: KV wins only on fast links / long contexts / loaded receivers; transport copies matter more than codec size.
