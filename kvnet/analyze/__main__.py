"""Results -> summary.md + figures. Every section is optional except the GSM8K core (--compute, --bw).

  uv run python -m kvnet.analyze --compute results/compute_*.jsonl --bw results/bw.jsonl --out results/midterm
  scripts/analyze_final.sh      (assembles every flag from the files that have been pulled)

e2e(item, fmt, link) = measured compute (sender gen + encode + decode + judger) + LinkModel.t(measured payload bytes).

  --compute, --bw   GSM8K core (gsm8k.py): per-format summary, link model, crossover, fig1-3, controller replay (fit on
                    even item ids, evaluated on odd ones; fig4); chain_* records add KV-of-text (fig5)
  --jev, --spot     Jev as a router (in the replay); spot check: measured e2e vs compute + link model
  --live            the controller live vs its replay on the same items (--profile: re-check against another profile)
  --bench, --iperf  send state vs recompute (handoff.py): break-even per context length (fig6), measured hand-offs
                    (fig7), pipelined hand-off, per-message replay and sweep (fig8), the two-panel midterm figure; bench
                    rows labelled "load" feed only the receiver-under-load section (fig12; --stress: the stressor's rate)
  --sustain         does the multi-stream rate hold, or was it burst credit (fig9)
  --causal          causal test of Critic-template copying (causal.py, fig11), per model; the final GSM8K passes, which
                    ran the variants with every other format
  --compute_seeds   the GSM8K passes again with other seeds (seeds.py): accuracy over draws, noise floor, paired tests
  --linkcheck       link_check.sh outputs: what each shaped link delivered, per pair;  --sustain_extra: the other pairs'
                    sustained rate
  --longqa          long-document QA (longqa.py): by length bucket and link (fig10), the controller replayed on it, and
                    simulated under changing link and load (kvnet.dynsim, fig13); loaded rows get their own section
  --longqa_extra    other long-document runs (HotpotQA, another model, another GPU): per set, the length table and its
                    replay, plus the replay with the --longqa set's profile (does a profile carry over?)
  --bench_extra     other machine pairs' handoff_bench runs: break-even per GPU and model, formula vs measured (fig16)
  --compute_extra   other models' GSM8K passes: accuracy per format and model, escalation per model
  --longqa_live     the controller live on long documents;  --longqa_dynamic: live under changing conditions (fig14)
  --longqa_drift    the same documents again before the live controller (session.sh drift)
summary.md opens with kvnet.verify's verdict when scripts/analyze_final.sh saved it (verify.txt in --out).
"""

import argparse
from pathlib import Path

from kvnet import dynsim
from kvnet.analyze import causal, gsm8k, handoff, longqa, seeds
from kvnet.analyze.common import CHAIN_STYLE, FAILED, STYLE, gpu_short, short
from kvnet.controller import LinkModel, load_jsonl


def main():
    p = argparse.ArgumentParser(prog="python -m kvnet.analyze", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compute", nargs="+", required=True)
    p.add_argument("--bw", required=True)
    p.add_argument("--jev", default=None, help="kvnet.jev output: per-item P(needs full fidelity) + call latency")
    p.add_argument("--spot", nargs="*", default=[], help="spot_check.sh outputs: measured e2e under netem")
    p.add_argument("--bench", nargs="*", default=[], help="kvnet.handoff_bench outputs (local and link rows, any hosts)")
    p.add_argument("--bench_extra", nargs="*", default=[],
                   help="kvnet.handoff_bench outputs of other machine pairs (GPUs): the across-GPUs section")
    p.add_argument("--compute_seeds", nargs="*", default=[],
                   help="the GSM8K passes again with other seeds (*_s<seed>_{a,b}.jsonl, any model): accuracy over draws")
    p.add_argument("--linkcheck", nargs="*", default=[],
                   help="scripts/link_check.sh outputs (linkcheck[_tuned]_bw<bw>_rtt<rtt>_P<n>.json), any pair: what netem delivered")
    p.add_argument("--sustain_extra", nargs="*", default=[], help="the other machine pairs' iperf_sustain_P8.json (sustained bandwidth)")
    p.add_argument("--compute_extra", nargs="*", default=[],
                   help="GSM8K passes of other models (measure.sh STEPS=gsm8k MODEL=...): the across-models section")
    p.add_argument("--live", nargs="*", default=[], help="kvnet.agent --policy cost outputs (scripts/controller_check.sh)")
    p.add_argument("--profile", default=None, help="live section: controller profile to re-check against (default: the one the live records name)")
    p.add_argument("--iperf", nargs="*", default=[], help="iperf3 -J outputs: unshaped multi-stream goodput")
    p.add_argument("--causal", nargs="*", default=[], help="compute_pass.sh outputs of kv_full,kv_drop_* (one comma group)")
    p.add_argument("--stress", nargs="*", default=[], help="kvnet.gpu_load throughput logs (receiver-under-load section)")
    p.add_argument("--sustain", default=None, help="iperf3 -P 8 -t 300 -i 10 -J output: does the multi-stream rate hold?")
    p.add_argument("--longqa", nargs="*", default=[], help="kvnet.agent --task longqa outputs (long-document workload)")
    p.add_argument("--f1_tol", type=float, default=0.05, help="longqa per-message choice: formats within this F1 of the best")
    p.add_argument("--longqa_extra", nargs="*", default=[],
                   help="more kvnet.agent --task longqa outputs: other datasets (--lq_subset) or models, one section each")
    p.add_argument("--longqa_live", nargs="*", default=[], help="scripts/longqa_controller.sh outputs (controller live, long documents)")
    p.add_argument("--longqa_drift", nargs="*", default=[],
                   help="session.sh drift outputs (lqdrift_bw*.jsonl, any pair): the same documents again before the live controller")
    p.add_argument("--longqa_dynamic", nargs="*", default=[],
                   help="scripts/longqa_dynamic.sh outputs (fixed + cost passes under one --schedule)")
    p.add_argument("--lq_gbps", type=float, nargs="+", default=[1, 2, 3, 5, 10, 20], help="longqa controller replay: link goodputs")
    p.add_argument("--lq_loads", type=float, nargs="+", default=[1.0, 1.9],
                   help="longqa controller replay: receiver slowdowns for sets without a loaded pass of their own or the primary "
                        "set's (1.9 = the midterm's re-prefill slowdown next to kvnet.gpu_load); measured ones replace them")  # fmt: skip
    p.add_argument("--lq_schedule", default=dynsim.DEFAULT_SCHEDULE,
                   help="longqa: link and load changes for the simulated run, n:gbps:load-factor,... (kvnet.dynsim; not the live --schedule)")
    p.add_argument("--lq_tokenizer", default=None,
                   help="longqa simulation: count answer tokens for records without n_answer_tokens (e.g. Qwen/Qwen3-0.6B)")
    p.add_argument("--out", default="results/midterm")
    p.add_argument("--acc_tol", type=float, nargs="+", default=[0.0, 0.1, 0.2, 1.0], help="replay each; figure uses the 3rd")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recs = [r for r in load_jsonl(*args.compute) if r["item_id"] > 0 and not r.get("oom")]  # item 0 = CUDA warmup
    link = LinkModel(load_jsonl(args.bw))
    fmts = [f for f in STYLE if f in {r["fmt"] for r in recs}]
    by = {(r["fmt"], r["item_id"]): r for r in recs}
    items = sorted({i for (_, i) in by if all((f, i) in by for f in fmts)})  # items every format finished
    rtts = sorted({rtt for (_, rtt) in link.fit})
    bws = sorted({bw for (bw, _) in link.fit if bw > 0})
    if min(items) == 1:  # the midterm's pass (items from 1), worded as in the midterm report
        md = [f"# Midterm results\n\nQwen3-1.7B fp16, 2x g4dn.xlarge (T4), GSM8K test items 1-{max(items)} "
              f"({len(items)} items finished by every format; item 0 dropped as warmup).\n"]  # fmt: skip
    else:
        gpus = sorted({gpu_short(r.get("gpu")) for r in recs})
        md = [f"# Results\n\n{short(recs[0]['model'])}, 2x {'/'.join(gpus)}, GSM8K test items {min(items)}-{max(items)} "
              f"({len(items)} items finished by every format; each run's warmup item 0 dropped).\n"]  # fmt: skip
    checked = out / "verify.txt"  # scripts/analyze_final.sh saves kvnet.verify's report here first
    if checked.exists() and (last := checked.read_text().strip().splitlines()[-1:]):
        bad = not last[0].startswith("0 problem")
        md.append(f"kvnet.verify on the raw files: {last[0]} (verify.txt)" + (": sections over the files it lists are incomplete.\n" if bad else ".\n"))

    gsm8k.summary_table(md, by, fmts, items)
    gsm8k.link_table(md, link)
    gsm8k.crossover_table(md, by, fmts, items)
    gsm8k.latency_figure(out, by, fmts, items, link, bws, rtts)
    gsm8k.accuracy_figure(out, by, fmts, items)
    gsm8k.breakdown_figure(out, by, fmts, items, link, bws, rtts)
    prof = gsm8k.controller_replay(md, out, by, fmts, items, link, bws, rtts, args.jev, args.acc_tol)
    gsm8k.spot_section(md, by, link, args.spot)
    chain = [f for f in CHAIN_STYLE if f in {r["fmt"] for r in recs}]
    if {"chain_text", "chain_kv"} <= set(chain):
        gsm8k.kv_of_text(md, out, by, chain, link, rtts, args.spot)
    gsm8k.accuracy_audit(md, by, fmts, items)
    gsm8k.escalation_section(md, out, by, fmts, items, link, bws, rtts[0], prof, args.acc_tol[min(2, len(args.acc_tol) - 1)])

    handoff.sections(md, out, recs, by, items, fmts, link, bws, rtts, args.bench, args.iperf, args.stress)
    if args.bench_extra:
        handoff.across_gpus_section(md, out, load_jsonl(*args.bench, *args.bench_extra))
    if args.compute_extra:
        gsm8k.across_models_section(md, recs, load_jsonl(*args.compute_extra))

    gsm8k.network_share(md, by, items, fmts, link, rtts[0])
    causal_recs = [r for r in load_jsonl(*args.causal) if r["item_id"] > 0 and not r.get("oom")]  # every model's
    primary = recs[0]["model"]
    if args.live:  # replay lookups for kv_drop_* picks: the primary model's causal rows (item ids repeat across models)
        gsm8k.controller_live_section(md, load_jsonl(*args.live), by, link, fmts, prof,
                                      [r for r in causal_recs if r["model"] == primary], args.profile)
    gsm8k.transport_agreement(md, by, load_jsonl(*args.live) if args.live else [], load_jsonl(*args.spot) if args.spot else [])
    if args.sustain:
        handoff.sustain_section(md, out, args.sustain)
    handoff.sustain_extra(md, args.sustain_extra)
    handoff.linkcheck_section(md, args.linkcheck)
    if args.causal:
        same = set(args.causal) <= set(args.compute) | set(args.compute_extra)  # the variants ran inside the GSM8K passes
        causal.causal_section(md, causal_recs, by, out, same_pass=same, primary=primary)
    if args.compute_seeds:  # the same passes with other seeds: accuracy averaged over draws, and the noise floor
        seeds.seeds_section(md, recs + load_jsonl(*args.compute_extra) + load_jsonl(*args.compute_seeds), by, prof, link, bws,
                            rtts[0], args.acc_tol)  # fmt: skip

    longqa.sections(md, out, args)

    if FAILED:
        md.append(f"\n## Sections that failed\n\n{', '.join(FAILED)}: see the notes above and the tracebacks on stderr.")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if FAILED:
        raise SystemExit(f"{len(FAILED)} section(s) failed: {', '.join(FAILED)} (every other section was written)")


if __name__ == "__main__":
    main()
