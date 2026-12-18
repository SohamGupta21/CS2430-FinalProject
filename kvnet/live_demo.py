"""Run one real LatentMAS hand-off locally, using the same agent path as the parity test."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from http.server import HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from kvnet import controller as ctl

from kvnet.sim_ui import Handler

QUESTION = "A box has 6 red pencils and 4 blue pencils. How many pencils are in the box?"
MODEL = "Qwen/Qwen3-0.6B"


def handoff():
    import torch
    from kvnet import agent, transport

    args = agent.parse_args(["--role", "sender", "--model_name", MODEL, "--fmt", "kv_full",
                             "--judge_tokens", "128", "--stripes", "1"])
    if torch.backends.mps.is_available():
        args.device = "mps"
    model = agent.load_model(args)
    with transport.listen(0) as server, ThreadPoolExecutor(max_workers=1) as executor:
        args.host, args.port = server.getsockname()
        receiver = executor.submit(agent.serve, model, args, server)
        with transport.connect(args.host, args.port) as sock:
            wire = agent.Wire(sock, args)
            try:
                row, = list(agent.run_sender(model, args, wire, [(0, {"question": QUESTION, "gold": "10"})]))
            finally:
                wire.close()
        receiver.result()
    return {**row, "device": args.device}


def decision(speed, observe=False, *, n=1301, budget=0.05, prefill=1.0, actual=2.0, gpu="T4", calibrate=False, history=()):
    """Rank one held-out document using its run's T4 profile and a supplied link estimate."""
    if not 0.25 <= speed <= 20 or not 0.25 <= actual <= 20:
        raise ValueError("Link speed must be between 0.25 and 20 Gbps.")
    if not (1000 <= n <= 16000 and 0 <= budget <= 1 and 1 <= prefill <= 4):
        raise ValueError("Document length, quality budget or prefill load is out of range.")
    if gpu not in ("T4", "L4", "L40S"):
        raise ValueError("Unknown device pair")
    root = Path(__file__).resolve().parents[1]
    profile, _, _ = ctl.load_profile(root / "results/ext_raw/a/qwen3-1.7b_t4_longqa_ext.json")
    latency = 0.002
    load = (prefill, 1.0)
    choices = ["doc_text", "doc_kv", "doc_kv_int8", "doc_kv_int4", "doc_kv_topk", "notes"]
    link = ctl.OnlineLink(jump=2)
    link.observe(0, latency)
    probe_bytes = 1 << 20
    link.seed(probe_bytes, latency + 8 * probe_bytes / (speed * 1e9))
    controller = ctl.Controller(profile, link, budget, load=load, choices=choices)
    calibration = None
    if calibrate and gpu != "T4":
        prior_fmt, prior = controller.choose(n)
        path = root / f"results/ext_raw_{gpu.lower()}/a/extlqcal_calib.jsonl"
        measured = [r for r in ctl.load_jsonl(str(path)) if r["item_id"] > 0 and not r.get("oom")]
        profile, factors = ctl.calibrated(profile, measured)
        controller.profile = profile
        tuned, pred = controller.choose(n)
        calibration = {"prior": prior_fmt, "prior_s": prior["pred_e2e"][prior_fmt],
                       "tuned": tuned, "tuned_s": pred["pred_e2e"][tuned],
                       "items": len({r["item_id"] for r in measured}), "formats": list(factors)}

    online_load = ctl.OnlineLoad()
    online_load.ratio = prefill
    controller.load = online_load
    trace = []
    samples = list(history) + ([(actual, prefill)] if observe else [])
    if len(samples) > 60:
        raise ValueError("Reset after 60 hand-offs.")
    for world_speed, world_prefill in samples:
        if not (0.25 <= world_speed <= 20 and 1 <= world_prefill <= 4):
            raise ValueError("Invalid world conditions.")
        before, choice = controller.choose(n)
        fit = profile.fmts[before]
        payload = fit.payload(n)
        elapsed = latency + 8 * payload / (world_speed * 1e9)
        pre, answer = fit.receiver_parts(n, None)
        receiver_pre = pre * world_prefill
        estimate_before = link.goodput * 8 / 1e9
        load_before = online_load.factor
        controller.observe(payload, elapsed, {"fmt": before, "task": "longqa", "doc_tokens": n,
                           "t_recv_prefill": receiver_pre, "t_recv_gen": receiver_pre + answer})
        trace.append({"fmt": before, "bytes": payload, "seconds": elapsed, "actual": world_speed,
                      "before": estimate_before, "after": link.goodput * 8 / 1e9,
                      "load_before": load_before, "load_after": online_load.factor,
                      "predicted": choice["pred_e2e"][before]})
    winner, details = controller.choose(n)
    load = online_load.factors
    rows = []
    for fmt in choices:
        fit = profile.fmts[fmt]
        total = details["pred_e2e"].get(fmt)
        rows.append({"fmt": fmt, "f1": fit.acc, "total": total, "compute": fit.compute(n, load),
                     "transfer": link.t(fit.payload(n))})
    return {"winner": winner, "rows": rows, "cutoff": max(r["f1"] for r in rows) - budget,
            "estimate": link.goodput * 8 / 1e9, "trace": trace, "prefill_estimate": online_load.factor, "calibration": calibration}


class LiveHandler(Handler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/decision":
            params = parse_qs(url.query)
            try:
                def val(name, default):
                    return params.get(name, [default])[0]
                result = decision(float(val("speed", 12)), val("observe", "0") == "1",
                                  n=int(val("tokens", 1301)), budget=float(val("budget", .05)),
                                  prefill=float(val("load", 1)), actual=float(val("actual", 2)),
                                  gpu=val("gpu", "T4"), calibrate=val("calibrate", "0") == "1",
                                  history=[tuple(map(float, step.split(":"))) for step in
                                           val("history", "").split(",") if step])
            except ValueError as exc:
                return self.send_error(400, str(exc))
            return self.respond(json.dumps(result, allow_nan=False).encode(), "application/json")
        if self.path == "/":
            return self.respond(Path(__file__).with_name("decision.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/simulation":
            self.path = "/"
            return super().do_GET()
        if self.path != "/live":
            return super().do_GET()
        page = Path(__file__).with_name("live_demo.html").read_text().replace("{{QUESTION}}", QUESTION)
        self.respond(page.encode(), "text/html; charset=utf-8")

    def respond(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/handoff":
            return self.send_error(404)
        if self.headers.get("X-KVNet-Demo") != "run":
            return self.send_error(403)
        try:
            run = subprocess.run([sys.executable, "-m", "kvnet.live_demo", "--worker"],
                                 capture_output=True, text=True, timeout=180, check=True)
            result = next(line.removeprefix("KVNET_RESULT ") for line in reversed(run.stdout.splitlines())
                          if line.startswith("KVNET_RESULT "))
        except (subprocess.SubprocessError, StopIteration) as exc:
            print(getattr(exc, "stderr", "") or str(exc), file=sys.stderr, flush=True)
            return self.send_error(500, "Local agent run failed. See the server log.")
        self.respond(result.encode(), "application/json")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        print("KVNET_RESULT", json.dumps(handoff(), allow_nan=False))
    else:
        with HTTPServer(("127.0.0.1", 8765), LiveHandler) as server:
            server.serve_forever()
