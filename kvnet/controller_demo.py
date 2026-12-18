"""Local, deterministic replay of production controller decisions and feedback."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from kvnet import controller as ctl


class SimulatedLink:
    """Clock and probe transport used by the production stale-link check."""
    def __init__(self, latency):
        self.now = 0.0
        self.latency = latency
        self.gbps = 0.0

    def transfer_time(self, size):
        return self.latency + 8 * size / (self.gbps * 1e9)

    def probe(self, size):
        duration = self.transfer_time(size)
        self.now += duration
        return duration


def decision(speed, *, n=1301, budget=0.05, prefill=1.0, gpu="T4", calibrate=False, history=()):
    """Rank one held-out document using its run's T4 profile and a supplied link estimate."""
    if not 0.25 <= speed <= 20:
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
    wire = SimulatedLink(latency)
    link = ctl.OnlineLink(jump=2, clock=lambda: wire.now)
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
    if len(history) > 60:
        raise ValueError("Reset after 60 hand-offs.")
    for world_speed, world_prefill, idle in history:
        if not (0.25 <= world_speed <= 20 and 1 <= world_prefill <= 4 and 0 <= idle <= 300):
            raise ValueError("Invalid world conditions.")
        wire.gbps = world_speed
        wire.now += idle
        initial_estimate = link.goodput * 8 / 1e9
        start = wire.now
        controller.reprobe(wire, 30)
        probe_ms = (wire.now - start) * 1000
        before, choice = controller.choose(n)
        fit = profile.fmts[before]
        payload = fit.payload(n)
        elapsed = wire.transfer_time(payload)
        wire.now += elapsed + fit.compute(n, (world_prefill, 1.0))
        pre, answer = fit.receiver_parts(n, None)
        receiver_pre = pre * world_prefill
        estimate_before = link.goodput * 8 / 1e9
        load_before = online_load.factor
        controller.observe(payload, elapsed, {"fmt": before, "task": "longqa", "doc_tokens": n,
                           "t_recv_prefill": receiver_pre, "t_recv_gen": receiver_pre + answer})
        trace.append({"fmt": before, "bytes": payload, "seconds": elapsed, "actual": world_speed,
                      "prior": initial_estimate, "probe_ms": probe_ms, "world_prefill": world_prefill,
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


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/decision":
            params = parse_qs(url.query)
            try:
                def val(name, default):
                    return params.get(name, [default])[0]
                result = decision(float(val("speed", 12)),
                                  n=int(val("tokens", 1301)), budget=float(val("budget", .05)),
                                  prefill=float(val("load", 1)),
                                  gpu=val("gpu", "T4"), calibrate=val("calibrate", "0") == "1",
                                  history=[tuple(map(float, step.split(":"))) for step in
                                           val("history", "").split(",") if step])
            except ValueError as exc:
                return self.send_error(400, str(exc))
            return self.respond(json.dumps(result, allow_nan=False).encode(), "application/json")
        if self.path == "/":
            return self.respond(Path(__file__).with_name("decision.html").read_bytes(), "text/html; charset=utf-8")
        self.send_error(404)

    def respond(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 8765), DemoHandler) as server:
        server.serve_forever()
