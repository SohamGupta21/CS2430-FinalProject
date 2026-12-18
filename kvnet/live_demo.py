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


def decision(speed, observe=False):
    """Rank one held-out document using its run's T4 profile and a supplied link estimate."""
    if not 0.25 <= speed <= 20:
        raise ValueError("Link speed must be between 0.25 and 20 Gbps.")
    root = Path(__file__).resolve().parents[1]
    profile, _, _ = ctl.load_profile(root / "results/ext_raw/a/qwen3-1.7b_t4_longqa_ext.json")
    n, budget, latency = 1301, 0.05, 0.002
    choices = ["doc_text", "doc_kv", "doc_kv_int8", "doc_kv_int4", "doc_kv_topk", "notes"]
    link = ctl.OnlineLink(jump=2)
    link.observe(0, latency)
    probe_bytes = 1 << 20
    link.seed(probe_bytes, latency + 8 * probe_bytes / (speed * 1e9))
    controller = ctl.Controller(profile, link, budget, choices=choices)
    before, details = controller.choose(n)
    winner = before
    sample = None
    if observe:
        payload = profile.fmts[before].payload(n)
        elapsed = latency + 8 * payload / 2e9
        controller.observe(payload, elapsed)
        winner, details = controller.choose(n)
        sample = {"bytes": payload, "seconds": elapsed, "previous": before}
    rows = []
    for fmt in choices:
        fit = profile.fmts[fmt]
        total = details["pred_e2e"].get(fmt)
        rows.append({"fmt": fmt, "f1": fit.acc, "total": total, "compute": fit.compute(n, 1.0),
                     "transfer": link.t(fit.payload(n))})
    return {"winner": winner, "rows": rows, "cutoff": max(r["f1"] for r in rows) - budget,
            "estimate": link.goodput * 8 / 1e9, "sample": sample}


class LiveHandler(Handler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/decision":
            params = parse_qs(url.query)
            try:
                result = decision(float(params.get("speed", ["12"])[0]), params.get("observe") == ["1"])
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
