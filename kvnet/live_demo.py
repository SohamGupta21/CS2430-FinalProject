"""Run one real LatentMAS hand-off locally, using the same agent path as the parity test."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from http.server import HTTPServer
from pathlib import Path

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


class LiveHandler(Handler):
    def do_GET(self):
        if self.path == "/simulation":
            self.path = "/"
            return super().do_GET()
        if self.path != "/":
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
