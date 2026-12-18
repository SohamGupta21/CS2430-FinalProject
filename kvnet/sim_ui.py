"""Local browser controls for the measured two-format document simulator."""
import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from kvnet import controller, dynsim

ROOT = Path(__file__).resolve().parents[1]
GPU_DIRS = {"T4": "final_raw", "L4": "final_raw_l4", "L40S": "final_raw_l40s"}


def simulate(query):
    def value(key, default):
        return query.get(key, [str(default)])[0]

    def number(key, default, low, high, convert=float):
        n = convert(value(key, default))
        if not math.isfinite(n) or not low <= n <= high:
            raise ValueError(f"{key} must be between {low} and {high}")
        return n

    gpu = value("gpu", "T4")
    if gpu not in GPU_DIRS:
        raise ValueError("Unknown GPU")
    schedule = [(number(f"n{i}", 20, 1, 100, int),
                 number(f"bw{i}", bw, 0.01, 100),
                 number(f"load{i}", load, 0.25, 8))
                for i, bw, load in [(1, 10, 1), (2, 2, 1.9)]]
    raw = controller.load_jsonl(str(ROOT / "results" / GPU_DIRS[gpu] / "a/lqfull_bw0.jsonl"))
    controller.register_docs(raw)
    world, runs, summary = dynsim.compare(
        [r for r in raw if not r.get("oom")], schedule,
        rtt_s=number("rtt", 2, 0.01, 500) / 1000,
        noise=number("noise", 0.1, 0, 1), seed=number("seed", 0, 0, 100000, int))
    names = {"Adaptive": "online + jump + reprobe", "Always IDs": "always doc_text",
             "Always cache": "always doc_kv", "Oracle": "oracle"}
    return {"gpu": gpu, "docs": len(world.test), "split": schedule[0][0],
            "times": {label: summary[key]["total"] for label, key in names.items()},
            "rows": runs[names["Adaptive"]]}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            body = Path(__file__).with_name("sim_ui.html").read_bytes()
            mime = "text/html; charset=utf-8"
        elif url.path == "/run":
            try:
                body = json.dumps(simulate(parse_qs(url.query)), allow_nan=False).encode()
            except ValueError as exc:
                self.send_error(400, str(exc))
                return
            mime = "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    port = parser.parse_args().port
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"KVNet simulator at http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
