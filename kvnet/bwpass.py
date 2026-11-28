"""Transfer-time sweep: real TCP sends of fixed sizes over the current (netem-shaped) link.

  receiver host: uv run python -m kvnet.bwpass sink --bind 0.0.0.0
  sender host  : uv run python -m kvnet.bwpass probe --host <B> --bw_mbps 100 --rtt_ms 2 --out results/bw.jsonl

t_xfer is measured exactly like kvnet.agent (send -> ack), so it drops into the e2e composition directly.
"""

import argparse
import json

from kvnet import records, transport

SIZES = (2_000, 500_000, 2_000_000, 8_000_000, 32_000_000, 64_000_000, 128_000_000)  # text msg .. 2x kv_full
REPS = 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["sink", "probe"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5700)
    p.add_argument("--bw_mbps", type=float)
    p.add_argument("--rtt_ms", type=float)
    p.add_argument("--out", default="results/bw.jsonl")
    args = p.parse_args()
    if args.role == "sink":
        srv = transport.listen(args.port, args.bind)
        while True:
            conn, _ = srv.accept()
            transport.keepalive(conn)
            with conn:
                try:
                    while True:
                        transport.recv(conn)
                except ConnectionError:
                    pass
    with transport.connect(args.host, args.port) as sock, records.open_append(args.out) as f:
        transport.send(sock, {}, bytes(1_000_000))  # warm the connection (TCP slow start) once
        for size in SIZES:
            payload = bytes(size)
            for rep in range(REPS):
                t = transport.send(sock, {}, payload)
                f.write(json.dumps({"bw_mbps": args.bw_mbps, "rtt_ms": args.rtt_ms, "bytes": size, "rep": rep, "t_xfer": t}) + "\n")
                print(f"bw={args.bw_mbps} rtt={args.rtt_ms} {size / 1e6:8.3f} MB  {t * 1000:9.1f} ms  ({size * 8 / t / 1e6:7.1f} Mbps)")


if __name__ == "__main__":
    main()
