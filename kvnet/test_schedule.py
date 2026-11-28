"""Self-check for kvnet.agent's plumbing that needs no model or GPU (~5 s of imports): --schedule, and a receiver that
runs out of GPU memory. Run: uv run python -m kvnet.test_schedule"""

import json
import os
import socket
import stat
import tempfile
import threading
from argparse import Namespace
from pathlib import Path

import torch

from kvnet import agent, codec, longqa, transport


class FakeWire:  # records control frames; the receiver always agrees
    def __init__(self):
        self.loads = []

    def control(self, load):
        self.loads.append(load)
        return {"ok": True, "load": load}


def test_parse_schedule():
    assert agent.parse_schedule("3:0:none,2:2000:prefill-loop") == [(3, 0.0, "none"), (2, 2000.0, "prefill-loop")]
    for bad in ("3:0", "0:0:none", "3:-1:none", "3:0:rm -rf"):
        try:
            agent.parse_schedule(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_conditions():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "netem.log"
        netem = Path(d) / "netem.sh"  # stands in for scripts/netem.sh: logs its arguments
        netem.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
        netem.chmod(netem.stat().st_mode | stat.S_IEXEC)
        wire = FakeWire()
        c = agent.Conditions("2:0:none,2:2000:prefill-loop,1:2000:none", Namespace(netem=str(netem), rtt_ms=2.0), wire)
        assert c.total == 5
        fields = [c.at(p) for p in (-1, 0, 1, 2, 3, 4)]  # the warmup, then the five positions
        assert [f["segment"] for f in fields] == [0, 0, 0, 1, 1, 2]
        assert [f["bw_mbps"] for f in fields] == [0, 0, 0, 2000, 2000, 2000]
        assert [f.get("load") for f in fields] == [None, None, None, "prefill-loop", "prefill-loop", None]
        assert log.read_text().split("\n")[:-1] == ["0 2", "2000 2"]  # only on a change, never repeated
        assert wire.loads == ["prefill-loop", "none"]  # a fresh receiver is unloaded: no frame for segment 0
        assert all(f["schedule"] == c.spec for f in fields)


def test_stressor_refuses():
    args = Namespace(allow_load_control=False, stress_out=os.devnull)
    assert not agent.Stressor(args).set("prefill-loop")["ok"]  # off unless the receiver allows it
    args.allow_load_control = True
    s = agent.Stressor(args)
    assert not s.set("python -c 1")["ok"] and s.proc is None  # labels only, never commands
    r = s.set("none")
    assert r["ok"] and r["load"] == "none" and s.proc is None
    json.dumps(r)  # the reply goes over the wire as JSON


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return Namespace(input_ids=text.split())


def test_receiver_oom():
    """serve() on loopback: the first message runs out of GPU memory while re-prefilling, the second does not. The
    receiver answers both and keeps the connection; the first reply says oom, with no timings."""
    calls = []

    def prefill(model, ids):
        calls.append(ids.shape[-1])
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.80 GiB")
        return "cache"

    real_prefill, real_solve = agent.prefill, longqa.solve
    agent.prefill, longqa.solve = prefill, lambda model, question, msg, n: "the answer"
    try:
        srv = transport.listen(0)
        model = Namespace(device=torch.device("cpu"), tokenizer=FakeTokenizer())
        args = Namespace(pipeline="off", allow_load_control=False, stress_out=os.devnull)
        t = threading.Thread(target=agent.serve, args=(model, args, srv), daemon=True)
        t.start()
        sock = transport.connect("127.0.0.1", srv.getsockname()[1])
        replies = []
        for n in (16000, 1000):
            header, payload, _ = codec.encode(torch.arange(n).view(1, -1), "doc_text")
            transport.send(sock, header | {"task": "longqa", "question": "q?"}, payload)
            replies.append(transport.recv(sock)[0])
        sock.close()
        t.join(5)
    finally:
        agent.prefill, longqa.solve = real_prefill, real_solve
    assert replies[0]["oom"] and "out of memory" in replies[0]["error"] and "t_recv_gen" not in replies[0], replies[0]
    assert not replies[1].get("oom") and replies[1]["answer"] == "the answer" and replies[1]["t_recv_gen"] >= 0, replies[1]
    assert calls == [16000, 1000] and not t.is_alive()


def test_sender_oom_row():
    """send_one turns an oom reply into a row marked oom: what was sent and how long it took, no answer or receiver
    times (analyze, controller fit and dynsim drop such rows; the agent's resume counts them as done)."""
    a, b = socket.socketpair()

    class Wire:
        sock = a

        def send(self, msg, fmt, extra, lens, seed):
            return {"fmt": fmt, "shape": [2, 8, 1200, 128]}, 123_000_000, 0.01, 0.2, ("fast", 8, False)

    replier = threading.Thread(target=transport.send, args=(b, {"oom": True, "error": "CUDA out of memory"}, b""))
    replier.start()
    args = Namespace(task="longqa", model_name="m", bw_mbps=4000.0, rtt_ms=2.0, answer_tokens=64, load_label="prefill-loop",
                     seed=42, latent_steps=10)  # fmt: skip
    item = {"question": "q?", "answers": ["x"], "doc_tokens": 1200, "lb_id": "id1"}
    rec = agent.send_one(None, args, Wire(), 7, item, "doc_kv", (torch.zeros(1, 1200), "cache"), 1.5)
    replier.join(5)
    a.close(), b.close()
    assert rec["oom"] and rec["item_id"] == 7 and rec["fmt"] == "doc_kv" and rec["doc_tokens"] == 1200, rec
    assert rec["payload_bytes"] == 123_000_000 and rec["t_xfer"] == 0.2 and rec["load"] == "prefill-loop", rec
    assert "t_e2e" not in rec and "f1" not in rec and "answer" not in rec, rec
    json.dumps(rec)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
