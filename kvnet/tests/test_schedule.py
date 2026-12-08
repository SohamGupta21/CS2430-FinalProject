"""Self-check for kvnet.agent's plumbing that needs no model or GPU (~5 s of imports): --schedule, a receiver that runs
out of GPU memory, kvnet.longqa's prompts per LongBench-E set and answer confidence, and the lossy document formats.
Run: uv run python -m kvnet.tests.test_schedule"""

import contextlib
import io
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
    agent.prefill, longqa.solve = prefill, lambda model, question, msg, n, subset: ("the answer", {"mean_logprob": -0.2, "min_prob": 0.5})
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
    assert replies[1]["answer_logprob"] == -0.2 and replies[1]["answer_min_prob"] == 0.5, replies[1]
    assert calls == [16000, 1000] and not t.is_alive()


def test_sender_oom_row():
    """send_one turns an oom reply into a row marked oom: what was sent and how long it took, no answer or receiver
    times (analyze, controller fit and dynsim drop such rows; the agent's resume counts them as done)."""
    a, b = socket.socketpair()

    class Wire:
        sock = a

        def send(self, msg, fmt, extra, lens, seed):
            return {"fmt": fmt, "shape": [2, 8, 1200, 128]}, 123_000_000, 0.01, 0.2, ("fast", 8, False)

    replier = threading.Thread(target=transport.send, args=(b, {"oom": True, "error": "CUDA out of memory"}, b""), daemon=True)
    replier.start()
    args = Namespace(task="longqa", model_name="m", bw_mbps=4000.0, rtt_ms=2.0, answer_tokens=32, load_label="prefill-loop",
                     seed=42, latent_steps=10, lq_subset="hotpotqa_e")  # fmt: skip
    item = {"question": "q?", "answers": ["x"], "doc_tokens": 1200, "lb_id": "id1"}
    rec = agent.send_one(None, args, Wire(), 7, item, "doc_kv", (torch.zeros(1, 1200), "cache"), 1.5)
    replier.join(5)
    a.close(), b.close()
    assert rec["oom"] and rec["item_id"] == 7 and rec["fmt"] == "doc_kv" and rec["doc_tokens"] == 1200, rec
    assert rec["payload_bytes"] == 123_000_000 and rec["t_xfer"] == 0.2 and rec["load"] == "prefill-loop", rec
    assert rec["lq_subset"] == "hotpotqa_e", rec
    assert "t_e2e" not in rec and "f1" not in rec and "answer" not in rec, rec
    json.dumps(rec)


def test_resume_rewarm():
    """A restart (item 0 already in --out): item 0 runs again first, as the warmup, and only its formats not recorded
    before get rows; the other items skip what is done."""
    sent = []
    real = agent.sender_message, agent.send_one, agent.sync

    class W:
        rope_theta = None

    agent.sender_message = lambda model, args, q, fmt, item=None: "msg"
    agent.sync = lambda d: None
    agent.send_one = lambda model, args, wire, i, item, fmt, *a: sent.append((i, fmt)) or {"item_id": i, "fmt": fmt}
    real_wire, agent.Wire = agent.Wire, W
    try:
        model = Namespace(model=Namespace(config=Namespace(rope_theta=1e6)), device="cpu")
        args = Namespace(fmt=["text", "kv_full"], seed=0)
        items = [(i, {"question": "q"}) for i in range(3)]
        done = {("text", 0), ("text", 1)}
        rows = [(r["item_id"], r["fmt"]) for r in agent.run_sender(model, args, W(), items, done, rewarm=True)]
        assert sent == [(0, "text"), (0, "kv_full"), (1, "kv_full"), (2, "text"), (2, "kv_full")], sent
        assert rows == [(0, "kv_full"), (1, "kv_full"), (2, "text"), (2, "kv_full")], rows
        sent.clear()
        rows = [(r["item_id"], r["fmt"]) for r in agent.run_sender(model, args, W(), items, done)]
        assert sent == rows == [(0, "kv_full"), (1, "kv_full"), (2, "text"), (2, "kv_full")], sent
    finally:
        agent.sender_message, agent.send_one, agent.sync = real
        agent.Wire = real_wire


class RecordingTokenizer:  # what sender_ids tokenizes, segment by segment
    def __init__(self):
        self.texts = []

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        self.texts.append(text)
        return Namespace(input_ids=torch.zeros(1, len(text.split()) or 1, dtype=torch.long))


def test_longqa_prompts():
    """The single-document prompts are exactly the ones every earlier long-document run used; the multi-passage sets
    get LongBench's own instruction and say "passages"."""
    item = {"question": "Who?", "context": "Some text."}
    tok = RecordingTokenizer()
    longqa.sender_ids(tok, item)
    assert tok.texts[0] == (longqa.SYSTEM + "<|im_start|>user\nYou are a Reader agent. Read the document below; a Solver agent "
                            "will answer the question from what you hand off.\n\nDocument:\n"), tok.texts[0]  # fmt: skip
    assert longqa.solver_turn("Who?") == ("<|im_start|>user\nNow, answer the following question based on the above text, only "
                                          "give me the answer and do not output any other words.\n\nQuestion: Who?<|im_end|>\n"
                                          + longqa.NO_THINK)  # fmt: skip
    tok = RecordingTokenizer()
    longqa.sender_ids(tok, item, notes=True, subset="hotpotqa_e")
    assert "Read the passages below and write concise notes" in tok.texts[0] and tok.texts[0].endswith("Passages:\n")
    assert longqa.MULTI_SOLVER in longqa.solver_turn("Who?", subset="2wikimqa_e")
    assert [longqa.SUBSETS[k]["answer_tokens"] for k in ("multifieldqa_en_e", "hotpotqa_e", "2wikimqa_e")] == [64, 32, 32]


def test_doc_lossy_formats():
    """--task longqa takes GSM8K's lossy methods on the document's cache: the sender reads the document for them, and
    under --transport fast the Wire ships each as the receiver's fastkv path reads it back to what the codec gives."""
    from kvnet import fastkv

    fmts = ["doc_kv_int8", "doc_kv_int4", "doc_kv_topk"]
    args = agent.parse_args(["--role", "sender", "--task", "longqa", "--fmt", *fmts])
    assert args.fmt == fmts and {agent.sender_mode(f) for f in fmts} == {"doc"}
    assert agent.DOC_QUANT == {"doc_kv_int8": (8, None), "doc_kv_int4": (4, 32)} and agent.ON_DEVICE == ("doc_kv_topk",)
    g = torch.Generator().manual_seed(0)
    cache = tuple((torch.randn(1, 4, 120, 64, generator=g).half(), torch.randn(1, 4, 120, 64, generator=g).half()) for _ in range(3))
    srv = transport.listen(0, "127.0.0.1")
    got = []

    def serve():
        conn, _ = srv.accept()
        pool, stripes = fastkv.HostPool(), fastkv.Stripes(srv)
        with conn:
            for _ in fmts:
                header, payload = fastkv.recv_frame(conn, pool, stripes, "cpu")
                got.append((header, fastkv.unpack(header, payload, "cpu")[0].to_legacy_cache()))
        stripes.close()

    th = threading.Thread(target=serve)
    th.start()
    ns = Namespace(transport="fast", host="127.0.0.1", port=srv.getsockname()[1], stripes=2, latent_steps=10, keep_ratio=0.25,
                   pipeline="auto", device="cpu")  # fmt: skip
    wire = agent.Wire(transport.connect("127.0.0.1", ns.port), ns)
    wire.rope_theta = 1e6
    sent = [wire.send(cache, f, {"task": "longqa"}) for f in fmts]
    th.join()
    wire.sock.close()
    wire.close()
    srv.close()
    for f, (header, nbytes, *_, path), (h_recv, layers) in zip(fmts, sent, got):
        want = codec.decode(*codec.encode(cache, f, keep_ratio=0.25, rope_theta=1e6)[:2])[0].to_legacy_cache()
        assert h_recv["wire_fmt"] == f and path == ("fast", 2, False), (f, path)
        assert nbytes == len(codec.encode(cache, f, keep_ratio=0.25, rope_theta=1e6)[1]), f  # the codec's payload size
        assert all(torch.equal(x, y) for a, b in zip(layers, want) for x, y in zip(a, b)), f


def test_confidence():
    logits = [torch.tensor([[2.0, 0.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, 1.0, 1.0]])]
    c = longqa.confidence(logits, torch.tensor([0, 2]))
    p0, p1 = torch.softmax(logits[0][0], -1)[0], torch.softmax(logits[1][0], -1)[2]
    assert abs(c["mean_logprob"] - float((p0.log() + p1.log()) / 2)) < 1e-6 and abs(c["min_prob"] - float(min(p0, p1))) < 1e-6
    assert c["n"] == 2



def test_calibrate():
    """--calibrate K: item 0 (warmup) and K fit-half documents, in every format the controller may pick, through the
    ordinary fixed path into --calib_out; the controller's profile is rescaled to them and every decision records the
    factors. A restart reruns nothing that is recorded and gets the same factors; a complete --calib_out (an earlier run
    of the session) is reused without any hand-off."""
    from kvnet import controller as ctl
    from kvnet.tests.test_controller import GBPS5, faster, longqa_records

    recs = longqa_records(answer_tokens=20)
    here = {(r["fmt"], r["item_id"]): {**r, "t_xfer": 0.1, "t_e2e": r["t_sender_gen"] + r["t_encode"] + 0.1 + r["t_decode"] + r["t_recv_gen"]}
            for r in faster(recs, dict.fromkeys(ctl.PARTS, 1 / 3))}  # fmt: skip
    data = [{"question": "q", "doc_tokens": r["doc_tokens"]} for r in recs if r["fmt"] == "doc_text"]
    fold = ctl.folds([(i, it["doc_tokens"]) for i, it in enumerate(data)]).__getitem__
    calls = []

    def fake_run_sender(model, args, sock, items, done=frozenset(), controller=None, conditions=None, rewarm=False):
        items = list(items)
        calls.append((args.policy, list(args.fmt), [i for i, _ in items], rewarm))
        for i, _ in items:
            for f in args.fmt:
                if (f, i) not in done:
                    yield {**here[(f, i)], "controller": None}

    real = agent.run_sender
    agent.run_sender = fake_run_sender
    try:
        with tempfile.TemporaryDirectory() as d:
            args = agent.parse_args(["--role", "sender", "--task", "longqa", "--policy", "cost", "--calibrate", "2",
                                     "--max_samples", "24", "--out", str(Path(d) / "live.jsonl")])  # fmt: skip
            assert agent.parse_args(["--role", "sender"]).calibrate == 0 and not args.online_sender and args.calib_out is None
            for bad in (["--calibrate", "2"], ["--policy", "cost", "--online_sender"]):  # not a cost run; no --recv_load online
                try:
                    with contextlib.redirect_stderr(io.StringIO()):
                        agent.parse_args(["--role", "sender", *bad])
                    raise AssertionError(f"accepted {bad}")
                except SystemExit:
                    pass
            prior = ctl.Profile(recs)
            c = ctl.Controller(prior, GBPS5, 1.0, 5000, 2)
            cal = agent.calibrate(None, args, None, c, data, fold)
            ids = ctl.calibration_items([(i, data[i]["doc_tokens"]) for i in range(1, 24) if fold(i) == 0], 2)
            assert calls == [("fixed", ["doc_text", "doc_kv"], [0, *ids], False)], calls
            assert cal["items"] == ids and cal["rows"] == 4 and cal["out"] == str(Path(d) / "live.calib.jsonl") and not cal["reused"]
            assert all(abs(x - 1 / 3) < 1e-9 for fs in cal["factors"].values() for x in fs.values()), cal["factors"]
            both = [here[(f, i)] for f in ("doc_text", "doc_kv") for i in ids]  # one read per document for both formats
            assert abs(cal["t_items"] - sum(r["t_e2e"] for r in both) + sum(here[("doc_kv", i)]["t_sender_gen"] for i in ids)) < 1e-9
            assert len(Path(cal["out"]).read_text().splitlines()) == 6  # item 0 too (the warmup), both formats
            truth = ctl.Profile(list(here.values()))
            assert abs(c.profile.fmts["doc_kv"].compute(9000) - truth.fmts["doc_kv"].compute(9000)) < 1e-9
            assert c.choose(9000)[1]["calibration"] is cal and args.policy == "cost" and args.fmt == ["kv_full"]
            calls.clear()
            again = ctl.Controller(prior, GBPS5, 1.0, 5000, 2)
            assert agent.calibrate(None, args, None, again, data, fold)["factors"] == cal["factors"] and again.calibration["reused"]
            assert calls == [] and len(Path(cal["out"]).read_text().splitlines()) == 6  # every row there: no hand-off
            lines = Path(cal["out"]).read_text().splitlines()
            Path(cal["out"]).write_text("\n".join(lines[:-1]) + "\n")  # a restart that lost the last row reruns only it
            after = ctl.Controller(prior, GBPS5, 1.0, 5000, 2)
            assert agent.calibrate(None, args, None, after, data, fold)["factors"] == cal["factors"] and not after.calibration["reused"]
            assert calls == [("fixed", ["doc_text", "doc_kv"], [0, *ids], True)], calls
            assert len(Path(cal["out"]).read_text().splitlines()) == 6
            assert agent.calibrate(None, args, None, ctl.Controller(prior, GBPS5, 1.0, 5000, 2, choices=["doc_kv"]), data, fold) is None
    finally:
        agent.run_sender = real

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
