"""Self-check for kvnet.controller (numpy only, ~1 s). Run: uv run python -m kvnet.tests.test_controller"""

import json
import statistics as st
import tempfile
import time
from pathlib import Path

import numpy as np

from kvnet import controller as ctl

KV_PER_TOKEN = 114_688  # Qwen3-1.7B fp16 KV, bytes per token
GBPS5 = ctl.LinkModel.from_list([[5000, 2, 0.002, 8 / 5e9]])  # 5 Gbps, 2 ms


def prefill(n):  # receiver re-prefill and sender read, seconds: 0.1 s/k + 0.01 s/k^2
    k = n / 1e3
    return 0.1 * k + 0.01 * k * k


def longqa_records(n_items=24, answer=0.5, load=1.0, answer_tokens=None):
    """doc_text / doc_kv records with known costs: the sender reads (prefill), doc_kv adds 0.02 s/k encode and decode,
    doc_text makes the receiver re-prefill; both answer in `answer` s (x load, as is re-prefill)."""
    recs = []
    for i in range(n_items):
        n = 1000 + 15000 * i / (n_items - 1)
        k = n / 1e3
        common = {"item_id": i, "task": "longqa", "doc_tokens": n, "t_sender_gen": prefill(n), "f1": 0.5, "correct": False}
        if answer_tokens:
            common["n_answer_tokens"] = answer_tokens
        recs.append({**common, "fmt": "doc_text", "n_ctx_tokens": n, "payload_bytes": 4 * n, "t_encode": 0.0, "t_decode": 0.0,
                     "t_recv_prefill": load * prefill(n), "t_recv_gen": load * (prefill(n) + answer)})  # fmt: skip
        recs.append({**common, "fmt": "doc_kv", "n_ctx_tokens": n, "payload_bytes": KV_PER_TOKEN * n, "t_encode": 0.02 * k,
                     "t_decode": 0.02 * k, "t_recv_prefill": 0.0, "t_recv_gen": load * answer})  # fmt: skip
    return recs


def test_fit_nonneg():
    xs = np.linspace(1000, 16000, 12)
    k = xs / 1e3
    assert np.allclose(ctl.fit_nonneg(xs, 0.1 + 0.2 * k + 0.01 * k * k), [0.1, 0.2, 0.01], atol=1e-9)
    coef = ctl.fit_nonneg(xs, 2.0 - 0.05 * k)  # falling data: the fit may not fall
    assert all(c >= 0 for c in coef)
    ys = [ctl.poly(coef, x) for x in xs]
    assert all(b >= a - 1e-12 for a, b in zip(ys, ys[1:]))


def test_gsm8k_profile_unchanged():
    """GSM8K records: no parts, and the old formulas exactly (the midterm replay and live analysis depend on them)."""
    rng = np.random.default_rng(0)
    recs = [{"item_id": i, "fmt": f, "correct": bool(rng.integers(2)), "n_ctx_tokens": int(500 + rng.integers(80)),
             "payload_bytes": int(rng.integers(1, 9)) * 1e7, "t_sender_gen": float(rng.random()), "t_encode": 0.1,
             "t_decode": 0.05, "t_recv_gen": float(10 + rng.random())}
            for i in range(20) for f in ("text", "kv_full")]  # fmt: skip
    prof = ctl.Profile(recs)
    for f, p in prof.fmts.items():
        rs = [r for r in recs if r["fmt"] == f]
        assert p.parts is None and prof.quality == "accuracy"
        assert p.acc == sum(r["correct"] for r in rs) / len(rs)
        assert p.t_compute == st.mean(r["t_sender_gen"] + r["t_encode"] + r["t_decode"] + r["t_recv_gen"] for r in rs)
        assert p.bytes_per_ctx_token == st.median(r["payload_bytes"] / r["n_ctx_tokens"] for r in rs)
        assert ctl.predict(prof, GBPS5, f, 534, 5000, 2) == p.t_compute + GBPS5.t(p.bytes_per_ctx_token * 534, 5000, 2)
        assert ctl.predict(prof, GBPS5, f, 534, 5000, 2, load=3.0) == ctl.predict(prof, GBPS5, f, 534, 5000, 2)  # no parts: no load
    assert set(prof.to_dict()["text"]) == {"acc", "t_compute", "bytes_per_ctx_token"}
    # the saved midterm profile loads and predicts as before
    path = Path(__file__).parent.parent / "profiles" / "qwen3-1.7b_t4_causal.json"
    if path.exists():
        saved, link, meta = ctl.load_profile(path)
        raw = json.loads(path.read_text())["formats"]
        bw, rtt = link.to_list()[0][:2]
        for f, v in raw.items():
            assert saved.fmts[f].parts is None
            assert ctl.predict(saved, link, f, 534, bw, rtt) == v["t_compute"] + link.t(v["bytes_per_ctx_token"] * 534, bw, rtt)


def test_folds():
    assert ctl.folds([(i, None) for i in range(6)]) == {i: i % 2 for i in range(6)}
    # kvnet.longqa order: buckets 1-2k, 2-4k, 4-8k, 8-16k in turn; each bucket alternates 0, 1, 0, ...
    lengths = [1500, 3000, 6000, 12000] * 3
    f = ctl.folds(list(enumerate(lengths)))
    assert [f[i] for i in range(12)] == [0] * 4 + [1] * 4 + [0] * 4
    recs = [{"item_id": i, "task": "longqa", "doc_tokens": n} for i, n in enumerate(lengths)]
    assert ctl.record_folds(recs) == f


def test_by_length_choice():
    """Break-even at 5 Gbps: doc_kv costs 0.04 s/k + 0.1835 s/k on the wire, doc_text 0.1 s/k + 0.01 s/k^2, so doc_kv
    wins above ~12.35k tokens; with the receiver 2x slower, above ~1.2k."""
    prof = ctl.Profile(longqa_records())
    assert prof.quality == "f1" and all(p.parts is not None for p in prof.fmts.values())
    choose = lambda n, load=1.0: ctl.choose_cost(prof, GBPS5, n, 5000, 2, 1.0, load)  # noqa: E731
    assert choose(2000) == "doc_text" and choose(8000) == "doc_text" and choose(16000) == "doc_kv"
    assert choose(2000, load=2.0) == "doc_kv" and choose(1000, load=2.0) == "doc_text"
    p = prof.fmts["doc_kv"]
    assert abs(p.payload(8000) - KV_PER_TOKEN * 8000) < 1e-3 * KV_PER_TOKEN * 8000
    # the midterm design (one compute time per format) gets it backwards: long documents only look costlier to send
    blind = ctl.Profile(longqa_records(), by_length=False)
    assert ctl.choose_cost(blind, GBPS5, 16000, 5000, 2, 1.0) == "doc_text"


def test_deg_and_load_pairs():
    """deg 0: one mean per time part (GSM8K, the length-blind ablation), the payload still by length; a given load may
    be a (re-prefill, answer) pair, as a GPU's slowdowns were measured."""
    recs = longqa_records()
    blind = ctl.Profile(recs, by_length=True, deg=0)
    for f, p in blind.fmts.items():
        rs = [r for r in recs if r["fmt"] == f]
        assert all(len(p.parts[k]) == 1 and abs(p.parts[k][0] - st.mean(ctl.part_times(r)[k] for r in rs)) < 1e-9 for k in ctl.PARTS)
        assert len(p.parts["bytes"]) == 2 and p.compute(1000) == p.compute(16000)
    assert ctl.Profile(recs).fmts["doc_kv"].parts == ctl.Profile(recs, deg=2).fmts["doc_kv"].parts  # the default unchanged
    prof = ctl.Profile(recs)
    both = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=(2.0, 2.0))
    assert both.load_factor() == (2.0, 2.0) and both.choose(2000)[0] == ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=2.0).choose(2000)[0]
    assert ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=(1.0, 3.0)).choose(2000)[0] == "doc_text"  # only answers slower


def test_replay_and_live_ties_follow_profile_order():
    profile = ctl.Profile(longqa_records())
    profile.fmts["doc_kv"] = profile.fmts["doc_text"]
    choices = ["doc_kv", "doc_text"]  # reverse of profile order
    load = (2.0, 0.5)
    replay = ctl.choose_cost(profile, GBPS5, 2000, 5000, 2, load=load, choices=choices)
    live, decision = ctl.Controller(profile, GBPS5, bw=5000, rtt=2, load=load, choices=choices).choose(2000)
    assert replay == live == "doc_text"
    assert decision["pred_e2e"]["doc_text"] == decision["pred_e2e"]["doc_kv"]


def test_online_load():
    prof = ctl.Profile(longqa_records(answer_tokens=20))
    c = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=ctl.OnlineLoad())
    for r in longqa_records(load=2.0, answer_tokens=20)[::2]:  # receiver 2x slower than profiled
        c.observe(r["payload_bytes"], 1.0, r)
    assert abs(c.load.factor - 2.0) < 0.02, c.load.factor
    _, rec = c.choose(2000)
    assert rec["load"]["mode"] == "online" and rec["load"]["n_obs"] == 24
    c = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=ctl.OnlineLoad())
    for r in longqa_records(answer=1.0, answer_tokens=40)[1::2]:  # 2x longer answers, receiver as profiled
        c.observe(r["payload_bytes"], 1.0, r)
    assert abs(c.load.factor - 1.0) < 0.02, c.load.factor
    c.observe(1 << 20, 0.01, None)  # warmup message: link only
    assert c.load.n_obs == 24
    given = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=2.0)
    fmt, rec = given.choose(2000)
    assert fmt == "doc_kv" and rec["load"] == {"mode": "given", "factor": 2.0}


def test_online_link():
    link = ctl.OnlineLink()  # defaults: as before (EWMA only, no jumps)
    link.seed(32 << 20, 32 * (1 << 20) * 8 / 5e9)
    link.observe(100 << 20, 100 * (1 << 20) * 8 / 1e9)  # link fell 5 -> 1 Gbps
    assert 3.5e9 < link.goodput * 8 < 4.0e9 and "n_jumps" not in link.describe()
    link = ctl.OnlineLink(jump=2.0)
    link.seed(32 << 20, 32 * (1 << 20) * 8 / 5e9)
    assert not link.stale(60)
    link.observe(100 << 20, 100 * (1 << 20) * 8 / 1e9)
    assert abs(link.goodput * 8 - 1e9) < 1e6 and link.describe()["n_jumps"] == 1
    link.observe(2 << 20, 0.005)  # 2 MB in 5 ms: too short on the wire to call a jump; averaged in
    assert link.describe()["n_jumps"] == 1 and link.goodput * 8 > 1e9
    link.t_goodput = time.monotonic() - 120
    assert link.stale(60) and not link.stale(600)
    now = [0.0]  # an injected clock (kvnet.dynsim's simulated time)
    link = ctl.OnlineLink(clock=lambda: now[0])
    assert link.stale(60)
    link.seed(32 << 20, 0.05)
    now[0] = 59.0
    link.observe(30 << 10, 0.002)  # latency only: does not refresh goodput
    assert not link.stale(60)
    now[0] = 61.0
    assert link.stale(60)


class FakeWire:  # kvnet.agent.Wire.probe at a fixed link: rtt + bytes / goodput
    def __init__(self, gbps, rtt_s=0.002):
        self.gbps, self.rtt_s, self.sizes = gbps, rtt_s, []

    def probe(self, nbytes):
        self.sizes.append(nbytes)
        return self.rtt_s + nbytes * 8 / (self.gbps * 1e9)


def test_probe_link_and_reprobe():
    wire, link = FakeWire(5.0), ctl.OnlineLink()
    ctl.probe_link(wire, link)
    assert wire.sizes[:3] == [0, 256 << 10, 1 << 20] and abs(link.latency - 0.002) < 1e-9
    assert abs(link.goodput * 8 / 5e9 - 1) < 1e-6  # seed subtracts the latency
    now = [0.0]
    c = ctl.Controller(ctl.Profile(longqa_records()), ctl.OnlineLink(clock=lambda: now[0]), 1.0)
    assert c.reprobe(FakeWire(5.0), 0) is None  # 0 = never, even with no estimate
    assert isinstance(c.reprobe(FakeWire(5.0), 30), float)  # never measured: stale
    now[0] = 10.0
    assert c.reprobe(FakeWire(1.0), 30) is None and abs(c.link.goodput * 8 / 5e9 - 1) < 1e-6
    now[0] = 45.0
    assert c.reprobe(FakeWire(1.0), 30) is not None and abs(c.link.goodput * 8 / 1e9 - 1) < 1e-6
    assert ctl.Controller(c.profile, GBPS5, 1.0, 5000, 2).reprobe(FakeWire(1.0), 30) is None  # given links: no probes


def test_profile_roundtrip():
    prof = ctl.Profile(longqa_records(answer_tokens=20))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "p.json"
        ctl.save_profile(path, prof, GBPS5, {"quality": prof.quality})
        back, link, _ = ctl.load_profile(path)
    assert back.quality == "f1" and back.fmts["doc_kv"].answer_tokens == 20
    for f in prof.fmts:
        for n in (1000, 5000, 16000):
            assert abs(ctl.predict(back, link, f, n, 5000, 2, 1.5) - ctl.predict(prof, GBPS5, f, n, 5000, 2, 1.5)) < 1e-12


def test_choices():
    prof = ctl.Profile(longqa_records())
    fmt, rec = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, choices=["doc_text"]).choose(16000)
    assert fmt == "doc_text" and rec["choices"] == ["doc_text"] and list(rec["pred_e2e"]) == ["doc_text"]


def test_online_load_faster_receiver():
    """A receiver 4x faster than profiled (a T4 profile on a faster GPU): the factor settles near 0.25, below 1."""
    prof = ctl.Profile(longqa_records(answer_tokens=20))
    c = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=ctl.OnlineLoad())
    for r in longqa_records(load=0.25, answer_tokens=20)[::2]:
        c.observe(r["payload_bytes"], 1.0, r)
    assert abs(c.load.factor - 0.25) < 0.02, c.load.factor  # the old floor (0.5) held it at 0.5


def scaled(recs, f_pre, f_ans):
    """Records whose receiver re-prefills f_pre and answers f_ans times as fast as profiled (times multiplied)."""
    out = []
    for r in recs:
        pre = r["t_recv_prefill"]
        out.append({**r, "t_recv_prefill": f_pre * pre, "t_recv_gen": f_pre * pre + f_ans * (r["t_recv_gen"] - pre)})
    return out


def test_online_load_parts():
    """Re-prefill 4x faster than profiled, the answer as profiled (a faster GPU's compute): the two factors separate."""
    prof = ctl.Profile(longqa_records(answer_tokens=20))
    c = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=ctl.OnlineLoad())
    for r in scaled(longqa_records(answer_tokens=20), 0.25, 1.0)[::2]:  # doc_text: both parts measured
        c.observe(r["payload_bytes"], 1.0, r)
    pre, ans = c.load.factors
    assert abs(pre - 0.25) < 0.02 and abs(ans - 1.0) < 0.02, (pre, ans)
    assert c.choose(2000)[1]["load"]["n_prefill"] == 24


def test_prefill_follows_answer():
    """After re-prefills at the profiled speed, a 3x load seen only through doc_kv answers moves the re-prefill
    estimate too (at the measured ratio, 1 here): the controller does not keep a stale re-prefill time."""
    prof = ctl.Profile(longqa_records(answer_tokens=20))
    c = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=ctl.OnlineLoad())
    for r in longqa_records(answer_tokens=20)[::2][:8]:
        c.observe(r["payload_bytes"], 1.0, r)
    for r in longqa_records(load=3.0, answer_tokens=20)[1::2]:  # doc_kv only
        c.observe(r["payload_bytes"], 1.0, r)
    assert abs(c.load.factor - 3.0) < 0.05 and c.load.since_prefill == 24, (c.load.factor, c.load.since_prefill)


def test_explore():
    """After `explore` messages without a re-prefill, the fastest re-prefilling format is tried once if predicted
    within explore_gap of the choice; not when it is predicted much slower, and never without OnlineLoad."""
    prof = ctl.Profile(longqa_records(answer_tokens=20))
    n = 13000  # just above the 12.35k break-even at 5 Gbps: doc_kv chosen, doc_text within a few percent
    c = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=ctl.OnlineLoad(), explore=5)
    assert c.choose(n)[0] == "doc_kv"
    c.load.since_prefill = 5
    fmt, rec = c.choose(n)
    assert fmt == "doc_text" and rec["explore"]
    assert c.choose(16000 * 4)[0] == "doc_kv"  # far past the break-even: outside the gap, no exploring
    assert "explore" not in ctl.Controller(prof, GBPS5, 1.0, 5000, 2, explore=5).choose(n)[1]


def test_allowed_choices():
    """The accuracy bar is the best among the formats the controller may pick, not every profiled one."""
    recs = longqa_records()
    recs += [{**r, "fmt": "notes", "f1": 0.9} for r in recs if r["fmt"] == "doc_text"]  # better, but not a choice
    prof = ctl.Profile(recs)
    assert prof.allowed(0.05) == ["notes"]
    assert sorted(prof.allowed(0.05, ["doc_text", "doc_kv"])) == ["doc_kv", "doc_text"]
    assert ctl.Controller(prof, GBPS5, 0.05, 5000, 2, choices=["doc_text", "doc_kv"]).choose(16000)[0] == "doc_kv"


def test_records_truncated_row():
    """A run killed mid-write leaves a partial last row: reading skips it (with a warning), and appending starts on a
    fresh line, so the next row survives intact."""
    import io
    import json
    import tempfile
    from contextlib import redirect_stderr
    from pathlib import Path

    from kvnet import records

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "run.jsonl"
        p.write_text(json.dumps({"item_id": 1}) + "\n" + '{"item_id": 2, "fm')  # killed mid-row
        err = io.StringIO()
        with redirect_stderr(err):
            assert records.read(p) == [{"item_id": 1}]
        assert "skipped 1 unparseable line" in err.getvalue()
        with records.open_append(p) as f:
            f.write(json.dumps({"item_id": 3}) + "\n")
        with redirect_stderr(io.StringIO()):
            assert records.read(p) == [{"item_id": 1}, {"item_id": 3}]
        with records.open_append(Path(d) / "new" / "fresh.jsonl") as f:  # a new file (and directory) works too
            f.write("{}\n")
        assert ctl.load_jsonl(Path(d) / "new" / "fresh.jsonl") == [{}]



def faster(recs, f):
    """Records from a machine running each part f[part] times as long as recs' (part -> factor; missing: 1)."""
    out = []
    for r in recs:
        pre, ans = r["t_recv_prefill"], r["t_recv_gen"] - r["t_recv_prefill"]
        g = lambda k: f.get(k, 1.0)  # noqa: E731
        out.append({**r, "t_sender_gen": g("sender_gen") * r["t_sender_gen"], "t_encode": g("encode") * r["t_encode"],
                    "t_decode": g("decode") * r["t_decode"], "t_recv_prefill": g("recv_prefill") * pre,
                    "t_recv_gen": g("recv_prefill") * pre + g("recv_answer") * ans})  # fmt: skip
    return out


def test_calibration_items():
    """Documents: the k closest to a log-spaced ladder from the shortest to the median length; GSM8K (no lengths): the
    first k; all of them when k covers them."""
    docs = [(i, 1000 * 2 ** (i / 2)) for i in range(1, 11)]  # 1.4k .. 32k; median ~7.2k
    assert ctl.calibration_items(docs, 2) == [1, 6]
    assert ctl.calibration_items(docs, 3) == [1, 3, 6]  # targets 1.4k, 3.1k, 6.8k
    assert ctl.calibration_items([(9, None), (3, None), (5, None)], 2) == [3, 5]
    assert ctl.calibration_items(docs[:2], 4) == [1, 2]


def test_calibrated():
    """A few messages from a machine whose parts each run at their own speed (a T4 profile on a faster GPU) rescale the
    prior to it exactly, per format and part; quality and payloads stay the prior's; GSM8K-style profiles without time
    parts are refused."""
    recs = longqa_records(answer_tokens=20)
    prior = ctl.Profile(recs)
    f = {"sender_gen": 0.15, "encode": 0.1, "decode": 0.35, "recv_prefill": 0.13, "recv_answer": 0.7}
    here = faster(recs, f)
    rows = [r for r in here if r["item_id"] in (2, 11)]  # two documents, both formats
    cal, factors = ctl.calibrated(prior, rows)
    assert factors["doc_text"].keys() == {"sender_gen", "recv_prefill", "recv_answer"}  # doc_text has no encode/decode
    assert all(abs(x - f[k]) < 1e-9 for d in factors.values() for k, x in d.items()), factors
    truth = ctl.Profile(here)
    for fmt in ("doc_text", "doc_kv"):
        for n in (1500, 8000, 15000):
            assert abs(cal.fmts[fmt].compute(n) - truth.fmts[fmt].compute(n)) < 1e-6 * truth.fmts[fmt].compute(n), (fmt, n)
        assert cal.fmts[fmt].acc == prior.fmts[fmt].acc and cal.fmts[fmt].payload(9000) == prior.fmts[fmt].payload(9000)
    assert prior.fmts["doc_text"].compute(8000) == ctl.Profile(recs).fmts["doc_text"].compute(8000)  # the prior untouched
    gsm = ctl.Profile([{**r, "task": "gsm8k"} for r in recs])
    try:
        ctl.scaled(gsm, factors)
        raise AssertionError("a profile without time parts was rescaled")
    except ValueError:
        pass


def test_calibration_sums():
    """Each factor is the format's total observed over total predicted: one short, odd message moves it in proportion
    to its seconds, not as one vote in three."""
    recs = longqa_records()
    prior = ctl.Profile(recs)
    rows = [r for r in recs if r["fmt"] == "doc_text" and r["item_id"] in (3, 12, 23)]
    rows = [{**r, "t_sender_gen": 10 * r["t_sender_gen"]} if r["item_id"] == 3 else r for r in rows]
    pred = [ctl.poly(prior.fmts["doc_text"].parts["sender_gen"], r["doc_tokens"]) for r in rows]
    obs = [r["t_sender_gen"] for r in rows]
    got = ctl.calibration_factors(prior, rows)["doc_text"]["sender_gen"]
    assert abs(got - sum(obs) / sum(pred)) < 1e-9 and got < 2, got


def test_online_sender():
    """OnlineLoad(sender=True): a format whose sender parts take longer than predicted gets its own factor, an EWMA
    toward observed / predicted, and the controller weighs it; one faster than predicted is still predicted at 1 (an
    estimate learned only from the format picked would otherwise make the pick look ever cheaper), and noise around 1
    does not drift a factor up; without sender=True, nothing changes."""
    prof = ctl.Profile(longqa_records(answer_tokens=20))
    n = 13000  # doc_kv chosen at 5 Gbps, doc_text close behind (test_explore)
    c = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=ctl.OnlineLoad(sender=True))
    assert c.choose(n)[0] == "doc_kv" and c.load.factors_for("doc_kv") == (1.0, 1.0, 1.0)
    for r in faster(longqa_records(answer_tokens=20), {"sender_gen": 3.0, "encode": 3.0, "decode": 3.0})[1::2][:12]:
        c.observe(r["payload_bytes"], 1.0, r)
    assert 2.9 < c.load.sender["doc_kv"] <= 3.0 and "doc_text" not in c.load.sender, c.load.sender
    fmt, rec = c.choose(n)
    assert fmt == "doc_text" and rec["load"]["sender"]["doc_kv"] == c.load.sender["doc_kv"], rec["load"]
    assert abs(rec["pred_e2e"]["doc_kv"] - ctl.predict(prof, GBPS5, "doc_kv", n, 5000, 2, c.load.factors_for("doc_kv"))) < 1e-12
    for r in faster(longqa_records(answer_tokens=20), {"sender_gen": 0.2})[::2][:12]:
        c.observe(r["payload_bytes"], 1.0, r)
    assert c.load.sender["doc_text"] < 0.3 and c.load.factors_for("doc_text")[2] == 1.0, c.load.sender
    noisy = ctl.OnlineLoad(sender=True)
    for k in range(40):  # sender times alternately 20% over and under the prediction
        noisy.observe(0.0, 0.0, 1.0, 1.0, "doc_kv", 1.2 if k % 2 else 0.8, 1.0)
    assert noisy.factors_for("doc_kv")[2] < 1.05, noisy.sender
    plain = ctl.Controller(prof, GBPS5, 1.0, 5000, 2, load=ctl.OnlineLoad())
    for r in faster(longqa_records(answer_tokens=20), {"sender_gen": 3.0})[1::2][:12]:
        plain.observe(r["payload_bytes"], 1.0, r)
    assert plain.load.sender is None and plain.load.factors_for("doc_kv") == plain.load.factors and "sender" not in plain.load.describe()
    p = prof.fmts["doc_kv"]
    parts = {k: ctl.poly(p.parts[k], n) for k in ctl.PARTS}
    want = 2 * (parts["sender_gen"] + parts["encode"] + parts["decode"]) + 0.5 * parts["recv_prefill"] + 1.5 * parts["recv_answer"]
    assert abs(p.compute(n, (0.5, 1.5, 2.0)) - want) < 1e-12 and p.compute(n, (0.5, 1.5)) == p.compute(n, (0.5, 1.5, 1.0))

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
