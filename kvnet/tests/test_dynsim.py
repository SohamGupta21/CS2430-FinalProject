"""Self-check for kvnet.dynsim (and kvnet.simgrid's pipeline) on synthetic records with known costs (numpy only, ~2 s).
Run: uv run python -m kvnet.tests.test_dynsim"""

from kvnet import dynsim as ds
from kvnet.tests.test_controller import longqa_records

# kvnet.tests.test_controller.longqa_records: re-prefill 0.1 s/k + 0.01 s/k^2, doc_kv 0.04 s/k encode + decode and 112 KB per
# token, answers 0.5 s. doc_kv then wins at every length at 20 Gbps and at no length at 2 Gbps; at 5 Gbps it wins only
# above ~12k tokens unloaded and at every length at 3x load.
RECS = longqa_records(n_items=40)


def picks(rows, seg):
    return [r["fmt"] for r in rows if r["seg"] == seg]


def test_parse_schedule():
    assert ds.parse_schedule("30:10:1,5:2.5:1.9") == [(30, 10.0, 1.0), (5, 2.5, 1.9)]
    assert ds.schedule_str(ds.parse_schedule(ds.DEFAULT_SCHEDULE)) == ds.DEFAULT_SCHEDULE
    for bad in ("", "30:10", "0:10:1", "30:0:1", "30:10:-1"):
        try:
            ds.parse_schedule(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_split():
    train, test = ds.split(RECS)
    assert 0 not in test and all(r["item_id"] > 0 for r in train)  # warmup item out of both
    assert not {r["item_id"] for r in train} & set(test) and len(test) >= 15
    assert all(d["doc_kv"]["answer_tokens"] is None for d in test.values())


def test_told_is_oracle_without_noise():
    """The profile has the world's form exactly here, so told = oracle per message."""
    _, rows, summ = ds.compare(RECS, ds.parse_schedule("20:20:1,20:5:1,20:5:3,20:2:1"), noise=0.0)
    assert [r["fmt"] for r in rows["told"]] == [r["fmt"] for r in rows["oracle"]]
    assert abs(summ["told"]["total"] - summ["oracle"]["total"]) < 1e-9
    assert all(s["vs_oracle"] >= -1e-12 for s in summ.values())
    told = rows["told"]
    assert set(picks(told, 0)) == {"doc_kv"} and set(picks(told, 3)) == {"doc_text"} and set(picks(told, 2)) == {"doc_kv"}
    assert set(picks(told, 1)) == {"doc_text", "doc_kv"}  # 5 Gbps unloaded: the length decides


def test_link_changes():
    """Fast, slow, fast. Without re-probes the controller never sees the link recover: doc_text's payloads are too
    small to measure goodput. Jump detection leaves the stale fast estimate after one slow doc_kv transfer."""
    _, rows, summ = ds.compare(RECS, ds.parse_schedule("20:20:1,20:2:1,40:20:1"), noise=0.0, jump=2.0, reprobe_s=10.0)
    assert set(picks(rows["static (starting conditions)"], 1)) == {"doc_kv"}  # tuned for the start, never updated
    assert picks(rows["online"], 1).count("doc_kv") > 1 and set(picks(rows["online"], 2)) == {"doc_text"}
    assert picks(rows["online + jump"], 1).count("doc_kv") == 1
    full = rows["online + jump + reprobe"]
    assert set(picks(full, 2)[-10:]) == {"doc_kv"} and summ["online + jump + reprobe"]["n_reprobes"] >= 1
    assert summ["online + jump + reprobe"]["total"] < min(summ[k]["total"] for k in ("online", "online + jump", "always doc_text"))


def test_load_changes():
    """At 5 Gbps the controller ships short documents as text; at 3x receiver load KV wins at every length, which only
    the load estimate sees (the link does not change)."""
    world, rows, _ = ds.compare(RECS, ds.parse_schedule("20:5:1,40:5:3"), noise=0.0, jump=2.0, reprobe_s=10.0)
    full = rows["online + jump + reprobe"]
    assert "doc_text" in picks(full, 0) and set(picks(full, 1)[-10:]) == {"doc_kv"}
    assert abs(full[-1]["load_est"] / 3 - 1) < 0.1
    train, test = ds.split(RECS)
    prof = ds.ctl.Profile(train, by_length=True)
    blind, _ = ds.run(world, prof, "online", 2.0, 10.0, load_est=False)
    assert "doc_text" in picks(blind, 1)[-10:]


def gsm8k_records(n_items=80):
    """Three GSM8K methods with known costs and quality, the same in both folds (correctness by (item - 1) // 2, so
    items 2k+1 and 2k+2 agree): text writes for 50 s, ships 8 KB, 90% right; kv_full ships 120 KB per latent token
    (~60 MB), 82.5%; kv_latent_only 1.6 MB, a 30 s answer, 87.5%. kv_full beats kv_latent_only above ~47 Mbps; text
    never wins on time."""
    spec = {"text": (50.0, 0.0, 10.0, lambda n: 8e3, 300, lambda k: k % 40 not in (0, 10, 20, 30)),
            "kv_full": (1.0, 0.15, 20.0, lambda n: 120e3 * n, 500, lambda k: k % 40 not in (0, 5, 10, 15, 20, 25, 30)),
            "kv_latent_only": (1.0, 0.05, 30.0, lambda n: 1.6e6, 900, lambda k: k % 40 not in (0, 1, 2, 3, 4))}  # fmt: skip
    recs = []
    for i in range(n_items + 1):
        n = 500 + i
        for f, (gen, enc, recv, nbytes, ans, ok) in spec.items():
            recs.append({"item_id": i, "task": "gsm8k", "fmt": f, "n_ctx_tokens": 2000 if f == "text" else n, "payload_bytes": nbytes(n),
                         "t_sender_gen": gen, "t_encode": enc / 2, "t_decode": enc / 2, "t_recv_prefill": 0.0, "t_recv_gen": recv,
                         "n_answer_tokens": ans, "correct": ok((i - 1) // 2), "model": "Qwen/Qwen3-1.7B"})  # fmt: skip
    return recs


GSM = ("text", "kv_full", "kv_latent_only")


def test_split_gsm8k():
    """GSM8K items: n is the latent cache's length (the controller is told it), not the written text's; quality per item."""
    train, test = ds.split(gsm8k_records(), GSM)
    assert all(d["n"] == 500 + i and d["task"] == "gsm8k" for i, d in test.items()) and set(test) == set(range(1, 81, 2))
    assert all(d["text"]["q"] == float((i - 1) // 2 % 40 not in (0, 10, 20, 30)) for i, d in test.items())
    assert ds.held_quality(test, GSM) == {"text": 0.9, "kv_full": 0.825, "kv_latent_only": 0.875}
    assert {r["item_id"] for r in train} == set(range(2, 81, 2))


def test_budgets():
    """The controller keeps the methods within acc_tol of the best profiled quality and picks the fastest; the baseline
    for a budget is the fastest fixed method within it on the held-out quality; the oracle picks within the same set."""
    train, test = ds.split(gsm8k_records(), GSM)
    prof = ds.ctl.Profile(train, by_length=True, deg=0)
    assert prof.allowed(0.0, GSM) == ["text"] and prof.allowed(0.05, GSM) == ["text", "kv_latent_only"]
    assert prof.allowed(0.1, GSM) == list(GSM) and prof.fmts["kv_full"].acc == 0.825
    q = ds.held_quality(test, GSM)
    profs = {"own": {"by_length": prof, "blind": prof}}
    slow, fast = ds.World(test, [(30, 0.01, 1.0)], noise=0.0), ds.World(test, [(30, 1.0, 1.0)], noise=0.0)
    res = ds.evaluate(slow, profs, GSM, budgets=(0.0, 0.05, 0.1), quality=q)
    assert res["best_fixed"] == {0.0: "text", 0.05: "kv_latent_only", 0.1: "kv_latent_only"}
    assert res["runs"][("own", 0.0)]["full"]["picks"] == {"text": 30, "kv_full": 0, "kv_latent_only": 0}
    assert res["runs"][("own", 0.1)]["full"]["picks"]["kv_latent_only"] == 30
    assert res["runs"][("own", 0.0)]["oracle"]["picks"]["text"] == 30  # the oracle may not leave the budget either
    res = ds.evaluate(fast, profs, GSM, budgets=(0.05, 0.1), quality=q)
    assert res["best_fixed"] == {0.05: "kv_latent_only", 0.1: "kv_full"}
    full, told = res["runs"][("own", 0.1)]["full"], res["runs"][("own", 0.1)]["told"]
    assert told["picks"]["kv_full"] == 30 and full["picks"]["kv_full"] == 30
    assert full["quality"] == res["fixed"]["kv_full"]["quality"] < res["fixed"]["text"]["quality"]
    assert ds.best_fixed(res["fixed"], 0.1) in GSM  # default: the world's own messages' quality


def test_load_pairs():
    """A (re-prefill, answer) load scales each receiver part by its own factor; equal factors are the scalar load."""
    _, test = ds.split(RECS)
    a, b = ds.World(test, [(10, 5.0, 2.0)], noise=0.0), ds.World(test, [(10, 5.0, (2.0, 2.0))], noise=0.0)
    for f in ds.CHOICE:
        for j in range(10):
            assert all(abs(x - y) < 1e-9 for x, y in zip(a.cost(f, j)[:4], b.cost(f, j)[:4]) if x is not None)
    c = ds.World(test, [(10, 5.0, (1.0, 3.0))], noise=0.0)
    m = test[c.items[0]]["doc_text"]
    assert abs(c.cost("doc_text", 0)[2] - (m["recv_prefill"] + 3 * m["recv_answer"])) < 1e-9 and c.cost("doc_text", 0)[5] == m["recv_prefill"]
    assert ds.schedule_str([(5, 2.0, (1.84, 2.03)), (5, 1.0, 1.0)]) == "5:2:1.84/2.03,5:1:1"


def test_no_online_link():
    """The ablation without the online link estimate: no probes, the starting link throughout (it misses the drop),
    the load estimate still on."""
    world, _, _ = ds.compare(RECS, ds.parse_schedule("20:20:1,20:2:1"), noise=0.0)
    train, _ = ds.split(RECS)
    prof = ds.ctl.Profile(train, by_length=True)
    rows, t_connect = ds.run(world, prof, "online", 2.0, 10.0, link_est=False)
    assert t_connect == 0 and all(r["t_probe"] == 0 and r["g_est"] == 20 for r in rows)
    assert picks(rows, 1).count("doc_kv") >= 18  # still sends the cache at 2 Gbps (the load estimate explores a re-read)
    online = ds.run(world, prof, "online", 2.0, 10.0)[0]
    assert set(picks(online, 1)[-5:]) == {"doc_text"}


def test_simgrid_pipeline():
    """kvnet.simgrid end to end on synthetic GSM8K records: every section, the summary renders."""
    import json
    import tempfile
    from pathlib import Path

    from kvnet import simgrid

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "gsm8k.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in gsm8k_records()))
        saved = simgrid.SETUPS, simgrid.slowdown, simgrid.FIG1A
        simgrid.SETUPS = {"synthetic": ("gsm8k", "T4", (str(path),), None)}
        simgrid.slowdown, simgrid.FIG1A = (lambda gpu: (1.5, 2.0)), GSM
        try:
            rows, info = simgrid.run_setup("synthetic", n_random=1, n_sens=1)
        finally:
            simgrid.SETUPS, simgrid.slowdown, simgrid.FIG1A = saved
    assert {r["section"] for r in rows} == {"fixed links", "changing", "sensitivity"}
    assert {r["variant"] for r in rows if r["section"] == "sensitivity"} == set(simgrid.SENSITIVITY)
    assert info["held_out"] == 40 and info["allowed"]["own"][0.0] == ["text"]
    fixed = [r for r in rows if r["section"] == "fixed links" and r["policy"] == "full" and r["budget"] == 0.1]
    assert len(fixed) == 12 and all(r["vs_best_fixed"] < 0.05 for r in fixed)  # 6 links x idle / busy
    md = simgrid.summary(rows, [info], type("A", (), {"n_random": 1, "n_sens": 1})())
    assert any(line.startswith("| synthetic | own |") for line in md) and "## Sensitivity" in "\n".join(md)


def test_calibration_time():
    """A calibration at connect costs every allowed format's hand-offs of its items at the first segment's link, the
    sender's reasoning once per item where formats share it (here the two KV formats; text writes its own); nothing
    when only one format is allowed."""
    train, test = ds.split(gsm8k_records(), GSM)
    rows = [r for r in train if r["item_id"] in (2, 4)]
    w = ds.World(test, ds.parse_schedule("10:0.1:1,10:1:1"), rtt_s=0.002, noise=0.0)
    wire = lambda r: 0.002 + r["payload_bytes"] * 8 / 0.1e9  # noqa: E731
    want = 2 * (50 + 1) + sum(r["t_encode"] + r["t_decode"] + r["t_recv_gen"] + wire(r) for r in rows)
    assert abs(ds.calibration_time(w, rows, GSM) - want) < 1e-9
    assert ds.calibration_time(w, rows, ("kv_full",)) == 0.0
    kv = [r for r in rows if r["fmt"] != "text"]  # one shared reasoning per item, 1 s
    want_kv = 2 * 1 + sum(r["t_encode"] + r["t_decode"] + r["t_recv_gen"] + wire(r) for r in kv)
    assert abs(ds.calibration_time(w, rows, ("kv_full", "kv_latent_only")) - want_kv) < 1e-9


def test_simgrid_calibrated():
    """A setup carried from another GPU's records gets that profile as is and self-calibrated; the calibrated
    controller pays its calibration in its time (rows' calib_s, in mean_s), the others do not, and the summary has the
    calibration table. Here this GPU runs every part 3x as fast: calibrated, the profile is this setup's own."""
    import json
    import tempfile
    from pathlib import Path

    from kvnet import simgrid

    here = [{**r, **{k: r[k] / 3 for k in ("t_sender_gen", "t_encode", "t_decode", "t_recv_prefill", "t_recv_gen")}}
            for r in gsm8k_records()]  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        paths = {}
        for name, rs in (("there", gsm8k_records()), ("here", here)):
            paths[name] = Path(d) / f"{name}.jsonl"
            paths[name].write_text("".join(json.dumps(r) + "\n" for r in rs))
        saved = simgrid.SETUPS, simgrid.slowdown, simgrid.FIG1A
        simgrid.SETUPS = {"there": ("gsm8k", "T4", (str(paths["there"]),), None),
                          "here": ("gsm8k", "L40S", (str(paths["here"]),), "there")}  # fmt: skip
        simgrid.slowdown, simgrid.FIG1A = (lambda gpu: (1.5, 2.0)), GSM
        try:
            rows, info = simgrid.run_setup("here", n_random=1, n_sens=0, sens=False)
        finally:
            simgrid.SETUPS, simgrid.slowdown, simgrid.FIG1A = saved
    assert set(info["allowed"]) == {"own", "T4's", "T4's, calibrated"}
    full = [r for r in rows if r["policy"] == "full" and r["budget"] == 0.1]
    cal = [r for r in full if r["profile"] == "T4's, calibrated"]
    assert cal and all(r["calib_s"] > 0 for r in cal) and all(r["calib_s"] == 0 for r in full if r not in cal)
    assert all(r["calib_s"] == 0 for r in rows if r["policy"] in ("told", "oracle", "static"))
    own = {(r["section"], r["world"]): r for r in full if r["profile"] == "own"}
    for r in cal:  # the same choices as the own profile once its calibration is paid
        o = own[(r["section"], r["world"])]
        assert r["picks"] == o["picks"] and abs(r["mean_s"] - r["calib_s"] / r["messages"] - o["mean_s"]) < 1e-9, (r, o)
    md = "\n".join(simgrid.summary(rows, [info], type("A", (), {"n_random": 1, "n_sens": 0})()))
    assert "## Self-calibration" in md and "| here | 10 points |" in md

def test_split_estimate():
    """D's estimate on the synthetic documents: a split hand-off is never slower than the better of re-reading and
    sending the cache (k = 0 and k = n are among its points), gains most near their break-even link (~12k tokens at 5
    Gbps here), recomputes less of each document as the link gets faster, and the summary renders."""
    import json
    import tempfile
    from pathlib import Path

    from kvnet import simgrid

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "docs.jsonl"
        path.write_text("".join(json.dumps({**r, "model": "Qwen/Qwen3-1.7B"}) + "\n" for r in RECS))
        saved = simgrid.SETUPS, simgrid.slowdown
        simgrid.SETUPS = {"synthetic": ("longqa", "T4", (str(path),), None)}
        simgrid.slowdown = lambda gpu: (1.9, 1.0)
        try:
            rows = simgrid.split_estimate("synthetic")
            md = "\n".join(simgrid.split_summary(["synthetic"]))
        finally:
            simgrid.SETUPS, simgrid.slowdown = saved
    assert len(rows) == 2 * len(ds.LADDER["longqa"]) and all(r["split"] <= r["best of two"] + 1e-9 for r in rows)
    idle = {r["gbps"]: r for r in rows if r["load"] == "idle"}
    gain = {g: 1 - r["split"] / r["best of two"] for g, r in idle.items()}
    assert max(gain, key=gain.get) == 5 and gain[5] > 0.05, gain
    assert [idle[g]["k_frac"] for g in sorted(idle)] == sorted((idle[g]["k_frac"] for g in idle), reverse=True)
    assert "| idle | 5 Gbps |" in md

def test_common_draws():
    """Every policy meets the same documents and the same transfer noise; probes draw apart from messages."""
    _, test = ds.split(RECS)
    a, b = ds.World(test, ds.parse_schedule("30:5:1"), seed=3), ds.World(test, ds.parse_schedule("30:5:1"), seed=3)
    assert a.items == b.items and (a.draws == b.draws).all() and a.probe_draw(4, 1) == b.probe_draw(4, 1)
    assert ds.World(test, ds.parse_schedule("30:5:1"), seed=4).items != a.items


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
