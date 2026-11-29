"""Self-check for kvnet.dynsim on synthetic records with known costs (numpy only, ~1 s).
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
