"""Self-check for kvnet.agent's --schedule plumbing (no model, no GPU; ~5 s of imports).
Run: uv run python -m kvnet.test_schedule"""

import json
import os
import stat
import tempfile
from argparse import Namespace
from pathlib import Path

from kvnet import agent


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
