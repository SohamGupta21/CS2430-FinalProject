"""Changing link and receiver load, simulated: the controller's estimators replayed against a schedule, on measured
hand-offs (long documents or GSM8K). No GPU, no network.

Why: on a fixed link a per-message choice can at best match the best fixed format (headroom ~1% in the long-document
pilot), but which fixed format is best flips with the link's goodput and the receiver's load. An adaptive controller
earns its keep when those change during a run, and then only as fast as its estimates follow them. This runs the live
code (kvnet.controller: Controller, OnlineLink, OnlineLoad, probe_link, Controller.reprobe) through a run of messages
whose link and load follow a schedule, and costs each message with measured parts.

World (the model analyze's long-document controller replay uses): a message on document i in format f takes i's
measured sender_gen + encode + decode (means over the runs that measured them; they do not depend on the link), the
receiver's re-prefill + answer x the current load, and on the wire rtt + bytes / goodput x noise (lognormal, mean 1,
the same draw for every policy at a message index). Probes cost what the same wire model says. Documents: the held-out
half (kvnet.controller.folds; item 0, each run's warmup, left out), in a seeded shuffled cycle; the profile is fit on
the other half. The schedule is indexed by message, as the live version will be (conditions change between messages),
so every policy meets the same conditions on the same documents. The run's clock is the sum of its messages' times
(messages run back to back), which is what OnlineLink.stale() sees.

It tests how fast the estimators follow changes, not whether the world model is right: the controller's model has the
same form (time parts + load factor + latency + bytes / goodput), so the policy told the true conditions is near the
oracle by construction. Only a live run with changing netem and kvnet.gpu_load tests the model.

Policies (choice: doc_text, the receiver re-prefills the document, or doc_kv, it loads the sender's cache):
  always <fmt>   one format throughout
  static         the by-length profile told the starting link and load, never updated (tuned once, at deploy time)
  online         --link online --recv_load online: OnlineLink (EWMA) + OnlineLoad
  +jump          --link_jump J: restart the goodput estimate after a J-fold change
  +reprobe       --reprobe_s S: re-probe when no transfer has measured the link for S seconds (doc_text's ~50 KB
                 payloads never do: below OnlineLink's goodput size)
  told           told the true link and load before every message: what the estimators can at best achieve
  oracle         the faster realized format per message, known afterwards

  uv run python -m kvnet.dynsim --longqa results/aws/a/longqa_bw0.jsonl results/aws/a/longqa_bw1000.jsonl
  uv run python -m kvnet.dynsim --longqa ... --sweep --n_random 20   # jump / re-probe / EWMA settings, random schedules

Every method, both tasks (evaluate; kvnet.simgrid runs it over every measured setup): the same world on any set of
methods (choices) and on GSM8K records too, where a message's context length is the latent cache's (what the
controller is told) and its quality is whether the Judger was right (F1 for documents). Lossy methods change answers,
so each policy picks within a quality budget, the controller's acc_tol: the methods within that many points of the best
profiled quality, then the fastest predicted. evaluate runs every method fixed and, per budget, the controller in full
(FULL: online link + jump + re-probe + online load and sender factors, by length) and with one piece off at a time
(ABLATIONS), static,
told and oracle (the fastest realized within the budget). The baseline a budget is judged against is the best fixed
method meeting it, picked afterwards on the held-out items' own quality (best_fixed). A load may be a (re-prefill,
answer) pair, each GPU's measured slowdowns. A profile may come with a self-calibration's rows (kvnet.controller
.calibrated): the controller then pays their time first (calibration_time). Defaults are unchanged: compare(),
robustness() and sweep() run the two document formats as before.
"""

import argparse
import itertools
import json
import statistics as st

import numpy as np

from kvnet import controller as ctl

CHOICE = ("doc_text", "doc_kv")  # the same state two ways (identical answers): recompute it, or load it
# (messages, goodput Gbps, receiver load) per segment. At the pilot's costs the break-even is ~4.6 Gbps unloaded and
# ~2.2 Gbps at 1.9x (re-prefill's slowdown next to kvnet.gpu_load), nearly independent of length, so: KV; the link
# falls (text); load rises and the link partly recovers (KV again); load goes (text); the link recovers while every
# message is text, so only a re-probe sees it (KV)
DEFAULT_SCHEDULE = "30:10:1,30:2:1,30:3:1.9,30:3:1,30:10:1"
DEFAULT_JUMP, DEFAULT_REPROBE_S = 2.0, 30.0  # kvnet.agent's flags in scripts/longqa_controller.sh
EXPLORE = 20  # kvnet.agent --explore's default: try a re-prefill after this many messages without one
# per task: the goodputs (Gbps) a random schedule draws from, spanning where the best method changes (documents: the
# cache against re-reading, 1-20 Gbps; GSM8K: latent-only below ~25 Mbps, quantized and top-k caches in between, the
# full cache near 1 Gbps), and a first schedule of the same shape as DEFAULT_SCHEDULE
LADDER = {"longqa": (1, 2, 3, 5, 10, 20), "gsm8k": (0.01, 0.025, 0.05, 0.1, 0.25, 1)}
SCHEDULE = {"longqa": DEFAULT_SCHEDULE, "gsm8k": "30:1:1,30:0.025:1,30:0.1:1.9,30:0.1:1,30:1:1"}


def parse_schedule(s):
    """'n:gbps:load,...' -> [(n_messages, goodput Gbps, receiver load factor), ...]. Not kvnet.agent's --schedule, which
    sets real conditions: n:bw_mbps:stressor (bandwidth cap in Mbps, a kvnet.gpu_load stressor name or none)."""
    segs = []
    for part in s.split(","):
        n, g, load = part.split(":")
        segs.append((int(n), float(g), float(load)))
    if not segs or any(n < 1 or g <= 0 or load <= 0 for n, g, load in segs):
        raise ValueError(f"bad schedule {s!r}: want n:gbps:load,... with n >= 1, gbps > 0, load > 0")
    return segs


def schedule_str(segs):
    return ",".join(f"{n}:{g:g}:{load_str(load)}" for n, g, load in segs)


def load_str(load):  # one factor, or (re-prefill, answer) slowdowns
    return f"{load[0]:g}/{load[1]:g}" if isinstance(load, tuple) else f"{load:g}"


def random_schedule(rng, n_segs=5, seg_len=(15, 40), gbps=(1, 2, 3, 5, 10, 20), loads=(1.0, 1.9)):
    """Segments of random length whose (goodput, load) differs from the previous segment's. A load: one factor or a
    (re-prefill, answer) pair."""
    conds = list(itertools.product(gbps, loads))
    segs, prev = [], None
    for _ in range(n_segs):
        g, load = conds[rng.choice([j for j, c in enumerate(conds) if c != prev])]
        segs.append((int(rng.integers(seg_len[0], seg_len[1] + 1)), float(g), load if isinstance(load, tuple) else float(load)))
        prev = (g, load)
    return segs


def split(recs, fmts=CHOICE, world_fold=1):
    """(training records for the profile: fold 0; the items a World runs: fold world_fold (1, the held-out half; sweep
    tunes on 0, the fitted half), item_id -> {"n": context tokens, "task", fmt: mean PARTS, "bytes", "answer_tokens" (None
    when the records lack n_answer_tokens) and "q" (quality)}). Only items every format measured; item 0, each run's
    warmup, in neither. GSM8K items as well as documents: n is then the latent cache's length (the controller is told
    it, not the written text's). The folds are the agent's when ctl.register_docs has seen every document of the run
    (main does it)."""
    by = {}
    for r in recs:
        if r["fmt"] in fmts and r["item_id"] > 0:
            by.setdefault((r["fmt"], r["item_id"]), []).append(r)
    ids = sorted({i for _, i in by if all((f, i) in by for f in fmts)})
    fold = ctl.record_folds([r for rs in by.values() for r in rs])
    train = [r for f in fmts for i in ids if fold[i] == 0 for r in by[(f, i)]]
    ref = next((f for f in fmts if f != "text"), fmts[0])
    test = {
        i: {"n": ctl.ctx_tokens(by[(ref, i)][0]), "task": by[(ref, i)][0].get("task", "gsm8k")}
        | {f: {k: st.mean(ctl.part_times(r)[k] for r in by[(f, i)]) for k in ctl.PARTS}
           | {"bytes": st.mean(r["payload_bytes"] for r in by[(f, i)]), "answer_tokens": answer_tokens(by[(f, i)]),
              "q": quality(by[(f, i)])}
           for f in fmts}
        for i in ids if fold[i] == world_fold
    }  # fmt: skip
    return train, test


def quality(rs):
    """Mean quality of one (format, item)'s runs: F1 (long-document QA) or correct (GSM8K; several draws: the share
    right); None when a run recorded neither."""
    xs = [r["f1"] if "f1" in r else r.get("correct") for r in rs]
    return None if None in xs else st.mean(float(x) for x in xs)


def answer_tokens(rs):
    xs = [r.get("n_answer_tokens") for r in rs]
    return st.mean(xs) if all(xs) else None


def count_answer_tokens(recs, tokenizer):
    """Records from before replies carried n_answer_tokens (the long-document pilot): count them from the answer text
    as kvnet.agent.serve does (any Qwen3 tokenizer: the family shares one). Returns new records; the others unchanged."""
    from transformers import AutoTokenizer  # only here: the simulation itself needs numpy alone

    tok = AutoTokenizer.from_pretrained(tokenizer)
    return [r if r.get("n_answer_tokens") else {**r, "n_answer_tokens": len(tok(r["answer"], add_special_tokens=False).input_ids)}
            for r in recs]  # fmt: skip


class World:
    """The schedule laid over a seeded shuffled cycle of held-out documents, and the cost of any message in it."""

    def __init__(self, test, schedule, rtt_s=0.002, noise=0.1, seed=0):
        self.test, self.schedule, self.rtt_s, self.noise, self.seed = test, schedule, rtt_s, noise, seed
        rng = np.random.default_rng(seed)
        order, ids = [], sorted(test)
        total = sum(n for n, _, _ in schedule)
        while len(order) < total:
            order += [ids[j] for j in rng.permutation(len(ids))]
        self.msgs = [(seg, g, load) for seg, (n, g, load) in enumerate(schedule) for _ in range(n)]
        self.items = order[:total]
        self.draws = self._lognormal(rng, total)  # one wire-time factor per message, shared by every policy

    def _lognormal(self, rng, size):
        return np.exp(self.noise * rng.standard_normal(size) - self.noise**2 / 2)

    def wire(self, nbytes, gbps, draw=1.0):
        return self.rtt_s + nbytes * 8 / (gbps * 1e9) * draw

    def probe_draw(self, j, k):  # probe k before message j: its own draw, so probing does not shift the messages'
        return float(self._lognormal(np.random.default_rng([self.seed, j, k]), 1)[0])

    def cost(self, fmt, j):
        """Message j in fmt: (t_e2e without probes, t_xfer, t_recv_gen, payload bytes, answer tokens or None,
        t_recv_prefill). The world's load slows both receiver parts alike, or each by its own factor: a (re-prefill,
        answer) pair, as a GPU's slowdowns were measured (analyze.longqa.measured_slowdown)."""
        _, g, load = self.msgs[j]
        m = self.test[self.items[j]][fmt]
        if isinstance(load, tuple):
            pre = load[0] * m["recv_prefill"]
            recv = pre + load[1] * m["recv_answer"]
        else:
            pre, recv = load * m["recv_prefill"], load * (m["recv_prefill"] + m["recv_answer"])
        xfer = self.wire(m["bytes"], g, self.draws[j])
        return m["sender_gen"] + m["encode"] + m["decode"] + recv + xfer, xfer, recv, m["bytes"], m["answer_tokens"], pre


class SimWire:
    """probe(nbytes) -> seconds, as kvnet.agent's Wire, at message j's link; the run's clock advances by each probe."""

    def __init__(self, world, now):
        self.world, self.now, self.j, self.k = world, now, 0, 0

    def probe(self, nbytes):
        _, g, _ = self.world.msgs[self.j]
        t = self.world.wire(nbytes, g, self.world.probe_draw(self.j, self.k))
        self.k += 1
        self.now[0] += t
        return t


def given_link(gbps, rtt_s):
    return ctl.LinkModel.ideal(gbps, rtt_s)


def run(world, profile, policy, jump=None, reprobe_s=0.0, alpha_link=0.3, alpha_load=0.3, load_est=True, link_est=True,
        choices=CHOICE, acc_tol=1.0, sender_est=False):  # fmt: skip
    """One policy through the whole schedule: (rows, seconds probing at connect). policy: 'fixed:<fmt>', 'static',
    'online' (jump, reprobe_s, alphas, load_est and link_est say which estimators; link_est False: the starting link,
    never updated; sender_est: OnlineLoad(sender=True)), 'told' or 'oracle' (the faster realized format per message
    among those acc_tol allows). choices: the formats a policy may pick, before the quality tolerance acc_tol. A row per message: its format, t_e2e (re-probes
    included, as kvnet.agent counts them in t_decide), probe time, quality q, and (online) the estimates the choice
    used."""
    now = [0.0]
    wire = SimWire(world, now)
    t_connect, c = 0.0, None
    _, g0, load0 = world.msgs[0]
    if policy == "online":
        link = ctl.OnlineLink(alpha=alpha_link, jump=jump, clock=lambda: now[0]) if link_est else given_link(g0, world.rtt_s)
        load = ctl.OnlineLoad(alpha=alpha_load, sender=sender_est) if load_est else None
        c = ctl.Controller(profile, link, acc_tol, None if link_est else g0, None if link_est else 0, load=load, choices=choices,
                           explore=EXPLORE if load_est else 0)  # fmt: skip
        if link_est:
            ctl.probe_link(wire, link)
        t_connect = now[0]
    elif policy == "static":
        c = ctl.Controller(profile, given_link(g0, world.rtt_s), acc_tol, g0, 0, load=load0, choices=choices)
    pool = [f for f in choices if f in profile.allowed(acc_tol, choices)] if policy == "oracle" else None
    rows = []
    for j, (seg, g, load) in enumerate(world.msgs):
        item = world.test[world.items[j]]
        n = item["n"]
        wire.j, wire.k = j, 0
        t0, est = now[0], {}
        if policy.startswith("fixed:"):
            fmt = policy.removeprefix("fixed:")
        elif policy == "oracle":
            fmt = min(pool, key=lambda f: world.cost(f, j)[0])
        elif policy == "told":
            fmt = ctl.Controller(profile, given_link(g, world.rtt_s), acc_tol, g, 0, load=load, choices=choices).choose(n)[0]
        else:
            if policy == "online":
                c.reprobe(wire, reprobe_s)
                est = {"g_est": c.link.goodput * 8 / 1e9 if link_est else g0, "load_est": c.load.factor if c.load is not None else 1.0}
            fmt = c.choose(n)[0]
        t_probe = now[0] - t0
        e2e, xfer, recv, nbytes, ans, pre = world.cost(fmt, j)
        now[0] += e2e
        if policy == "online":  # ctx_tokens reads n back: doc_tokens (long documents) or n_ctx_tokens (GSM8K)
            m = item[fmt]  # the sender's parts as measured (World.cost scales only the receiver's by load)
            c.observe(nbytes, xfer, {"fmt": fmt, "task": item["task"], "doc_tokens": n, "n_ctx_tokens": n, "t_recv_gen": recv,
                                     "t_recv_prefill": pre, "n_answer_tokens": ans, "t_sender_gen": m["sender_gen"],
                                     "t_encode": m["encode"], "t_decode": m["decode"]})  # fmt: skip
        rows.append({"j": j, "seg": seg, "item": world.items[j], "n": n, "gbps": g, "load": load, "fmt": fmt,
                     "t_e2e": e2e + t_probe, "t_probe": t_probe, "q": item[fmt]["q"], **est})  # fmt: skip
    return rows, t_connect


def policies(jump=DEFAULT_JUMP, reprobe_s=DEFAULT_REPROBE_S):
    """name -> run() keyword arguments: the comparison analyze and the CLI print."""
    return {
        "always doc_text": {"policy": "fixed:doc_text"},
        "always doc_kv": {"policy": "fixed:doc_kv"},
        "static (starting conditions)": {"policy": "static"},
        "online": {"policy": "online"},
        "online + jump": {"policy": "online", "jump": jump},
        "online + jump + reprobe": {"policy": "online", "jump": jump, "reprobe_s": reprobe_s},
        "told": {"policy": "told"},
        "oracle": {"policy": "oracle"},
    }


def summarize(world, rows, t_connect, told=None, oracle=None, choices=CHOICE):
    """Totals for one policy's rows; per segment, mean t_e2e and how many picks differ from the told policy's; mean
    quality (None when a record lacked it)."""
    segs = range(len(world.schedule))
    total = sum(r["t_e2e"] for r in rows) + t_connect
    qs = [r["q"] for r in rows]
    out = {"total": total, "seg_mean": [st.mean(r["t_e2e"] for r in rows if r["seg"] == s) for s in segs],
           "quality": None if None in qs else st.mean(qs), "picks": {f: sum(r["fmt"] == f for r in rows) for f in choices},
           "switches": sum(a["fmt"] != b["fmt"] for a, b in zip(rows, rows[1:])),
           "probes_s": t_connect + sum(r["t_probe"] for r in rows), "n_reprobes": sum(r["t_probe"] > 0 for r in rows)}  # fmt: skip
    if told is not None:
        out["off_told"] = [sum(r["fmt"] != t["fmt"] for r, t in zip(rows, told) if r["seg"] == s) for s in segs]
    if oracle is not None:
        out["vs_oracle"] = total / (sum(r["t_e2e"] for r in oracle)) - 1
    return out


def compare(recs, schedule, rtt_s=0.002, noise=0.1, seed=0, jump=DEFAULT_JUMP, reprobe_s=DEFAULT_REPROBE_S):
    """Every policy through one schedule: (world, {name: rows}, {name: summary})."""
    train, test = split(recs)
    if len(test) < 2 or len({r["item_id"] for r in train}) < 3:
        raise ValueError(f"too few documents measured in both {CHOICE}: {len(test)} held out")
    profile, world = ctl.Profile(train, by_length=True), World(test, schedule, rtt_s, noise, seed)
    runs = {name: run(world, profile, **kw) for name, kw in policies(jump, reprobe_s).items()}
    told, oracle = runs["told"][0], runs["oracle"][0]
    return world, {k: rows for k, (rows, _) in runs.items()}, {k: summarize(world, rows, tc, told, oracle) for k, (rows, tc) in runs.items()}


def table(world, summ):
    """Markdown: a row per policy, mean t_e2e per segment, total, vs oracle, picks, picks off the told policy's."""
    head = " | ".join(f"{n} @ {g:g} Gbps, {load:g}x" for n, g, load in world.schedule)
    lines = [f"| policy | {head} | total | vs oracle | doc_kv picks | picks unlike told | re-probes |",
             f"|---|{'---|' * len(world.schedule)}---|---|---|---|---|"]
    for k, s in summ.items():
        off = "-" if k in ("told", "oracle") else f"{sum(s['off_told'])} ({', '.join(map(str, s['off_told']))})"
        probes = f"{s['n_reprobes']}, {s['probes_s'] * 1e3:.0f} ms" if s["probes_s"] else "-"
        lines.append(f"| {k} | {' | '.join(f'{x:.2f} s' for x in s['seg_mean'])} | {s['total']:.0f} s | {s['vs_oracle']:+.1%} | "
                     f"{s['picks']['doc_kv']} | {off} | {probes} |")  # fmt: skip
    return lines


def schedules(first, n_random, seed=0, **kw):
    """first, then n_random random schedules (random_schedule, kw its settings), seeded."""
    rng = np.random.default_rng(seed)
    return [first] + [random_schedule(rng, **kw) for _ in range(n_random)]


BUDGETS = (0.0, 0.02, 0.05, 0.10)  # quality budgets: accuracy (GSM8K) or F1 (documents) below the best, 0-10 points
# the live controller's settings (kvnet.agent --policy cost --recv_load online --online_sender)
FULL = {"policy": "online", "jump": DEFAULT_JUMP, "reprobe_s": DEFAULT_REPROBE_S, "sender_est": True}
ABLATIONS = {  # the full controller, then one piece off at a time
    "full": {},
    "no online link": {"link_est": False},  # the starting link, never updated (the load estimate stays)
    "no jump reset": {"jump": None},
    "no re-probing": {"reprobe_s": 0.0},
    "no load estimate": {"load_est": False},  # neither the receiver's factors nor the sender's
    "no sender estimate": {"sender_est": False},
    "length-blind": {"profile": "blind"},  # one mean time per part (Profile deg 0); GSM8K's profile is one already
}


def held_quality(test, fmts):
    """Each format's mean quality over the held-out items, each once."""
    return {f: st.mean(d[f]["q"] for d in test.values()) for f in fmts}


def best_fixed(fixed, budget, quality=None):
    """The fixed format a quality budget allows, chosen afterwards (a baseline that knows the held-out quality and the
    schedule): the fastest through this world among those whose quality is within budget of the best format's.
    fixed: format -> summary; quality: format -> quality (held_quality: the same in every world; default: the world's
    messages', noisy when a short schedule samples few items)."""
    q = quality or {f: s["quality"] for f, s in fixed.items()}
    top = max(q[f] for f in fixed)
    return min((f for f in fixed if q[f] >= top - budget - 1e-9), key=lambda f: fixed[f]["total"])


def calibration_time(world, rows, allowed):
    """What a calibration at connect costs (kvnet.agent --calibrate), at the first segment's link: the rows of the
    formats the controller may pick (none when it may pick only one: nothing to calibrate), the sender's reading or
    reasoning counted once per item where formats share it (kvnet.agent.sender_mode: every doc_* format one read, GSM8K's
    latent formats one reasoning; text and notes their own)."""
    rows = [r for r in rows if r["fmt"] in allowed] if len(allowed) > 1 else []
    shared = {}
    for r in rows:
        mode = r["fmt"] if r["fmt"] in ("text", "notes") else "shared"
        shared[(r["item_id"], mode)] = r["t_sender_gen"]
    return sum(shared.values()) + sum(sum(ctl.part_times(r).values()) - r["t_sender_gen"] + world.wire(r["payload_bytes"], world.msgs[0][1])
                                      for r in rows)  # fmt: skip


def evaluate(world, profiles, choices, budgets=BUDGETS, ablations=ABLATIONS, quality=None):
    """Every method fixed, then per profile and quality budget (the controller's acc_tol): the controller (FULL and
    each ablation), static, told and oracle, all through one world. profiles: name -> {"by_length": Profile, "blind":
    Profile fit with deg 0, and optionally "calib": the rows a self-calibration measured, kvnet.controller.calibrated}:
    a calibrated controller (FULL and each ablation) pays calibration_time before its first message, counted in its
    total; quality: best_fixed's. Returns {"fixed": {format: summary}, "best_fixed": {budget: format}, "runs": {(profile
    name, budget): {policy: summary}}, "best_allowed": {(profile name, budget): format}, "calib_s": {(profile name,
    budget): seconds}}, summaries as summarize() gives them. best_allowed: the fastest fixed method among those the
    profile allows at that budget (the best the controller could do without choosing per message, given its own quality
    estimates)."""
    fixed = {f: summarize(world, *run(world, None, f"fixed:{f}"), choices=choices) for f in choices}
    out = {"fixed": fixed, "best_fixed": {b: best_fixed(fixed, b, quality) for b in budgets}, "runs": {}, "best_allowed": {},
           "calib_s": {}}  # fmt: skip
    for name, prof in profiles.items():
        for b in budgets:
            kw = {"choices": choices, "acc_tol": b}
            allowed = prof["by_length"].allowed(b, choices)
            out["best_allowed"][(name, b)] = min(allowed, key=lambda f: fixed[f]["total"])
            t_calib = out["calib_s"][(name, b)] = calibration_time(world, prof.get("calib", ()), allowed)
            res = {k: run(world, prof["by_length"], k, **kw) for k in ("told", "oracle", "static")}
            for a, over in ablations.items():
                over = dict(over)
                rows, tc = run(world, prof[over.pop("profile", "by_length")], **{**FULL, **over, **kw})
                res[a] = rows, tc + t_calib
            told, oracle = res["told"][0], res["oracle"][0]
            out["runs"][(name, b)] = {k: summarize(world, rows, tc, told, oracle, choices) for k, (rows, tc) in res.items()}
    return out


def robustness(recs, scheds, rtt_s=0.002, noise=0.1, seed=0, jump=DEFAULT_JUMP, reprobe_s=DEFAULT_REPROBE_S):
    """Every policy over several schedules (schedule k with seed + k): name -> [total time over the told policy's]."""
    out = {}
    for k, sched in enumerate(scheds):
        _, _, summ = compare(recs, sched, rtt_s, noise, seed + k, jump, reprobe_s)
        for name, x in summ.items():
            out.setdefault(name, []).append(x["total"] / summ["told"]["total"] - 1)
    return out


def sweep(recs, schedules, rtt_s=0.002, noise=0.1, seed=0, jumps=(None, 1.5, 2.0, 3.0), reprobes=(0.0, 10.0, 30.0, 60.0, 120.0),
          alphas=(0.3, 0.5)):  # fmt: skip
    """Online settings over several schedules (schedule k with seed + k, as robustness()): per (jump, reprobe_s, alpha)
    the time over the told policy's, mean and worst across schedules. alpha applies to both EWMAs (link and load).
    Tuned on the fitted half (fold 0), so the held-out half that compare() and the live runs use stays untouched."""
    train, test = split(recs, world_fold=0)
    profile = ctl.Profile(train, by_length=True)
    worlds = [World(test, s, rtt_s, noise, seed + k) for k, s in enumerate(schedules)]
    told = [sum(r["t_e2e"] for r in run(w, profile, "told")[0]) for w in worlds]
    out = []
    for jump, rp, a in itertools.product(jumps, reprobes, alphas):
        excess = []
        for w, t in zip(worlds, told):
            rows, tc = run(w, profile, "online", jump, rp, a, a)
            excess.append((sum(r["t_e2e"] for r in rows) + tc) / t - 1)
        out.append({"jump": jump, "reprobe_s": rp, "alpha": a, "mean": st.mean(excess), "worst": max(excess)})
    return sorted(out, key=lambda x: (x["mean"], x["worst"]))


def main():
    p = argparse.ArgumentParser(description="the controller under a schedule of link and receiver-load changes (simulated)")
    p.add_argument("--longqa", nargs="+", required=True, help="kvnet.agent --task longqa outputs with doc_text and doc_kv")
    p.add_argument("--schedule", default=DEFAULT_SCHEDULE, help="n:gbps:load,... (messages, goodput in Gbps, receiver load factor; e.g. 30:3:1.9)")
    p.add_argument("--rtt_ms", type=float, default=2.0)
    p.add_argument("--noise", type=float, default=0.1, help="lognormal sigma of each transfer's time (0 = exact)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jump", type=float, default=DEFAULT_JUMP)
    p.add_argument("--reprobe_s", type=float, default=DEFAULT_REPROBE_S)
    p.add_argument("--sweep", action="store_true", help="tune jump / re-probe / alpha on --schedule plus --n_random schedules")
    p.add_argument("--n_random", type=int, default=20)
    p.add_argument("--json", default=None, help="write every policy's per-message rows here")
    p.add_argument("--tokenizer", default=None,
                   help="count answer tokens for records without n_answer_tokens (e.g. Qwen/Qwen3-0.6B; the pilot's)")
    args = p.parse_args()
    every = ctl.load_jsonl(*args.longqa)
    ctl.register_docs(every)  # every document of the run, oom rows included: the agent's folds (kvnet.controller)
    recs = [r for r in every if not r.get("oom")]  # the receiver ran out of memory: no times
    if args.tokenizer:
        recs = count_answer_tokens(recs, args.tokenizer)
    sched = parse_schedule(args.schedule)
    world, rows, summ = compare(recs, sched, args.rtt_ms / 1e3, args.noise, args.seed, args.jump, args.reprobe_s)
    counted = all(d[f]["answer_tokens"] for d in world.test.values() for f in CHOICE)
    print(f"{len(world.test)} held-out documents ({min(d['n'] for d in world.test.values())}-"
          f"{max(d['n'] for d in world.test.values())} tokens), schedule {schedule_str(sched)}, noise {args.noise:g}, "
          f"answer tokens {'known' if counted else 'unknown'}\n")
    print("\n".join(table(world, summ)))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"schedule": schedule_str(sched), "rows": rows}, f)
    if args.sweep:
        scheds = schedules(sched, args.n_random, args.seed)
        print(f"\nOnline settings, time over the told policy on {len(scheds)} schedules (the one above + {args.n_random} random):\n")
        print("| jump | reprobe_s | alpha | mean | worst |\n|---|---|---|---|---|")
        for x in sweep(recs, scheds, args.rtt_ms / 1e3, args.noise, args.seed):
            print(f"| {x['jump'] or 'off'} | {x['reprobe_s'] or 'off'} | {x['alpha']:g} | {x['mean']:+.1%} | {x['worst']:+.1%} |")


if __name__ == "__main__":
    main()
