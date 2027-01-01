"""Speed 32: Goals.refresh and Goals.pay in Rust (allen_goals.rs) say to the bit what the numpy code of goals.py says: all places, ways, inputs and what is kept for the next decision."""
import numpy as np
import pytest

from allen_bot import features as F, goals as G
from allen_bot.livemap import LiveMap
from allen_bot.rustcore import core
from allen_bot.test_discway import spots, world
from allen_bot.test_fastways import MAPS, same, state

KEPT = ("goal", "held", "seen", "ask", "me", "next", "ok", "dist", "jump", "lever", "crate", "sw", "pb", "new")


def play(monkeypatch, infos, navs, ai, n, steps, seed, fast, slow):
    """Both versions through the same made-up decisions -> what happened"""
    rng = np.random.default_rng(seed); g = [G.Goals(infos, n, body=True) for _ in range(2)]; g[1].core = False; count = dict.fromkeys(("paid", "sudden", "lever", "jump", "crate", "ok", "chosen", "nobody"), 0)
    at = np.maximum(ai, 0); wh, mid = (np.array([i[k] for i in infos], np.float32)[at] for k in ("size", "center")); sw = np.zeros((n, 4), np.float32); pr = fast.n_pr
    pb, mw = np.zeros((n, pr), np.float32), fast.home[at].copy(); x = np.zeros((n, 2), np.float32)
    for a in range(len(infos)): r = at == a; x[r] = spots(rng, navs, a, int(r.sum()))
    for k in range(steps):
        for a in range(len(infos)):
            r = np.nonzero(at == a)[0]; move = r[rng.random(len(r)) < .1]
            if len(move) and navs.gates[a]: mw[move, :len(navs.gates[a])] = np.array([[(lambda q: (q["x"], q["y"]) if isinstance(q, dict) else tuple(q))(gt["positions"][rng.integers(len(gt["positions"]))]) if gt["positions"] else gt["home"] for gt in navs.gates[a]] for _ in move], np.float32)
        sw = np.maximum(sw - 1 / 30, 0); hit = rng.random(sw.shape) < .05; sw[hit] = 1.0; pb[rng.random(pb.shape) < .03] = 1.0; reset = rng.random(n) < .05; pb[reset] = 0.0
        for a in range(len(infos)):  # on a shore or at a lever: ways that begin with a dash or a slash are rare elsewhere
            t = g[0].t[a]; here = np.nonzero((t.kind[0] == 1).sum(1) > t.n // 10)[0], np.nonzero(t.hits.any(0))[0]; r = np.nonzero((at == a) & (rng.random(n) < .3))[0]
            for c, r in zip(here, (r[::2], r[1::2])):
                if len(c) and len(r): x[r] = t.cells[rng.choice(c, len(r))] + rng.uniform(-.3, .3, (len(r), 2)).astype(np.float32)
        live = [l.sync(np.maximum(ai, 0), mw, pb) for l in (fast, slow)]
        foe, disc = (np.concatenate([spots(rng, navs, a, n)[None] for a in range(len(infos))])[at, np.arange(n)] + rng.normal(0, .4, (n, 2)).astype(np.float32) for _ in range(2)); jump = rng.random(n) < .1; x[jump] = foe[jump][:, ::-1]; x = x + rng.uniform(-.3, .3, x.shape).astype(np.float32)
        f = np.zeros((n, F.DISC_SLICE_END + 7), np.float32); f[:, :2] = (x - mid) / wh * 2; O, D, W = G.O, G.D, G.W
        f[:, O:O + 2], f[:, O + 4], f[:, 6] = (foe - x) / wh, rng.random(n) < .9, rng.random(n) < .3
        for d in range(3): f[:, D + d * W:D + d * W + 2], f[:, D + d * W + 6], f[:, D + d * W + 7] = (disc + d - x) / wh, rng.random(n) < .5, rng.random(n) < .8
        size = np.array([i["size"] for i in infos], np.float32)[at]; s = rng.choice([0, .2, .7, 1.0], n).astype(np.float32)[:, None]; side = np.zeros((n, 11), np.float32)
        side[:, :2], side[:, 2:4] = -1 + s * .6 * rng.uniform(.5, 1, (n, 2)), 1 - s * .6; side[:, 4] = s[:, 0] > 0
        out = [z.refresh(ai, f, wh, mid, side, (mw, sw, pb), reset if k else None, l) for z, l in zip(g, live)]; same(*out)
        for name in KEPT: same(*(getattr(z, name) for z in g), err_msg=name)
        for name in ("cfg", "cd", "mw", "still"): same(*(getattr(z.gates, name) for z in g), err_msg=name)
        on = ai >= 0; z = g[0]; count["sudden"] += int((side[on, 4] > 0).sum()); count["nobody"] += int((~on).sum())
        for name in ("lever", "jump", "crate", "ok"): count[name] += int((getattr(z, name)[on] > (-1 if name == "lever" else 0)).sum())
        pick = np.where(rng.random(n) < .3, rng.integers(0, G.N_GOALS, n), np.maximum(z.goal, 0)); pick = np.where(z.ok[np.arange(n), pick], pick, G.CENTER); count["chosen"] += int((z.goal >= 0).sum())
        for z in g:
            z.choose(pick)
            if k % 2: z.seen = z.goal.copy()  # as the navigator does
        step = rng.normal(0, .15, x.shape).astype(np.float32); now = x + step; sw2 = sw.copy(); sw2[rng.random(sw.shape) < .1] = 1.0; pb2 = np.maximum(pb, rng.random(pb.shape) < .05).astype(np.float32)
        a, b = (z.pay(now, sw2, pb2) for z in g); same(a[on], b[on]); count["paid"] += int((np.abs(a[on]) > .05).sum()); x = now
    return count


@pytest.mark.parametrize("arena", MAPS)
def test_one_map(monkeypatch, arena):
    assert hasattr(core(), "AllenGoals"), "build the simulator of this branch"
    n = 90; I, nav, L = world(monkeypatch, arena, n); c = play(monkeypatch, I, nav, np.zeros(n, np.int64), n, 14, 3, L, LiveMap(I, n))
    assert c["paid"] > 100 and c["sudden"] > 200 and c["ok"] > 5000 and c["chosen"] > 300, c


def test_every_thing_happens(monkeypatch):
    """Levers, jumps over water, crates, seats where nobody plays, and maps mixed in one call"""
    n = 240; I, nav, L = world(monkeypatch, ",".join(MAPS), n); assert len(I) > 5; rng = np.random.default_rng(1); ai = rng.integers(-1, len(I), n); c = play(monkeypatch, I, nav, ai, n, 25, 4, L, LiveMap(I, n))
    assert min(c[k] for k in ("lever", "jump", "crate", "nobody", "paid", "sudden")) > 100, c


def test_switched_off_or_missing_it_is_numpy(monkeypatch):
    n = 20; I, nav, L = world(monkeypatch, "rooms", n); z = np.zeros(n, np.int64); L.sync(z, L.home[z], np.zeros((n, L.n_pr), np.float32)); g = G.Goals(I, n, body=True); assert g.rust(L) is not None and g.rust(None) is None and g.rust(LiveMap(I, n)) is None
    for k in ("ALLEN_FAST_GOALS", "ALLEN_FAST_WAYS"):
        monkeypatch.setenv(k, "0"); assert g.rust(L) is None; monkeypatch.delenv(k)
    assert g.rust(L) is not None and G.Goals(I, n).rust(L) is None
    from allen_bot import rustcore

    class Old:  # a build from before
        AllenWays, AllenSteps = core().AllenWays, core().AllenSteps
    monkeypatch.setattr(rustcore, "core", lambda: Old); assert G.Goals(I, n, body=True).rust(L) is None
