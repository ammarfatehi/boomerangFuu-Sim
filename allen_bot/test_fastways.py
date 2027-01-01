"""Speed 22: the way to a place, the navigator and how far a dash gets in Rust (allen_ways.rs) say to the bit what the numpy code of ways.py and routes.py says, wherever he stands, whatever the gates and the pots do."""
import numpy as np
import pytest

from allen_bot import features as F, goals as G, ways as Y
from allen_bot.bodyroute import put_route
from allen_bot.dashahead import reach
from allen_bot.livemap import LiveMap
from allen_bot.rustcore import core
from allen_bot.test_bodyroute import seen
from allen_bot.test_discway import ALL, spots, world

MAPS = (ALL + ",crate_yard").split(",")
same = np.testing.assert_array_equal


def state(rng, nav, L, n):
    """Gates at one of their places or on the way between two, pots whole or broken"""
    mw, pb = L.home[np.zeros(n, np.int64)].copy(), (rng.random((n, L.n_pr)) < rng.choice([0, .3, 1], (n, 1))).astype(np.float32)
    for g, gate in enumerate(nav.gates[0]):
        p = np.array([(q["x"], q["y"]) if isinstance(q, dict) else q for q in gate["positions"]] or [gate["home"]], np.float32)
        a, b, t = p[rng.integers(0, len(p), n)], p[rng.integers(0, len(p), n)], rng.choice([0, .37, .8], (n, 1))
        mw[:, g] = a + (b - a) * t
    return mw, pb


@pytest.mark.parametrize("arena", MAPS)
def test_the_way_to_a_place(monkeypatch, arena):
    assert hasattr(core(), "AllenWays") and hasattr(core(), "AllenArrow"), "build the simulator of this branch"
    from allen_bot import bodyroute; asked, real = [], bodyroute._put_route; monkeypatch.setattr(bodyroute, "_put_route", lambda p, *a: [asked.append(len(p)), real(p, *a)][1])
    n = 150; I, nav, L = world(monkeypatch, arena, n); slow = LiveMap(I, n); rng = np.random.default_rng(5); ai, r = np.zeros(n, np.int64), np.arange(n); R, N = Y.Ways(nav, L), Y.Ways(nav, slow); ways = rare = rows = python = 0
    for t in range(4):
        mw, pb = state(rng, nav, L, n); L.sync(ai, mw, pb); slow.sync(ai, mw, pb); assert R.rust(L) is not None and N.rust(slow) is None
        x = spots(rng, nav, 0, n) + rng.uniform(-.5, .5, (n, 2)).astype(np.float32); q = spots(rng, nav, 0, n) + rng.normal(0, rng.choice([.1, 2.5], (n, 1)), (n, 2)).astype(np.float32)
        v = q - x; d = np.linalg.norm(v, axis=1); u = v / np.maximum(d, 1e-5)[:, None]; far = np.where(r % 9 == 0, -.1, np.minimum(d, rng.uniform(0, 9, n)))
        same(*(reach(l, r, x, u) for l in (L, slow)))
        free = [w.clear(ai, l, r, x, u, far) for w, l in ((R, L), (N, slow))]; same(*free); assert 0 < free[0].mean() < 1
        i, j = np.floor(q - nav.org[0]).astype(int).clip(0, nav.shape[0] - 1).T; to = [(int(a), int(min(a + 3, nav.shape[0][0] - 1)), int(b), int(min(b + 2, nav.shape[0][1] - 1))) if m % 5 == 0 else q[m] for m, (a, b) in enumerate(zip(i, j))]
        for a, b in zip(R.route(ai, x, to, pb, mw, L, r), N.route(ai, x, to, pb, mw, slow, r)): same(a, b)
        a, b = R.to(ai, x, q, pb, mw, L, r), N.to(ai, x, q, pb, mw, slow, r); same(a[0], b[0]); same(a[1], b[1]); ways += np.isfinite(a[1]).sum()
        for shrunk in (None, .4):
            o = seen(nav, x, q, shrunk); path = rng.random((n, 5)).astype(np.float32); path[:, 0] = r % 7 > 0; got = []
            if shrunk is None: k = r % 3 > 0; o[k, 47:49], o[k, 51] = (spots(rng, nav, 0, n)[k] - x[k]) / (2 * nav.half[0]), 1; o[r % 11 == 0, 19] = 0; o[r % 13 == 0, 31:33], o[r % 13 == 0, 35] = o[r % 13 == 0, 15:17], 1  # a second enemy; the first one gone; two in one place
            else: o[r % 5 == 0, 271:275] = [-.999, -.999, .999, .999]; o[:, 15:17], o[:, 19] = (q - x) / (2 * nav.half[0]), 1  # only just begun to shrink: where to can't be told, so the enemy counts
            for w, l, off in ((R, L, "1"), (R, L, "0"), (N, slow, "1")): monkeypatch.setenv("ALLEN_FAST_ARROW", off); nav.ways = w; asked.clear(); got.append(put_route(path.copy(), o, nav, ai, l, r, pb, mw)); python = sum(asked) if len(got) == 1 else python
            same(got[0], got[1]); same(got[0], got[2]); rare += python; rows += n
        if t == 1: monkeypatch.setattr(Y, "TOLD", 3)  # it forgets what it was told and asks again
    assert ways > 300 and len(R.told) < 700 and rare < rows * (.5 if nav.switches[0] else .3), (rare, rows)  # the rest without Python
    monkeypatch.setenv("ALLEN_FAST_WAYS", "0"); assert R.rust(L) is None


@pytest.mark.parametrize("arena", MAPS)
def test_the_navigator(monkeypatch, arena):
    n = 120; I, nav, L = world(monkeypatch, arena, n); slow = LiveMap(I, n); rng = np.random.default_rng(7); ai, r = np.zeros(n, np.int64), np.arange(n); g = [G.Goals(I, n, body=True) for _ in range(2)]; t = g[0].t[0]
    wh, mid = np.repeat(np.array([I[0]["size"]], np.float32), n, 0), np.repeat(np.array([I[0]["center"]], np.float32), n, 0); sw = np.zeros((n, 4), np.float32); f = np.zeros((n, F.DISC_SLICE_END), np.float32); f[:, [F.OPP_SLICE_START + 4, F.DISC_SLICE_START + 6, F.DISC_SLICE_START + 7]] = 1; paid, places = 0, np.zeros((n, G.N_GOALS), int)
    for k in range(4):
        mw, pb = state(rng, nav, L, n); L.sync(ai, mw, pb); slow.sync(ai, mw, pb); lives = [Y.Ways.no_pots(L), Y.Ways.no_pots(slow)]; assert t._rust(lives[0]) and t._rust(lives[1]) is None
        x, foe, disc = (spots(rng, nav, 0, n) + rng.uniform(-.5, .5, (n, 2)).astype(np.float32) for _ in range(3)); c = t.cfg_of(mw); on = rng.random((n, G.N_GOALS)) < .8; to = rng.integers(0, t.n, on.shape); said = []
        for live in lives:
            i, lines = t.stand(c, live, r, x); said.append([i, t.meet(c, i, live, r, disc, 1.2), *t.first(c, i, live, r, x, to, on, lines)])
        for a, b in zip(*said): same(a, b)
        assert t.sides(c, i, i, lives[0], x, foe, i, on[:, 0], 10.) and t.sides(c, i, i, lives[1], x, foe, i, on[:, 0], 10.) is None
        f[:, :2], f[:, F.OPP_SLICE_START:F.OPP_SLICE_START + 2], f[:, F.DISC_SLICE_START:F.DISC_SLICE_START + 2] = (x - mid) / wh * 2, (foe - x) / wh, (disc - x) / wh
        same(*(z.refresh(ai, f, wh, mid, np.zeros((n, 5), np.float32), (mw, sw, pb), np.full(n, k == 0), l) for z, l in zip(g, (L, slow))))
        for z in g: same(z.ok, g[0].ok); same(z.next, g[0].next); same(z.dist, g[0].dist); z.seen = r % G.N_GOALS; z.goal = r % G.N_GOALS
        places += g[0].ok
        now = x + rng.uniform(-.25, .25, x.shape).astype(np.float32); a, b = (z.pay(now, sw, pb) for z in g); same(a, b); paid += (np.abs(a) > .05).sum()
    assert paid > 60 and (places[:, G.COVER:G.AWAY_R + 1].sum(0) > 20).all(), places.sum(0)


def test_code_and_build_of_different_age_fit(monkeypatch):
    """Speed 23: the build of Speed 22 is not given the table with the goal first, and the code of Speed 22 does not give it; the folders on Windows share one build"""
    from allen_bot import rustcore
    from allen_bot.routes import Routes
    n = 60; I, nav, L = world(monkeypatch, "rooms", n); z, r = np.zeros(n, np.int64), np.arange(n); L.sync(z, L.home[z], np.ones((n, L.n_pr), np.float32)); live = Y.Ways.no_pots(L); real, said, args = rustcore.core(), [], []

    class Old:  # what a build of Speed 22 looks like
        AllenWays = real.AllenWays
        AllenSteps = staticmethod(lambda *a: args.append(len(a)) or real.AllenSteps(*a))
    for c in (real, Old):
        monkeypatch.setattr(rustcore, "core", lambda c=c: c)
        t = Routes(I[0], body=True); g = np.random.default_rng(4); p, q = (t.cells[g.integers(0, t.n, n)] + np.float32(.3) for _ in range(2)); assert t._rust(live)
        i = t.stand(z, live, r, p)[0]; said.append([i, *t.sides(z, i, i, live, p, q, i, z == 0, 10.)])
    assert args == [13] and len(said[0]) == 3
    for a, b in zip(*said): same(a, b)


def test_rust_attached_after_the_map_without_pots_was_made(monkeypatch):
    """As the match bot does at the start of a round"""
    from allen_bot.fastpath import attach
    n = 60; I, nav, slow = world(monkeypatch, "crate_yard", n, fast=False); L = LiveMap(I, n); rng = np.random.default_rng(2); ai, r = np.zeros(n, np.int64), np.arange(n); mw, pb = L.home[ai], np.zeros((n, L.n_pr), np.float32); said = []
    x, q = spots(rng, nav, 0, n), spots(rng, nav, 0, n); L.sync(ai, mw, pb); slow.sync(ai, mw, pb); assert Y.Ways.no_pots(L).fast is None; attach(L)
    for l in (L, slow): said.append(Y.Ways(nav, l).route(ai, x, q, pb, mw, l, r))
    assert L.bare.fast is not None and slow.bare.fast is None and said[0][2].any()
    for a, b in zip(*said): same(a, b)


def test_nonsense_is_refused(monkeypatch):
    """Numbers of maps and cells that do not exist end in an error, not in someone else's memory"""
    I, nav, L = world(monkeypatch, "rooms", 2); W = Y.Ways(nav, L); f = W.rust(L); z, two = np.zeros(2, np.int64), np.zeros((2, 2), np.float32); L.sync(z, L.home[z], np.zeros((2, L.n_pr)))
    for bad in (lambda: f.way(L.fast.core, z + 5, z, two, two, np.full((2, 4), -1)), lambda: f.clear(L.fast.core, z + 9, z, two, two, np.ones(2, np.float32)), lambda: f.cfg(9, np.zeros((2, 2), np.uint8), []), lambda: f.cfg(0, np.zeros((2, 2), np.uint8), [])):
        with pytest.raises(ValueError): bad()
