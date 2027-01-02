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
        for d in range(3): f[:, D + d * W:D + d * W + 2], f[:, D + d * W + 6], f[:, D + d * W + 7] = (disc + d - x) / wh, rng.random(n) < .5, rng.choice([0, .5, 1], n, p=[.2, .3, .5])
        size = np.array([i["size"] for i in infos], np.float32)[at]; s = rng.choice([0, .2, .7, 1.0], n).astype(np.float32)[:, None]; side = np.zeros((n, 11), np.float32)
        side[:, :2], side[:, 2:4] = -1 + s * .6 * rng.uniform(.5, 1, (n, 2)), 1 - s * .6; side[:, 4] = (s[:, 0] > 0) & (rng.random(n) < .7)  # D328: small, and it shrinks no more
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


@pytest.mark.parametrize("rust", [True, False])
def test_my_disc_is_the_nearest_one_he_may_take(monkeypatch, rust):
    """D314: his own, or one knocked out of a hand; not the enemy's, and none while he has one in his hand"""
    n = 30; I, nav, L = world(monkeypatch, "rooms", n); z = np.zeros(n, np.int64); rng = np.random.default_rng(2); pb = np.zeros((n, L.n_pr), np.float32); wh, mid = (np.tile(np.array(I[0][k], np.float32), (n, 1)) for k in ("size", "center"))
    x, foe, far, near, his = (spots(rng, nav, 0, n) for _ in range(5)); O, D, W = G.O, G.D, G.W; gap = lambda q: np.hypot(*(q - x).T); far, near = np.where((gap(far) > gap(near))[:, None], far, near), np.where((gap(far) > gap(near))[:, None], near, far)

    def place(*discs, armed=0.0, take=.4):
        monkeypatch.setattr(G, "TAKE", take); monkeypatch.setattr(G, "WALKED", False); g = G.Goals(I, n, body=True); f = np.zeros((n, F.DISC_SLICE_END + 7), np.float32); f[:, :2], f[:, 6] = (x - mid) / wh * 2, armed; f[:, O:O + 2], f[:, O + 4] = (foe - x) / wh, 1
        for d, (q, mine) in enumerate(discs): f[:, D + d * W:D + d * W + 2], f[:, D + d * W + 6], f[:, D + d * W + 7] = (q - x) / wh, 1, mine
        if not rust: g.core = False
        out = g.refresh(z, f, wh, mid, np.zeros((n, 11), np.float32), (L.home[z], np.zeros((n, 4), np.float32), pb), None, L.sync(z, L.home[z], pb)); assert (g.core is not False) == rust; return g.ok[:, G.DISC].copy(), out[:, 4 * G.DISC:4 * G.DISC + 4].copy()
    free, mine = place((his, 0), (near, .5), (far, 1)), place((near, 1)); same(free[1], mine[1]); assert free[0].mean() > .9 and (free[0] == mine[0]).all()
    same(place((near, 1), (far, .5))[1], mine[1]); same(place((near, .5), (far, 1), take=.9)[1], place((far, 1))[1])
    assert not place((his, 0))[0].any() and not place((near, .5), (far, 1), armed=1.0)[0].any() and not place((near, .5), take=.9)[0].any()


def two(I, L, g, x, discs):
    """Nobody near, he stands at x without a disc, and these lie on the ground: one he may take has 1 or .5 -> refresh"""
    n = len(x); z = np.zeros(n, np.int64); wh, mid = (np.tile(np.array(I[0][k], np.float32), (n, 1)) for k in ("size", "center")); pb = np.zeros((n, L.n_pr), np.float32); D, W = G.D, G.W
    f = np.zeros((n, F.DISC_SLICE_END + 7), np.float32); f[:, :2] = (x - mid) / wh * 2
    for d, (q, mine) in enumerate(discs): f[:, D + d * W:D + d * W + 2], f[:, D + d * W + 6], f[:, D + d * W + 7] = (q - x) / wh, 1, mine
    return g.refresh(z, f, wh, mid, np.zeros((n, 11), np.float32), (L.home[z], np.zeros((n, 4), np.float32), pb), None, L.sync(z, L.home[z], pb))


@pytest.mark.parametrize("rust", [True, False])
@pytest.mark.parametrize("arena", ["maze", "square"])
def test_the_nearest_is_the_shortest_walk(monkeypatch, arena, rust):
    """D326: of two he may take the one he is at sooner on foot, wherever the other lies; the enemy's own counts for nothing"""
    n = 120; I, nav, L = world(monkeypatch, arena, n); rng = np.random.default_rng(3); x, a, b, his = (spots(rng, nav, 0, n) for _ in range(4)); new = lambda: G.Goals(I, n, body=True)
    def one(discs):
        g = new(); g.core = None if rust else False; two(I, L, g, x, discs); assert (g.core is not False) == rust; return g.dist[:, G.DISC].copy(), g.next[:, G.DISC].copy(), g.ok[:, G.DISC].copy()
    (da, na, oa), (db, nb, ob), (d, m, ok) = one([(a, 1)]), one([(b, .5)]), one([(his, 0), (a, 1), (b, .5)]); near = np.minimum(np.where(oa, da, 99), np.where(ob, db, 99))
    assert (ok == oa | ob).all() and (d[ok] <= near[ok] + 1.5).all()  # a cell is 1 wide, a step across it 1.4
    sure = ok & (abs(np.where(oa, da, 99) - np.where(ob, db, 99)) > 3); assert sure.sum() > 60; same(m[sure], np.where((da < db)[:, None], na, nb)[sure])
    crow = lambda q: np.hypot(*(q - x).T); assert (sure & ((crow(a) < crow(b)) != (da < db))).sum() >= 4  # where the old way was wrong
    same(d, one([(b, .5), (his, 0), (a, 1)])[0])  # in any order


def test_who_follows_it_arrives(monkeypatch):
    """Allen, 2027-01-02: "whenever it starts heading to that direction, the other boomerang becomes closer". Maze, the way he is told taken to the letter from 150 places, two discs lying still"""
    n = 150; I, nav, L = world(monkeypatch, "maze", n); rng = np.random.default_rng(4); x0, a, b = (spots(rng, nav, 0, n) for _ in range(3)); x0[0], a[0], b[0] = (-10.45, -9.03), (-15.45, -11.03), (-14.45, 4.97)
    def stuck(walked):
        monkeypatch.setattr(G, "WALKED", walked); g, x, going, other = G.Goals(I, n, body=True), x0.copy(), np.ones(n, bool), np.zeros(n, bool)
        for _ in range(500):
            two(I, L, g, x, [(a, 1), (b, .5)]); other |= (g.lever[:, G.DISC] >= 0) | g.crate[:, G.DISC] | ~g.ok[:, G.DISC]  # there he has to hit something
            going &= np.minimum(np.hypot(*(a - x).T), np.hypot(*(b - x).T)) > 1.0; v = g.next[:, G.DISC] - x; l = np.hypot(*v.T)[:, None]; go = going & ~other
            x = np.where(go[:, None], np.where(g.jump[:, [G.DISC]] | (l < .25), g.next[:, G.DISC], x + v / np.maximum(l, 1e-6) * .25), x).astype(np.float32); t = g.t[0]
            for (door, _), (out, _) in zip(getattr(t, "doors", ()), getattr(t, "beyond", ())): x[go & (np.hypot(*(x - t.cells[door]).T) < .3)] = t.cells[out]  # a portal he is led into (D318)
        assert other.sum() < n / 2; return going & ~other
    assert stuck(False)[0] and not stuck(True).any()  # the first version of D326 counted from the middle of his cell: two equally far ones, and it still went on for ever in 6 of 14,000


def test_only_his_own_disc_if_asked_so(monkeypatch):
    monkeypatch.setattr(G, "TAKE", .9); n = 60; I, nav, L = world(monkeypatch, "rooms", n); play(monkeypatch, I, nav, np.zeros(n, np.int64), n, 8, 5, L, LiveMap(I, n))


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
