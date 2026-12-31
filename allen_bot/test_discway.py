"""D270: the direction to its own disc is the way to walk there: who follows it gets there, nothing changes where he can walk straight to it, and it is the same in training, as a pool opponent,
in the quick exam and in a match."""
import numpy as np
import pytest
import torch

from allen_bot import features as F, ways as Y
from allen_bot.discway import DIR, FAR, MINE, PLACES, put_way
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_way
from allen_bot.test_shield import KW

SLOT = lambda k: F.DISC_SLICE_START + k * F.DISC_FEAT_DIM
ALL = "rooms,maze,enclosed,square,temple,pinball"


def world(monkeypatch, arenas, n, fast=True):
    monkeypatch.setenv("ALLEN_ARENAS", arenas)
    from allen_bot.env import AllenVecEnv
    from allen_bot.fastpath import attach
    from allen_bot.livemap import LiveMap
    e = AllenVecEnv(num_envs=2, **KW); L = LiveMap(e.arena_infos, n)
    return e.arena_infos, e.zonenav, attach(L) if fast else L


def spots(rng, nav, a, n):
    from allen_bot.livemap import LiveMap
    if getattr(nav, "ways", None) is None: nav.ways = Y.Ways(nav, LiveMap(nav.mis[:len(nav.mis) // 2], 1))
    c = np.argwhere(nav.ways._edges(a, *nav._state(a, None, None))[1] > 0)  # not where a gate stands
    return (nav.org[a] + c[rng.integers(0, len(c), n)] + 0.5).astype(np.float32)


def fits(L, rows, p, u, far):
    """His whole body gets through there: the walls and gates as the simulator has them, not as the route code thinks"""
    hit, *_ = L.cast(rows, p[:, 0], p[:, 1], u[:, 0].astype(np.float32), u[:, 1].astype(np.float32), np.asarray(far, np.float32), .475); assert not hit.any(), (p[hit], u[hit])


@pytest.mark.parametrize("arena", ALL.split(","))
def test_who_follows_it_gets_there(monkeypatch, arena):
    n = 60; I, nav, L = world(monkeypatch, arena, n); rng = np.random.default_rng(3); W = Y.Ways(nav, L); ai = np.zeros(n, np.int64); mw, pb = L.home[ai], np.zeros((n, L.n_pr)); L.sync(ai, mw, pb)
    x, q = spots(rng, nav, 0, n), spots(rng, nav, 0, n) + rng.uniform(-.4, .4, (n, 2)).astype(np.float32); there = np.zeros(n, bool); left = None
    for _ in range(700):
        i = np.nonzero(~there)[0]; off = q[i] - x[i]; d = np.linalg.norm(off, axis=1); there[i[d <= 1.239]] = True; i, off, d = (z[d > 1.239] for z in (i, off, d))
        if i.size == 0: break
        u = (off / d[:, None]).astype(np.float32); b = np.nonzero(~W.straight(ai[i], L, i, x[i], off))[0]; way, far = W.to(ai[i[b]], x[i[b]], q[i[b]], pb[i[b]], mw[i[b]], L, i[b]); assert np.isfinite(far).all(); u[b] = way; fits(L, i, x[i], u, np.where(np.isin(np.arange(len(i)), b), np.minimum(.12, np.linalg.norm(nav.org[0] + np.floor(x[i] - nav.org[0]) + .5 - x[i], axis=1)), np.maximum(d - 1.2, 0)))
        if left is not None: assert (far <= left[i[b]] + .2).all(), (far - left[i[b]]).max()  # each step makes the way shorter: no circles
        left = np.full(n, np.inf); left[i[b]] = far; go = np.full(len(i), .12, np.float32)
        for _ in range(3):  # he slides along what he meets, as in the game
            hit, f, nx, ny, _z = L.cast(i, x[i, 0], x[i, 1], u[:, 0], u[:, 1], go, .5); s = np.where(hit, np.maximum(f - .005, 0), go); x[i] += (u * s[:, None]).astype(np.float32); N = np.stack([nx, ny], 1)
            v = u - N * np.minimum((u * N).sum(1), 0)[:, None]; m = np.linalg.norm(v, axis=1); go = np.where(hit & (m > .05), (go - s) * m, 0).astype(np.float32); u = np.where((m > .05)[:, None], v / np.maximum(m, 1e-6)[:, None], u).astype(np.float32)
        assert not L.over_hazard(i, x[i]).any()
    assert there.all(), (x[~there], q[~there])


def test_where_carrot_was_stuck(monkeypatch):
    """The two places of the replays of Dec 30: on enclosed between a wall and a pot, on maze at a wall with the disc behind it."""
    I, nav, L = world(monkeypatch, "enclosed,maze", 2); ai = np.array([0, 1]); mw, pb = L.home[ai], np.zeros((2, L.n_pr)); L.sync(ai, mw, pb); W = Y.Ways(nav, L)
    me, q = np.array([[2.91, 4.28], [7.91, -2.34]], np.float32), np.array([[5.4, 9.6], [7.9, -6.5]], np.float32); u, far = W.to(ai, me, q, pb, mw, L, ai); assert np.isfinite(far).all()
    assert W.clear(ai, L, ai, me, u, np.full(2, .4)).all()  # he can walk that way
    assert not W.straight(ai, L, ai, me, q - me).any()


def test_pots_gates_and_switches(monkeypatch):
    I, nav, L = world(monkeypatch, "pinball,maze,square", 3); W = Y.Ways(nav, L); rng = np.random.default_rng(1); seen = np.zeros(3, int)
    for a in (0, 1, 2):
        ai = np.full(3, a); mw, whole = L.home[ai], np.zeros((3, L.n_pr))
        for _ in range(150):
            me, q = spots(rng, nav, a, 3), spots(rng, nav, a, 3); L.sync(ai, mw, whole); u, far = W.to(ai, me, q, whole, mw, L, np.arange(3)); L.sync(ai, mw, whole + 1); v, near = W.to(ai, me, q, whole + 1, mw, L, np.arange(3))
            assert (near <= far + 1.5).all(), (near - far).max(); seen[a] += (near < far - 2).sum()  # broken pots: some ways get shorter, none longer (the last stretch is measured in cells or straight on: up to 1.3 apart)
            assert np.isfinite(far).all()  # with gates shut there is a switch
    assert seen[0] > 5 and seen[1] == seen[2] == 0


def test_the_way_goes_around_a_gate_where_it_stands_now(monkeypatch):
    I, nav, L = world(monkeypatch, "maze,square", 40); W = Y.Ways(nav, L); rng = np.random.default_rng(2); other = asked = 0
    for a in (0, 1):
        ai = np.full(40, a); pb = np.zeros((40, L.n_pr)); home = L.home[ai]
        for g, gate in enumerate(nav.gates[a]):
            for p in gate["positions"]:
                mw = home.copy(); mw[:, g] = p; L.sync(ai, mw, pb); key, e = W._edges(a, *nav._state(a, pb[0], mw[0])); c = np.argwhere(e > 0); me, q = ((nav.org[a] + c[rng.integers(0, len(c), 40)] + .5).astype(np.float32) for _ in "ab")
                b = np.nonzero(~W.straight(ai, L, np.arange(40), me, q - me))[0]; u, far = W.to(ai[b], me[b], q[b], pb[b], mw[b], L, b); ok = np.isfinite(far); asked += ok.sum(); fits(L, b[ok], me[b][ok], u[ok], np.full(ok.sum(), .3))
                was = W._edges(a, *nav._state(a, pb[0], home[0]))[1]; other += (was != e).any()
    assert asked > 100 and other > 0, (asked, other)


def test_a_disc_he_cannot_reach(monkeypatch):
    """Off the map (it flew out of square): the way to where it is nearest, and there the straight line, not a direction that jumps about."""
    I, nav, L = world(monkeypatch, "square", 1); W = Y.Ways(nav, L); ai = np.zeros(1, np.int64); mw, pb = L.home[ai], np.zeros((1, L.n_pr)); L.sync(ai, mw, pb); me, q = np.array([[-12.7, 1.3]], np.float32), np.array([[-22.18, -9.11]], np.float32); was = np.inf
    for t in range(400):
        u, far = W.to(ai, me, q, pb, mw, L, ai)
        if not np.isfinite(far[0]): break
        assert far[0] < was + .1 and far[0] > np.linalg.norm(q - me) - 1.7; was = far[0]; me = me + u * .1  # the whole way is told, also the part he can't walk
    assert 20 < t < 400 and np.linalg.norm(q - me) < 9


def test_rust_and_python_measure_the_same(monkeypatch):
    from bfu_sim import _sim_core
    if not hasattr(_sim_core.AllenFeat, "walk_field"): pytest.skip("an older simulator")
    I, nav, L = world(monkeypatch, "maze,rooms", 1); W = Y.Ways(nav, L)
    class Old: pass
    for a in (0, 1):
        e = W._edges(a, *nav._state(a, None, None))[1]; c = [(int(x), r) for x, r in zip(np.flatnonzero(e)[[3, 200]], (0.0, 1.5))]; fast = Y._field(e, c)
        with monkeypatch.context() as m: m.setattr(_sim_core, "AllenFeat", Old); slow = Y._field(e, c)
        np.testing.assert_allclose(fast, slow, atol=1e-4); assert np.isfinite(fast).sum() > 300


def test_a_net_with_the_mark():
    from allen_bot.test_widen import nets
    a, _, obs, priv = nets(); sd = a.state_dict(); w = sd | {"actor_enc.disc_way": torch.tensor(1.0)}; assert ckpt_has_way(w) and not ckpt_has_way(sd) and arch_from_state_dict(w)["way"] and not arch_from_state_dict(sd)["way"]
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv); b.load_state_dict(w, strict=True)
    from allen_bot.submission_v2 import KNOWN
    assert "disc_way" in KNOWN


def test_training_and_the_pool_are_told_the_same(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", ALL); from allen_bot.env import AllenVecEnv; from allen_bot.snapshot import SnapshotPool
    from allen_bot.fastpath import attach
    from allen_bot.livemap import LiveMap
    envs = [AllenVecEnv(num_envs=48, disc_way=t, **KW) for t in (True, False)]; env = envs[0]; arch = dict(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lstm=16)
    torch.manual_seed(1); told = AllenPolicy(way=True, **arch); plain = AllenPolicy(**arch)
    for e in envs:
        torch.manual_seed(5); e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.; e.pool.add_net(told); e.pool.add_net(plain)
        for i in range(48): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    from allen_bot import snapshot; heard = []; was = env.pool._true_inputs
    def spy(feat, obs, nav, ai, walls, rows, *a): before = feat.copy(); heard.append((nav, before, obs.copy(), ai.copy(), rows.copy(), put_way(feat, obs, nav, ai, walls, rows, *a).copy())); return feat
    monkeypatch.setattr(snapshot, "put_way", spy); said = []
    def listen(env_, feat, own, base, raw, ai, tru, *a): was(env_, feat, own, base, raw, ai, tru, *a); said.append((feat.copy(), env_.snap_idx[:, 1].copy(), tru.copy()))
    env.pool._true_inputs = listen
    mine = np.array([SLOT(k) + c for k in range(F.N_DISC) for c in MINE]); rest = np.delete(np.arange(env.obs_dim), mine); r = np.random.default_rng(0); turned = pool = same = 0
    for t in range(300):
        o, p = (e.learner_obs().copy() for e in envs); np.testing.assert_array_equal(o[:, rest], p[:, rest])  # nothing else changes
        for k in range(F.N_DISC):
            s = slice(SLOT(k), SLOT(k + 1)); own = (p[:, SLOT(k) + 6] > .5) & (p[:, SLOT(k) + 7] > .5); other = (o[:, s] != p[:, s]).any(1); assert not (other & ~own).any(); turned += other.sum(); same += (own & ~other).sum()
            u = o[other][:, [SLOT(k) + DIR, SLOT(k) + DIR + 1]]; np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1, atol=1e-5); assert (o[other, SLOT(k) + FAR] >= p[other, SLOT(k) + FAR] - 1e-5).all()  # a way is never shorter than the straight line
        x = np.stack([r.integers(0, 53, 48)] + [np.zeros(48, np.int64)] * 3, -1); ai = env.get_arena_indices().copy(); mw, _, pb = (np.array(q) for q in env.vec.get_map_dynamic())
        for e in envs: torch.manual_seed(t); e.step(x); e.pop_infos()
        f, who, tru = said[-1]; nav, before, raw, ai_, k, after = [h for h in heard if h[0] is env.zonenav][-1]; np.testing.assert_array_equal(k, np.nonzero(tru & (who == 0))[0]); np.testing.assert_array_equal(ai_, ai[k])  # only the net with the mark
        np.testing.assert_array_equal(f[k][:, mine], after[:, mine]); heard.clear()
        if t % 5 == 0 and k.size:  # by hand, with the routes of the other training
            h = put_way(before.copy(), raw, envs[1].zonenav, ai[k], attach(LiveMap(env.arena_infos, 48)).sync(ai, mw, pb), k, env.arena_wh[ai[k]], env.arena_centers[ai[k]], pb[k], mw[k]); np.testing.assert_allclose(h, after, atol=1e-6); pool += (h != before).any(1).sum()
    assert turned > 200 and same > 200 and pool > 20, (turned, same, pool)
    with pytest.raises(ValueError): AllenVecEnv(num_envs=4, disc_way=True, **{**KW, "true_inputs": False, "recall_feats": False, "menu": False})


def test_the_quick_exam_and_a_match_see_the_same(tmp_path):
    from allen_bot import field_eval, quickexam as Q, submission_v2 as S
    from allen_bot.test_quickexam import FULL, RECIPE
    from bfu_sim.scoring import DeathMatchScore
    from tournament.backends import SimBackend
    who = {}
    for name, seed, way in (("a", 1, True), ("b", 2, True), ("deaf", 1, False)):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "way": way}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1)
            torch.manual_seed(seed + 9)
            for h in p.actor_heads: h.weight.normal_(std=.3)
        torch.save(p.state_dict(), tmp_path / f"{name}.pt"); S.export(str(tmp_path / f"{name}.pt"), str(tmp_path / f"{name}.npz")); who[name] = ("net", str(tmp_path / f"{name}.npz"), False)
    be = SimBackend(record_replays=False); bots = {(s, x): field_eval._make(who[x][1], 0, False) for s in (0, 1) for x in who}; got = {}
    for me in ("a", "deaf"):
        jobs = [(me, "b", k, 4000 + 7 * k) for k in range(12)]; it = iter(jobs); got[me] = {j[2]: (w, t) for j, w, _, t in Q.Table(who, 5, False).play(lambda: next(it, None))}
        for a, b, k, seed in jobs[:6] if me == "a" else jobs[:2]:
            pair = [bots[0, a], bots[1, b]]; pair[0].seed, pair[1].seed = seed, seed + 101; r = be.play_round(pair if k % 2 == 0 else pair[::-1], Q.MAPS[(k // 2) % 6], seed, scorer=DeathMatchScore(2, 1000))
            assert got[me][k] == (r.winner_seat, r.ticks), (me, k)
    assert got["a"] != got["deaf"]  # it listens
