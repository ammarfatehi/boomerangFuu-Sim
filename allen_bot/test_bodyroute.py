"""D272: who follows the arrow (to the enemy, or in sudden death to the area that stays) or the navigator to the letter gets there: he never sticks and never falls. Without the switch nothing changes,
and it is the same in training, as a pool opponent, in the quick exam and in a match."""
import numpy as np
import pytest
import torch

from allen_bot import features as F, goals as G, routes as T
from allen_bot.bodyroute import put_route
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_route
from allen_bot.test_discway import ALL, spots, world
from allen_bot.test_shield import KW
from allen_bot.zonenav import PATH_DIM


def slide(L, i, x, u, go):
    """He walks the lengths go along u and slides along what he meets, as in the game"""
    u, go = u.astype(np.float32), go.astype(np.float32)
    for _ in range(3):
        hit, f, nx, ny, _z = L.cast(i, x[i, 0], x[i, 1], u[:, 0], u[:, 1], go, .5); s = np.where(hit, np.maximum(f - .005, 0), go); x[i] += (u * s[:, None]).astype(np.float32); N = np.stack([nx, ny], 1)
        v = u - N * np.minimum((u * N).sum(1), 0)[:, None]; m = np.linalg.norm(v, axis=1); go = np.where(hit & (m > .05), (go - s) * m, 0).astype(np.float32); u = np.where((hit & (m > .05))[:, None], v / np.maximum(m, 1e-6)[:, None], u).astype(np.float32)


def seen(nav, x, foe, shrunk=None):
    o = np.zeros((len(x), 277), np.float32); h = nav.half[0]; o[:, :2] = (x - nav.centers[0]) / h; o[:, 271:275] = [-1, -1, 1, 1]
    if shrunk is None: o[:, 15:17] = (foe - x) / (2 * h); o[:, 19] = 1
    else: end = np.minimum(5 / 1.7556 / h, 1); r = 1 - shrunk * (1 - end); o[:, 271:273], o[:, 273:275], o[:, 275] = -r, r, 1
    return o


def slash(nav, L, x, u, pb, mw):
    """What a slash in front of him does: the switch he stands at, else the first pot"""
    for s, sw in enumerate(nav.switches[0]):
        v = np.array(sw["pt"]) - x
        if np.hypot(*v) <= 1.45 and v @ u > .99 * np.hypot(*v): mw[:len(nav.gates[0])] = nav._toggled(0, nav._state(0, pb, mw)[0], s); return
    from allen_bot.mapgrid import _pts_in_shape
    for d in np.arange(.3, 2.1, .1):
        for w in (0, -.45, .45):
            for k, p in enumerate(nav.mis[0].get("breakable_props") or []):
                if not pb[k] and p.get("blocks_movement", True) and _pts_in_shape(np.array([x[0] + u[0] * d - u[1] * w]), np.array([x[1] + u[1] * d + u[0] * w]), p.get("shape", p))[0]: pb[k] = 1; return


@pytest.mark.parametrize("arena", (ALL + ",crate_yard").split(","))
@pytest.mark.parametrize("shrunk", (None, .4))
def test_who_follows_the_arrow_gets_there(monkeypatch, arena, shrunk):
    n = 50; I, nav, L = world(monkeypatch, arena, n); rng = np.random.default_rng(4); ai = np.zeros(n, np.int64); mw, pb = L.home[ai], np.zeros((n, L.n_pr), np.float32); L.sync(ai, mw, pb)
    x, foe = spots(rng, nav, 0, n), spots(rng, nav, 0, n) + rng.uniform(-.2, .2, (n, 2)).astype(np.float32); there = np.zeros(n, bool); used = 0
    for _ in range(900):
        i = np.nonzero(~there)[0]
        if i.size == 0: break
        o = seen(nav, x[i], foe[i], shrunk); was = nav.biased_feats(ai[i], o, pb=pb[i], mw=mw[i])[0]; p = put_route(np.array(was), o, nav, ai[i], L, i, pb[i], mw[i]); u = p[:, 1:3]
        d = np.linalg.norm(u, axis=1); near = d == 0 if shrunk else np.linalg.norm(foe[i] - x[i], axis=1) <= 1.25; there[i[near]] = True; i, u, p, d = i[~near], u[~near], p[~near], d[~near]
        np.testing.assert_allclose(d, 1, atol=1e-5); used += int(p[:, 4].sum())
        for m in np.nonzero(p[:, 4] > .5)[0]: slash(nav, L, x[i[m]], u[m], pb[i[m]], mw[i[m]])
        L.sync(ai, mw, pb); slide(L, i, x, u, np.full(len(i), .12)); assert not L.over_hazard(i, x[i]).any()
    assert there.all(), (x[~there], foe[~there])
    if arena == "crate_yard": assert used > 0


@pytest.mark.parametrize("arena", ALL.split(","))
def test_who_follows_the_navigator_gets_there(monkeypatch, arena):
    """To the enemy, his disc, the middle and the key spots of the map: walking, over water by dashes that go the lengths and the directions the menu has, through levers and crates when the flags say so"""
    n = 60; I, nav, L = world(monkeypatch, arena, n); rng = np.random.default_rng(6); ai = np.zeros(n, np.int64); mw, pb, sw = L.home[ai], np.zeros((n, L.n_pr), np.float32), np.zeros((n, 4), np.float32); L.sync(ai, mw, pb)
    x, foe, disc = spots(rng, nav, 0, n), spots(rng, nav, 0, n), spots(rng, nav, 0, n) + rng.uniform(-.4, .4, (n, 2)).astype(np.float32); g = G.Goals(I, n, body=True); t = g.t[0]; there = np.zeros(n, bool); i = np.arange(n)
    place = np.array([G.ENEMY, G.DISC, G.CENTER, G.SPOT, G.SPOT + 1, G.SPOT + 2])[i % 6]; wh, mid = np.repeat(np.array([I[0]["size"]], np.float32), n, 0), np.repeat(np.array([I[0]["center"]], np.float32), n, 0)
    f = np.zeros((n, F.DISC_SLICE_END), np.float32); f[:, [F.OPP_SLICE_START + 4, F.DISC_SLICE_START + 6, F.DISC_SLICE_START + 7]] = 1
    for s in range(900):
        f[:, :2], f[:, F.OPP_SLICE_START:F.OPP_SLICE_START + 2], f[:, F.DISC_SLICE_START:F.DISC_SLICE_START + 2] = (x - mid) / wh * 2, (foe - x) / wh, (disc - x) / wh
        g.refresh(ai, f, wh, mid, np.zeros((n, 5), np.float32), (mw, sw, pb), np.full(n, s == 0), L); sw[:] = np.maximum(sw - .05, 0); assert g.ok[i, place].all(); to = g.next[i, place]
        there |= np.where(place <= G.DISC, np.linalg.norm(np.where((place == G.ENEMY)[:, None], foe, disc) - x, axis=1) <= 1.239, g.dist[i, place] < .35)
        if there.all(): break
        for k in np.nonzero(~there)[0]:
            v = to[k] - x[k]; l = max(np.hypot(*v), 1e-6); lever = g.lever[k, place[k]]; here = np.array([k])
            if g.jump[k, place[k]]:
                a = np.arctan2(v[1], v[0]) + rng.uniform(-np.pi / 16, np.pi / 16); slide(L, here, x, np.array([[np.cos(a), np.sin(a)]]), np.array([rng.uniform(T.D_SAFE, T.D_FULL)])); assert not L.over_hazard(here, x[here])[0], (x[k], to[k]); continue
            if lever >= 0: c = t.flip[int(t.cfg_of(mw[here])[0])][lever]; sw[k, lever] = 1; mw[k, :len(t.gate_pos)] = [ps[min(t.cfgs[c][z], len(ps) - 1)] for z, ps in enumerate(t.gate_pos)]; continue
            if g.crate[k, place[k]]: slash(nav, L, x[k], v / l, pb[k], mw[k])
            L.sync(ai, mw, pb); slide(L, here, x, v[None] / l, np.array([min(l, .12)])); assert not L.over_hazard(here, x[here])[0]
        L.sync(ai, mw, pb)
    assert there.all(), (place[~there], x[~there], g.next[~there, place[~there]])


@pytest.mark.parametrize("arena", ("rooms", "maze", "crate_yard"))
def test_the_walking_pay_is_for_getting_closer(monkeypatch, arena):
    """Who walks the way he is shown gets full pay; who pushes at a wall gets nothing; and there and back again pays nothing either: with the line to the next point as the measure it did in 1 place of 20, without end"""
    n = 200; I, nav, L = world(monkeypatch, arena, n); rng = np.random.default_rng(12); ai, i = np.zeros(n, np.int64), np.arange(n); mw, pb, sw = L.home[ai], np.ones((n, L.n_pr), np.float32), np.zeros((n, 4), np.float32); L.sync(ai, mw, pb)
    x, disc = spots(rng, nav, 0, n) + rng.uniform(-.3, .3, (n, 2)).astype(np.float32), spots(rng, nav, 0, n); g = G.Goals(I, n, body=True); wh, mid = np.repeat(np.array([I[0]["size"]], np.float32), n, 0), np.repeat(np.array([I[0]["center"]], np.float32), n, 0)
    f = np.zeros((n, F.DISC_SLICE_END), np.float32); f[:, [F.OPP_SLICE_START + 4, F.DISC_SLICE_START + 6, F.DISC_SLICE_START + 7]] = 1; away = np.linalg.norm(disc - x, axis=1) > 2.5
    def look(x):
        f[:, :2], f[:, F.OPP_SLICE_START:F.OPP_SLICE_START + 2], f[:, F.DISC_SLICE_START:F.DISC_SLICE_START + 2] = (x - mid) / wh * 2, (disc - x) / wh, (disc - x) / wh
        g.refresh(ai, f, wh, mid, np.zeros((n, 5), np.float32), (mw, sw, pb), None, L); g.seen[:] = G.DISC; return away & (g.dist[:, G.DISC] < 39) & ~g.jump[:, G.DISC] & (g.lever[:, G.DISC] < 0)
    def step(v, far=.25): y = x.copy(); slide(L, i, y, v / np.maximum(np.linalg.norm(v, axis=1), 1e-6)[:, None], np.full(n, far)); return y, ~L.over_hazard(i, y)
    ok = look(x); y, dry = step(g.next[:, G.DISC] - x); w = g.pay(y)[ok & dry & (np.linalg.norm(g.next[:, G.DISC] - x, axis=1) > .3)]; assert w.mean() > .93 and (w > .5).mean() > .97, (w.mean(), w.min())
    assert np.abs(g.pay(x)[ok]).max() < 1e-3  # stands, or pushes at a wall
    most = np.full(n, -9.0)
    for z in range(16):
        a = 2 * np.pi * z / 16; one = look(x); y, dry = step(np.tile([np.cos(a), np.sin(a)], (n, 1))); s = g.pay(y); two = look(y); s = s + g.pay(x); most = np.where(one & two & dry, np.maximum(most, s), most)
    assert (most > .2).mean() <= .02 and most.max() < 1.3, np.sort(most)[-6:]


def test_one_row_and_many_rust_and_numpy_say_the_same(monkeypatch):
    """The match bot asks for one row at a time, on numpy where there is no Rust"""
    n = 24; I, nav, L = world(monkeypatch, "rooms,pinball", n); _, _, slow = world(monkeypatch, "rooms,pinball", 1, fast=False); rng = np.random.default_rng(8); from allen_bot.zonenav import ZoneNav
    for a in (0, 1):
        ai = np.full(n, a); mw, pb = L.home[ai], (rng.random((n, L.n_pr)) < .3).astype(np.float32); L.sync(ai, mw, pb); x, foe, disc = (spots(rng, nav, a, n) for _ in range(3)); wh, mid = np.array([I[a]["size"]], np.float32), np.array([I[a]["center"]], np.float32)
        f = np.zeros((n, F.DISC_SLICE_END), np.float32); f[:, [F.OPP_SLICE_START + 4, F.DISC_SLICE_START + 6, F.DISC_SLICE_START + 7]] = 1; f[:, :2], f[:, F.OPP_SLICE_START:F.OPP_SLICE_START + 2], f[:, F.DISC_SLICE_START:F.DISC_SLICE_START + 2] = (x - mid) / wh * 2, (foe - x) / wh, (disc - x) / wh
        many = G.Goals(I, n, body=True); said = many.refresh(ai, f, np.repeat(wh, n, 0), np.repeat(mid, n, 0), np.zeros((n, 5), np.float32), (mw, np.zeros((n, 4), np.float32), pb), None, L)
        o = np.zeros((n, 277), np.float32); o[:, :2], o[:, 15:17], o[:, 19], o[:, 271:275] = (x - mid) / wh * 2, (foe - x) / wh, 1, [-1, -1, 1, 1]; path = np.zeros((n, PATH_DIM), np.float32); path[:, 0] = 1; arrow = put_route(path.copy(), o, nav, ai, L, np.arange(n), pb, mw)
        from allen_bot.livemap import LiveMap
        one_map, own = LiveMap([I[a]], 1), ZoneNav([I[a]]); z = np.zeros(1, np.int64)
        for k in range(n):
            m, p = mw[[k]][:, :one_map.n_mw], pb[[k]][:, :one_map.n_pr]; one_map.sync(z, m, p); one = G.Goals([I[a]], 1, body=True).refresh(z, f[[k]], wh, mid, np.zeros((1, 5), np.float32), (m, np.zeros((1, 4), np.float32), p), None, one_map)
            np.testing.assert_allclose(one[0], said[k], atol=2e-5); np.testing.assert_allclose(put_route(path[[k]].copy(), o[[k]], own, z, one_map, z, p, m)[0], arrow[k], atol=2e-5)


def test_a_net_with_the_mark():
    from allen_bot.submission_v2 import KNOWN
    from allen_bot.test_widen import nets
    a, _, obs, priv = nets(); sd = a.state_dict(); w = sd | {"actor_enc.body_route": torch.tensor(1.0)}; assert ckpt_has_route(w) and not ckpt_has_route(sd) and arch_from_state_dict(w)["route"] and not arch_from_state_dict(sd)["route"]
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv); b.load_state_dict(w, strict=True); assert "body_route" in KNOWN


def test_training_and_the_pool_are_told_the_same(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", ALL); from allen_bot.env import AllenVecEnv; from allen_bot.snapshot import SnapshotPool
    envs = [AllenVecEnv(num_envs=48, body_route=t, **KW) for t in (True, False)]; env = envs[0]; arch = dict(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lstm=16)
    torch.manual_seed(1); told = AllenPolicy(route=True, **arch); plain = AllenPolicy(**arch); said = [[], []]
    for e, out in zip(envs, said):
        torch.manual_seed(5); e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.; e.pool.add_net(told); e.pool.add_net(plain); was = e.pool._true_inputs
        def listen(env_, feat, own, base, raw, ai, tru, *a, was=was, out=out): before = feat.copy(); was(env_, feat, own, base, raw, ai, tru, *a); out.append((before, feat.copy(), env_.snap_idx[:, 1].copy(), tru.copy(), base))
        e.pool._true_inputs = listen
        for i in range(48): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    r = np.random.default_rng(0); other = pool = 0; end = None
    for t in range(250):
        o, p = (e.learner_obs().copy() for e in envs); k = np.nonzero((o != p).any(0))[0]
        if k.size: end = max(end or 0, k.max() + 1); assert end - k.min() <= PATH_DIM  # only the arrow
        other += (o != p).any(1).sum(); ai = env.get_arena_indices().copy(); mw, _, pb = (np.array(q) for q in env.vec.get_map_dynamic()); raw = env.raw277.copy(); alive = env.alive.copy()
        x = np.stack([r.integers(0, 53, 48)] + [np.zeros(48, np.int64)] * 3, -1)
        for e in envs: torch.manual_seed(t); e.step(x); e.pop_infos()
        before, f, who, tru, base = said[0][-1]; q = np.nonzero(tru & (who == 0))[0]; s = slice(base - PATH_DIM, base); rest = np.nonzero(tru & (who == 1))[0]; np.testing.assert_array_equal(f[rest, s], before[rest, s])
        if q.size and t % 5 == 0:  # by hand, with the routes and walls of the other training
            np.testing.assert_allclose(f[q, s], put_route(before[q, s].copy(), raw[q, 1], envs[1].zonenav, ai[q], envs[1].live.sync(ai, mw, pb), q, pb[q], mw[q]), atol=1e-5); pool += (f[q, s] != before[q, s]).any(1).sum()
    assert other > 200 and pool > 20, (other, pool)
    with pytest.raises(ValueError): AllenVecEnv(num_envs=4, body_route=True, **{**KW, "true_inputs": False, "recall_feats": False, "menu": False})


def test_the_quick_exam_and_a_match_see_the_same(tmp_path):
    from allen_bot import field_eval, quickexam as Q, submission_v2 as S
    from allen_bot.test_quickexam import FULL, RECIPE
    from bfu_sim.scoring import DeathMatchScore
    from tournament.backends import SimBackend
    who = {}
    for name, seed, on in (("a", 1, True), ("b", 2, True), ("deaf", 1, False)):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "route": on}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1); torch.manual_seed(seed + 9)
            for h in p.actor_heads: h.weight.normal_(std=.3)
        torch.save(p.state_dict(), tmp_path / f"{name}.pt"); S.export(str(tmp_path / f"{name}.pt"), str(tmp_path / f"{name}.npz")); who[name] = ("net", str(tmp_path / f"{name}.npz"), False)
    be = SimBackend(record_replays=False); bots = {(s, x): field_eval._make(who[x][1], 0, False) for s in (0, 1) for x in who}; got = {}
    for me in ("a", "deaf"):
        jobs = [(me, "b", k, 4000 + 7 * k) for k in range(12)]; it = iter(jobs); got[me] = {j[2]: (w, t) for j, w, _, t in Q.Table(who, 5, False).play(lambda: next(it, None))}
        for a, b, k, seed in jobs[:6] if me == "a" else jobs[:2]:
            pair = [bots[0, a], bots[1, b]]; pair[0].seed, pair[1].seed = seed, seed + 101; r = be.play_round(pair if k % 2 == 0 else pair[::-1], Q.MAPS[(k // 2) % 6], seed, scorer=DeathMatchScore(2, 1000))
            assert got[me][k] == (r.winner_seat, r.ticks), (me, k)
    assert got["a"] != got["deaf"]  # it listens
