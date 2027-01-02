"""D318, enemies and discs through a portal (beyond.py): the net hears the same just before he walks through and just after, the disc flies where he was aimed at, and training, pool, exam and match say the same."""
import json

import numpy as np
import pytest
import torch

from allen_bot import beyond as B, features as F
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_foe
from allen_bot.recall import REC_W
from allen_bot.test_maptruth import KW, _play, new_sim, pool_env

O, D = F.OPP_SLICE_START, F.DISC_SLICE_START


@pytest.fixture(scope="module")
def maze():
    from allen_bot.env import load_world
    from training.map_info import build_map_info
    const, jsons, _ = load_world()
    return next(build_map_info(json.loads(j), json.loads(const)) for j in jsons if json.loads(j)["id"].lower() == "maze")


def _walls(mi, n):
    from allen_bot.livemap import LiveMap
    lm = LiveMap([mi], n); return lm.sync(np.zeros(n, np.int64), lm.home[np.zeros(n, int)], np.zeros((n, lm.n_pr), np.float32)), lm


def _before_and_after(mi, n, seed=0):
    """n moments in front of a mouth, the enemy and a disc of his behind the other one: as it is, and as if he had gone through with everything else left alone"""
    r = np.random.default_rng(seed); w = B.mouths([mi])[0]; w = w[r.integers(0, 2, n)]; side = np.stack([-w[:, 3], w[:, 2]], 1); wh, mid = (np.array(mi[k], np.float32) for k in ("size", "center"))
    me = w[:, :2] + w[:, 2:4] * r.uniform(.6, 3, (n, 1)) + side * r.uniform(-.6, .6, (n, 1)); what = [w[:, :2] - w[:, 2:4] * r.uniform(.6, 4, (n, 1)) + side * r.uniform(-1.5, 1.5, (n, 1)) + w[:, 5:7] for _ in range(2)]
    o = np.zeros((2, n, F.V2_OBS_DIM), np.float32); o[..., 2:4] = r.uniform(-1, 1, (n, 2)); a = r.uniform(0, 6.28, n); o[..., 4], o[..., 5] = np.cos(a), np.sin(a)
    for k, x in enumerate((me, me + w[:, 5:7])):
        o[k, :, :2] = (x - mid) / wh * 2; e, d = o[k, :, B.E0:], o[k, :, B.D0:]; e[:, :2], d[:, :2] = (what[0] - x) / wh, (what[1] - x) / wh; e[:, 4] = d[:, 6] = 1; d[:, 8] = 1; e[:, 14] = 1
    o[..., B.E0 + 2:B.E0 + 4], o[..., B.D0 + 2:B.D0 + 4] = r.uniform(-1, 1, (n, 2)), r.uniform(-1, 1, (n, 2)); a = r.uniform(0, 6.28, n); o[..., B.E0 + 5], o[..., B.E0 + 6] = np.cos(a), np.sin(a)
    return o, w, me, wh, mid


def test_the_numbers_just_before_he_goes_through_are_those_just_after(maze):
    n = 400; o, w, me, wh, mid = _before_and_after(maze, n); walls, _ = _walls(maze, n); zero = np.zeros(n, np.int64); f = []
    for k in (0, 1):
        x = F.FeatureExtractor(num_agents=n, frame_skip=2).transform(o[k], np.repeat(wh[None], n, 0), arena_centers=np.repeat(mid[None], n, 0)); f.append(x)
    see = B.look(B.mouths([maze]), o[0], zero, wh[None], mid[None], walls, np.arange(n), np.ones(n, bool)); assert see is not None
    he, disc = (np.zeros(n, bool) for _ in range(2)); he[see.r], disc[see.r] = see.foe[:, 0].any(1), see.disc[:, 0].any(1); assert he.sum() > 150 and disc.sum() > 150
    true = f[0].copy(); see.put(f[0]); a = lambda k: f[k][:, O:O + F.OPP_FEAT_DIM]; c = lambda k: f[k][:, D:D + F.DISC_FEAT_DIM]; assert np.abs(a(0) - a(1))[~he].max() > .1
    mine, his = [i for i in range(B.OPP_PHYS) if i != F.OPP_BASE_W + 6], [i for i in range(B.DISC_PHYS)]  # all but: in reach of a slash, which stays true to the world
    np.testing.assert_allclose(a(0)[he][:, mine], a(1)[he][:, mine], atol=2e-4); np.testing.assert_allclose(c(0)[disc][:, his], c(1)[disc][:, his], atol=2e-4)
    np.testing.assert_array_equal(a(0)[:, F.OPP_BASE_W + 6], true[:, O + F.OPP_BASE_W + 6]); rest = np.r_[0:O, O + F.OPP_FEAT_DIM:D, D + F.DISC_FEAT_DIM:f[0].shape[1]]; np.testing.assert_array_equal(f[0][:, rest], true[:, rest])
    np.testing.assert_allclose(see.raw(o[0])[he, B.E0:B.E0 + 2], o[1][he, B.E0:B.E0 + 2], atol=1e-5); np.testing.assert_allclose(see.line(o[0][:, B.E0:B.E0 + 2] * wh)[he], (o[1][:, B.E0:B.E0 + 2] * wh)[he], atol=1e-3)
    assert B.look(B.mouths([maze]), o[1], zero, wh[None], mid[None], walls, np.arange(n), np.zeros(n, bool)) is None


def test_not_through_a_wall_not_past_the_mouth_and_not_the_far_way(maze):
    """Against a slow reading: the line to where he seems to be crosses the face of the mouth from the front, a body could see along it up to there, and it is shorter than the straight line"""
    n = 3000; r = np.random.default_rng(3); wh, mid = (np.array(maze[k], np.float32) for k in ("size", "center")); W = B.mouths([maze])[0]; lo, hi = mid - wh / 2, mid + wh / 2
    w = W[r.integers(0, 2, n)]; side = np.stack([-w[:, 3], w[:, 2]], 1); me = w[:, :2] + w[:, 2:4] * r.uniform(-1, 9, (n, 1)) + side * r.uniform(-6, 6, (n, 1)); he = w[:, :2] - w[:, 2:4] * r.uniform(-3, 9, (n, 1)) + side * r.uniform(-6, 6, (n, 1)) + w[:, 5:7]
    o = np.zeros((n, F.V2_OBS_DIM), np.float32); o[:, :2] = (me - mid) / wh * 2; o[:, B.E0:B.E0 + 2] = (he - me) / wh; o[:, B.E0 + 4] = 1; walls, lm = _walls(maze, n)
    see = B.look(B.mouths([maze]), o, np.zeros(n, np.int64), wh[None], mid[None], walls, np.arange(n), np.ones(n, bool)); got = np.zeros((n, 2)); got[see.r] = see.foe[:, 0]; want = np.zeros((n, 2)); t = np.linspace(0, 1, 2001)[:, None]; sure = np.ones(n, bool); shut = 0
    for i in range(n):
        best = np.linalg.norm(he[i] - me[i])
        for v in W:
            to = he[i] - v[5:7]; p = me[i] + t * (to - me[i]); d = (p - v[:2]) @ v[2:4]; s = (p - v[:2]) @ np.array([-v[3], v[2]]); k = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)); l = np.linalg.norm(to - me[i])
            if not len(k): sure[i] &= abs(d[0]) > .02 and abs(d[-1]) > .02; continue
            sure[i] &= abs(abs(s[k[0]]) - v[4]) > .02 and abs(l - best) > .02
            if abs(s[k[0]]) < v[4] and l < best:
                q = p[:k[0] + 1]; u = (to - me[i]) / l; free = not lm.cast(np.array([i]), *np.float32(me[i])[:, None], *np.float32(u)[:, None], np.array([np.linalg.norm(q[-1] - me[i]) - .03], np.float32).clip(1e-3), 0.)[0][0]; shut += not free
                if free: want[i], best = v[5:7], l
    assert sure.mean() > .9 and (want[sure].any(1)).sum() > 150 and (~want[sure].any(1)).sum() > 300 and shut > 20, shut; np.testing.assert_allclose(got[sure], want[sure], atol=1e-4)


def test_in_the_simulator_a_disc_thrown_at_where_he_seems_to_be_hits_him(maze):
    import bfu_sim.env as E
    new_sim(); d = E._resolve_default_data_dir(); const = E._load_constants_cached(d / "game_constants.json")[0]; arena = E._load_arenas_cached(d / "arenas")[0]["maze"]
    o, w, me, wh, mid = _before_and_after(maze, 60, 5); walls, _ = _walls(maze, 60); see = B.look(B.mouths([maze]), o[0], np.zeros(60, np.int64), wh[None], mid[None], walls, np.arange(60), np.ones(60, bool)); dead = {"seen": 0, "true": 0}; n = 0
    for i, r in enumerate(see.r):
        if not see.foe[i, 0].any(): continue
        n += 1; he = me[r] + see.to[i]
        for how, to in (("seen", see.to[i] - see.foe[i, 0]), ("true", see.to[i])):
            s = E.SimCore(const, arena, 1, 2, False, False, obs_version=2); s.reset(1); z = np.zeros((6, 5), np.float32); u = to / np.linalg.norm(to)
            for _ in range(200): s.step(z)
            s.debug_set_player_kinematics(1, *map(float, he), 0., 0., 0., 1); s.debug_set_player_kinematics(0, *map(float, me[r]), 0., 0., float(np.arctan2(u[1], u[0])), 1); x = z.copy(); x[0, :2] = u * .01; x[0, 2] = 1
            for _ in range(6): s.step(x)
            for _ in range(60):
                s.step(z)
                if not s.get_player_state(1)["alive"]: dead[how] += 1; break
    print("throws", n, "killed", dead); assert n > 20 and dead["seen"] > .7 * n and dead["true"] < .3 * n


def _posts(mi, n=6):
    """Places in front of the one mouth and of the other, in turn: two players who stand there see each other"""
    w = B.mouths([mi])[0]; return [[tuple(map(float, w[i % 2, :2] + w[i % 2, 2:4] * (1.2 + .3 * j) + np.array([-w[i % 2, 3], w[i % 2, 2]]) * .2 * (j - 2))) for j in range(5)] for i in range(n)]


def _near(e, r, n):
    """Moves that lead to the mouths: as seen from the line to the enemy, so many through a mouth"""
    W = e.mouths[int(e.get_arena_indices()[0])] if e.mouths is not None else None; wh, mid = e.arena_wh[e.get_arena_indices()], e.arena_centers[e.get_arena_indices()]; o = e.obs[:, 0]; me = mid + o[:, :2] * wh / 2; to = o[:, B.E0:B.E0 + 2] * wh
    to = to if e._look is None else e._look.line(to); k = np.linalg.norm(me[:, None] - W[None, :, :2], axis=-1).argmin(1); v = W[k, :2] - me; a = np.round((np.arctan2(v[:, 1], v[:, 0]) - np.arctan2(to[:, 1], to[:, 0])) / (np.pi / 8)).astype(int) % 16
    return np.where(r.random(n) < .7, a, r.integers(0, 53, n))


FULL_ = dict(map_truth=True, true_critic=True, dash_clock=True, nav_input=True, edge_input=True, push_input=True, body_route=True, map_input=True, bias_dir=True)
ARCH = dict(menu=True, rel=True, true=True, lstm=16, map=True, clock=True, nav=True, edge=True, push=True, route=True, index=True)


def test_training_pool_and_match_bot_say_the_same(maze, monkeypatch):
    """Every input of the learner and of a pool net on seat 1 against the match bot that sits there, on Maze; and the buttons the moves become"""
    from allen_bot import env as env_, snapshot as snap_, submission_v2 as S
    from allen_bot.test_submission_inputs import _map_state
    new_sim(); torch.manual_seed(1); probe = pool_env(monkeypatch, True, **FULL_); net = AllenPolicy(obs_dim=probe.obs_dim, foe=True, **ARCH); monkeypatch.setenv("ALLEN_ARENAS", "maze")
    monkeypatch.setattr(env_, "spawn_alts", lambda *a: [_posts(maze)]); n = 12; e = pool_env(monkeypatch, True, nets=(net,), portal_foe=True, spawn_jitter=.5, sd_curriculum=(0., 1., 2.), **FULL_); ask, heard, said, lines = e.pool._ask, {}, {}, {}
    def listen(env): q = ask(env); heard["f"], heard["raw"] = q["feat"].copy(), q["raw"][:, B.E0:B.E0 + 2].copy(); return q
    e.pool._ask = listen; was = env_.decode_menu
    monkeypatch.setattr(env_, "decode_menu", lambda m, to, *a: (lines.__setitem__("env", to.copy()), was(m, to, *a))[1])
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        torch.save(net.state_dict(), f"{d}/a.pt"); S.export(f"{d}/a.pt", f"{d}/a.npz"); bots = [[S.AllenBotV2(weights_path=f"{d}/a.npz") for _ in range(2)] for _ in range(n)]
    monkeypatch.setattr(S.AllenBotV2, "logits_from_features", lambda self, f: (said.__setitem__("f", np.asarray(f, np.float32).copy()), [np.zeros(k, np.float32) for k in self.nvec])[1])
    r, fresh, bad, looks, through = np.random.default_rng(4), np.ones(n, bool), np.zeros((2, e.obs_dim), int), np.zeros(2, int), np.zeros(2, int)
    for t in range(160):
        dyn, mine, raw, alive, held, wh = tuple(np.asarray(x).copy() for x in e.vec.get_map_dynamic()), e.learner_obs().copy(), e.raw277.copy(), e.seat_alive.copy(), [e.throw_held.copy(), e.pool.held.copy() if e.pool.held is not None else np.zeros(n, bool)], e.arena_wh[e.get_arena_indices()]
        alive[:, 0] &= e.alive[:, 0]; states = [_map_state(e, i, dyn) for i in range(n)]; x = np.stack([_near(e, r, n)] + [np.zeros(n, np.int64)] * 3, -1); torch.manual_seed(t); e.step(x); e.pop_infos()
        for s, f, line in ((0, mine, lines["env"]), (1, heard["f"], heard["raw"] * wh)):
            for i in np.flatnonzero(alive[:, s]):
                b = bots[i][s]
                if fresh[i]: b.on_round_start(e.arena_infos[0])
                b.observe_map(states[i]); b._held = not fresh[i] and bool(np.asarray(held[s]).reshape(n, -1)[i, 0]); b.logits(raw[i, s]); bad[s] += np.abs(said["f"] - f[i]) > 1e-3; looks[s] += 1
                if b._look is not None:
                    through[s] += 1; to = raw[i, s][None, B.E0:B.E0 + 2] * wh[i]  # all but the places of the 277 are those of the 269
                    if b._look.foe[:, 0].any(): np.testing.assert_allclose(line[i], b._look.to[0] - b._look.foe[0, 0], atol=1e-3)
        fresh = e.ended.copy()
    print("looks", looks, "through a portal", through, "off:", [[(int(c), int(bad[s, c])) for c in np.flatnonzero(bad[s])[:12]] for s in (0, 1)])
    assert looks.min() > 900 and through[0] > 60 and through[1] > 60 and (bad <= np.maximum(looks[:, None] * .002, 1)).all()


def test_who_does_not_ask_and_maps_without_a_portal_stay_as_they_were(monkeypatch):
    new_sim(); monkeypatch.setenv("ALLEN_ARENAS", "rooms,enclosed"); a, b = (pool_env(monkeypatch, True, portal_foe=t, **FULL_) for t in (True, False)); ra, rb = np.random.default_rng(1), np.random.default_rng(1)
    for t in range(40):
        _play(a, ra, t); _play(b, rb, t); np.testing.assert_array_equal(a.learner_obs(), b.learner_obs()); assert a._look is None
    for bad in (dict(map_truth=False), dict(nav_input=False, goals=True)):
        with pytest.raises(ValueError): pool_env(monkeypatch, True, portal_foe=True, **{**FULL_, **bad})


def test_the_mark(monkeypatch):
    sd = AllenPolicy(obs_dim=F.TOTAL_FEAT_DIM_PATH + REC_W, foe=True, **ARCH).state_dict(); assert ckpt_has_foe(sd) and arch_from_state_dict(sd)["foe"]
    sd.pop("actor_enc.portal_foe"); assert not ckpt_has_foe(sd) and not arch_from_state_dict(sd)["foe"]
    from allen_bot import maptruth
    monkeypatch.setattr(maptruth, "BEYOND", False); assert not len(B.mouths([dict(teleportals=[])])[0])


@pytest.mark.parametrize("part", range(4))
def test_the_quick_exam_and_a_match_see_the_same(maze, tmp_path, monkeypatch, part):
    """Rounds on Maze that start with the two in front of the two mouths: untrained bots seldom get there"""
    import bfu_sim.env as E
    from allen_bot import submission_v2 as S, testshare
    from allen_bot.quickexam import MAPS
    from allen_bot.test_quickexam import FULL, RECIPE
    who, ks = {}, [2 * (MAPS.index("maze") + len(MAPS) * j) + s for j in range(6) for s in (0, 1)]; assert all(MAPS[(k // 2) % 6] == "maze" for k in ks)
    for name, seed, foe in (("a", 1, True), ("b", 2, True), ("deaf", 1, False)):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, "map": True, "nav": True, "edge": True, "route": True, "foe": foe}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1); torch.manual_seed(seed + 9)
            for h in p.actor_heads: h.weight.normal_(std=.3)
        torch.save(p.state_dict(), tmp_path / f"{name}.pt"); S.export(str(tmp_path / f"{name}.pt"), str(tmp_path / f"{name}.npz")); who[name] = ("net", str(tmp_path / f"{name}.npz"), False)
    jobs = {me: [(me, "b", k, 4000 + 7 * k) for k in ks] for me in ("a", "deaf")}
    was, posts = E.BoomerangFuEnv.reset, _posts(maze)

    def reset(self, seed=None, options=None):
        out = was(self, seed=seed, options=options)
        for i in (0, 1): self._sim.debug_set_player_pose(i, *posts[(i + seed) % 2][seed % 5], 0.)
        return out
    monkeypatch.setattr(E.BoomerangFuEnv, "reset", reset); jobs = {me: [(me, "b", k, 4000 + 7 * k) for k in ks] for me in ("a", "deaf")}
    a, deaf = testshare.a_match_says_the_same("beyond", part, 4, who, [(jobs["a"], jobs["a"][:8], None), (jobs["deaf"], jobs["deaf"][:2], None)]); other = sum(x != y for x, y in zip(a.values(), deaf.values()))
    print("another round because of it:", other, "of", len(ks)); assert other >= 4
