"""D243: where the map really ends (--map-truth) and what the critic is told (--true-critic): against brute force and the simulator's own clocks, in Rust and numpy, and the
same in training, as a pool opponent, in the quick exam and in a match."""
import json
import os

import numpy as np
import pytest
import torch

os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
from allen_bot import features as F, maptruth as T, privileged as P
from allen_bot.mapgrid import FAR_N, N_CH, NEAR_N, MapGrid, _pts_in_shape, on_floor
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_map

MAPS = ("rooms", "maze", "enclosed", "square", "temple", "pinball")
RAY_AT, MIN_WALL, MIN_WATER = 52, 89, 90
n2, f2 = NEAR_N * NEAR_N, FAR_N * FAR_N
HAZ = np.r_[F.GRID_START + 3 * n2:F.GRID_START + 4 * n2, F.GRID_START + N_CH * n2 + 3 * f2:F.GRID_START + N_CH * n2 + 4 * f2]
HIS = F.OPP_SLICE_START + F.OPP_BASE_W + F.OPP_ENG_W; CLOCKS = np.r_[[F.MY_DASH_AT + k for k in (0, 1, 3)], [HIS + s * F.OPP_FEAT_DIM + k for s in range(5) for k in (0, 1, 3)]]  # clocks.py
ROUTE = np.r_[F.TOTAL_FEAT_DIM_GRID:F.TOTAL_FEAT_DIM_PATH]
WALL = np.r_[F.GRID_START:F.GRID_START + n2, F.GRID_START + N_CH * n2:F.GRID_START + N_CH * n2 + f2]  # the picture's walls: a quarter unit further down and left
PHYS = np.r_[F.SELF_ENV_DIM - F.SELF_PHYS_W:F.SELF_ENV_DIM, [F.OPP_SLICE_START + (s + 1) * F.OPP_FEAT_DIM - 1 - k for s in range(F.N_ENEMY) for k in range(F.OPP_PHYS_W)], [F.DISC_SLICE_START + (d + 1) * F.DISC_FEAT_DIM - 1 - k for d in range(F.N_DISC) for k in range(F.DISC_PHYS_W)]]  # forecasts: portal corners, walls
MINE = np.r_[WALL, PHYS, RAY_AT:RAY_AT + 32, MIN_WALL, MIN_WATER, T.EDGE_AT, CLOCKS, HAZ, ROUTE]  # what the switch may change
KW = dict(learner_seats=1, active_players=2, seed=3, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True, true_inputs=True, seat_flip=.5)


def new_sim():
    from bfu_sim._sim_core import VecSimCore
    if not hasattr(VecSimCore, "get_clocks"): pytest.skip("an older simulator")


@pytest.fixture(scope="module")
def infos():
    from allen_bot.env import load_world
    from training.map_info import build_map_info
    const, jsons, _ = load_world()
    out = {json.loads(j)["id"]: build_map_info(json.loads(j), json.loads(const)) for j in jsons}
    return [next(v for k, v in out.items() if m in k.lower()) for m in MAPS]


def raw_at(mi, p):
    """An observation from p with rays as the game gives them for walls: up to the border."""
    mid, half = np.array(mi["center"]), np.array(mi["size"]) / 2; o = np.zeros((1, F.V2_OBS_DIM), np.float32); o[0, :2] = (p - mid) / half
    solid = mi["solid_walls"] + [x["shape"] for x in mi["breakable_props"]]; diag = 2 * np.hypot(*half); o[0, T.RAYS] = .5
    for k, d in enumerate(np.asarray(T.RAY_DIRS)):
        t = [(np.sign(d[i]) * half[i] - (p - mid)[i]) / d[i] for i in (0, 1) if abs(d[i]) > 1e-6]; o[0, F.V2_RAY_OFF + 2 * k] = min([x for x in t if x >= 0] + [diag]) / diag
    return o, solid, diag


def walk(shapes, p, d, far, s=np.arange(0, 60, .04)):
    x, y = p[0] + s * d[0], p[1] + s * d[1]; hit = shapes(x, y)
    return min(s[hit.argmax()], far) if hit.any() else far


def test_the_rays_end_where_something_is(infos):
    r = np.random.default_rng(0)
    for m, mi in zip(MAPS, infos):
        t = T.MapTruth([mi], 1); mid, wh = np.array(mi["center"]), np.array(mi["size"]); E, W, seen = [], [], {False: 0, True: 0}
        while min(seen.values()) < 8:
            p = mid + r.uniform(-.62, .62, 2) * wh; o, solid, diag = raw_at(mi, p); out = bool((np.abs(p - mid) > wh / 2).any())
            if any(_pts_in_shape(p[:1], p[1:], q).any() for q in solid) or seen[out] >= 8: continue
            seen[out] += 1; got = t.rays(np.zeros(1, int), o, t.walls.home[:1], np.zeros((1, t.walls.n_pr), np.float32))[0].reshape(16, 2) * diag
            for k in range(16):
                d = np.asarray(T.RAY_DIRS)[k]; real = walk(lambda x, y: np.any([_pts_in_shape(x, y, q) for q in solid], 0), p, d, diag)
                border = o[0, F.V2_RAY_OFF + 2 * k] * diag
                if real >= border - .1: E.append(abs(got[k, 0] - real))  # nearer walls are the game's own business
                W.append(abs(got[k, 1] - walk(lambda x, y: ~on_floor(mi["floor_shapes"], x, y), p, d, diag)) if T.fixed_floor(mi) else abs(got[k, 1] - .5 * diag))
        E, W = np.array(E), np.array(W); assert len(E) > 15 and (E > .1).mean() <= .03 and (W > .1).mean() <= .03, (m, (E > .1).mean(), (W > .1).mean())


def test_gates_and_pots_as_they_are_now(infos):
    mi = infos[2]; t = T.MapTruth([mi], 1); mid, wh = np.array(mi["center"]), np.array(mi["size"])  # enclosed: pots
    a, b = np.zeros((1, t.walls.n_pr), np.float32), np.ones((1, t.walls.n_pr), np.float32); hit = 0
    for x in mi["breakable_props"]:
        c = np.array([x["shape"]["cx"], x["shape"]["cy"]]); o, *_ = raw_at(mi, c + [1.5, 0]); r = [t.rays(np.zeros(1, int), o, t.walls.home[:1], q)[0, 16] for q in (a, b)]; hit += r[1] > r[0] + .01
    assert hit >= 1
    mi = infos[1]; t = T.MapTruth([mi], 1); g = t.walls.home[0, 0]; o, _, diag = raw_at(mi, g + [0, 3.]); q = [t.rays(np.zeros(1, int), o, h[None], np.zeros((1, t.walls.n_pr), np.float32))[0, 24] * diag for h in (t.walls.home[0], t.walls.home[0] + 90)]
    assert q[1] > q[0] + .5  # maze: a gate that has moved away no longer stands there


def test_a_crack_in_the_floor_is_floor_and_the_drop_around_square_is_not(infos):
    rooms, square = infos[0], infos[3]; x = np.linspace(-6, 3, 200); assert on_floor(rooms["floor_shapes"], x, .02 * np.ones(200)).all() and not on_floor(rooms["floor_shapes"], np.array([-10., 10.]), np.zeros(2)).any()
    t = T.MapTruth([square], 1); mid, wh = np.array(square["center"]), np.array(square["size"]); diag = np.hypot(*wh)
    for p in ((12., 5.), (16.5, 5.)):
        o, *_ = raw_at(square, np.array(p)); r = t.rays(np.zeros(1, int), o, t.walls.home[:1], np.zeros((1, t.walls.n_pr), np.float32))[0].reshape(16, 2) * diag
        assert abs(r[0, 1] - (15.07 - p[0])) < .1 if p[0] < 15 else (r[:, 1] == 0).all()
    g, h = MapGrid([square]), MapGrid(T.floor_infos([square])); o = np.zeros((1, 277), np.float32); o[0, 0] = 1.; o[0, 271:275] = -1, -1, 1, 1; z = np.zeros((1, 9), np.float32)
    a, b = (q.build(np.zeros(1, int), o, q.mw_home[:1], z, z).reshape(1, -1) for q in (g, h)); at = HAZ - F.GRID_START; rest = np.delete(np.arange(a.shape[1]), at)
    assert np.array_equal(a[:, rest], b[:, rest]) and b[0, at[:n2]].reshape(NEAR_N, NEAR_N)[:, 9:].min() == 1 and a[0, at[:n2]].reshape(NEAR_N, NEAR_N)[:, 9:].mean() < .3  # to the right of the edge


def test_how_far_to_the_edge_of_the_zone():
    o = np.zeros((3, F.V2_OBS_DIM), np.float32); o[:, :2] = [[0, 0], [.9, .5], [-1.2, 0]]; side = np.tile(np.array([-1, -1, 1, 1] + [0] * 7, np.float32), (3, 1)); side[1, :4] = -.5, -.5, .8, .8
    f = T.put_edge(np.full((3, F.TOTAL_FEAT_DIM), 7., np.float32), o, side, np.tile(np.array([[30., 20.]], np.float32), (3, 1)))
    assert np.allclose(f[:, T.EDGE_AT], [10 * .05, -1.5 * .05, -3 * .05]) and (np.delete(f, T.EDGE_AT, 1) == 7).all()
    fe = F.FeatureExtractor(1, oob=True, fix=True); names = np.zeros((1, F.V2_OBS_DIM), np.float32); names[0, F.V2_WORLD_OFF] = 1  # the place is the right one: nothing else reads the zone's radius there
    a = fe.transform(names, np.array([[30., 20.]], np.float32), oob_side=side[:1]); assert abs(a[0, T.EDGE_AT] - (np.hypot(15, 10) + 1) * .05) < 1e-5


def pool_env(fast_monkey, on, n=12, nets=(), **kw):
    from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import SnapshotPool
    for k in ("ALLEN_FAST_INPUTS", "ALLEN_FAST_TICK", "ALLEN_FAST_PATH"): fast_monkey.setenv(k, "1" if on else "0")
    e = AllenVecEnv(num_envs=n, **{**KW, **kw}); torch.manual_seed(5)
    if nets:
        e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.
        for p in nets: e.pool.add_net(p)
        for i in range(n): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    return e


def test_training_and_the_pool_in_rust_and_numpy(monkeypatch):
    new_sim(); torch.manual_seed(1); probe = pool_env(monkeypatch, True); arch = dict(obs_dim=probe.obs_dim, menu=True, rel=True, true=True, lstm=16)
    told, plain = AllenPolicy(map=True, **arch), AllenPolicy(**arch); sd = told.state_dict(); assert ckpt_has_map(sd) and arch_from_state_dict(sd)["map"] and not ckpt_has_map(plain.state_dict())
    envs = [pool_env(monkeypatch, True, nets=(told, plain), map_truth=True), pool_env(monkeypatch, False, nets=(told, plain), map_truth=True), pool_env(monkeypatch, True, nets=(told, plain))]
    assert envs[0].fast_tick is not None and envs[1].fast_tick is None
    heard = {}
    for j, e in enumerate(envs):
        ask = e.pool._ask
        def listen(env, ask=ask, j=j): q = ask(env); heard[j] = (q["feat"].copy(), env.is_snap[:, 1] & env.seat_alive[:, 1], env.snap_idx[:, 1].copy()); return q
        e.pool._ask = listen
    r = np.random.default_rng(0); keep = np.delete(np.arange(probe.obs_dim), MINE); moved = np.zeros(4, int); pool = 0
    for t in range(260):
        o = [e.learner_obs().copy() for e in envs]; np.testing.assert_array_equal(o[0], o[1]); np.testing.assert_array_equal(o[0][:, keep], o[2][:, keep])
        live = envs[0].alive[:, 0]; rays, game = envs[0].seen_rays(), envs[0].obs[:, 1, T.RAYS].copy(); np.testing.assert_array_equal(o[0][live, RAY_AT:RAY_AT + 32], rays[live, 0])
        for j, c in enumerate((np.r_[RAY_AT:RAY_AT + 32:2], np.r_[RAY_AT + 1:RAY_AT + 32:2], [T.EDGE_AT], HAZ)): moved[j] += (o[0][:, c] != o[2][:, c]).any(1).sum()
        d = np.where(r.random(12) < .7, r.integers(0, 53, 12), 1); x = np.stack([d] + [np.zeros(12, np.int64)] * 3, -1)
        for e in envs: torch.manual_seed(t); e.step(x); e.pop_infos()
        (a, on, who), (b, *_), (c, *_) = heard[0], heard[1], heard[2]; np.testing.assert_array_equal(a[on], b[on]); np.testing.assert_array_equal(a[on][:, keep], c[on][:, keep])
        np.testing.assert_array_equal(a[on & (who == 1)], c[on & (who == 1)])  # a net without the switch sees what it saw in its training, whoever learns here
        q = on & (who == 0); np.testing.assert_array_equal(a[q, RAY_AT:RAY_AT + 32], rays[q, 1]); np.testing.assert_array_equal(a[q], c[q]); pool += (a[q, RAY_AT:RAY_AT + 32] != game[q]).any(1).sum()
    assert moved.min() > 50 and pool > 200, (moved, pool)


def test_the_critic_is_told_the_truth(monkeypatch):  # 23:31, who is alive: right from the first look, see test_clocks.py
    new_sim(); torch.manual_seed(1); probe = pool_env(monkeypatch, True); arch = dict(obs_dim=probe.obs_dim, menu=True, rel=True, true=True, lstm=16); net = AllenPolicy(**arch)
    envs = [pool_env(monkeypatch, True, nets=(net,), true_critic=True), pool_env(monkeypatch, False, nets=(net,), true_critic=True), pool_env(monkeypatch, True, nets=(net,))]
    r = np.random.default_rng(1); his = P.PRIV_OPP_START + 6; timers = np.r_[:7, his:his + 7]; rays = np.r_[his + 7:his + 13]; reward = 31; ret = 32
    discs = np.r_[P.PRIV_DISC_START + 7:P.PRIV_DISC_END:8]; keep = np.delete(np.arange(P.PRIV_TOTAL_DIM), np.r_[timers, rays, reward, ret, discs, 23:31, P.SD_AT]); off = np.zeros(4); looks = 0; pay = [0., 0.]
    for t in range(400):
        q = [e.privileged_obs().copy() for e in envs]; np.testing.assert_array_equal(q[0], q[1]); np.testing.assert_array_equal(q[0][:, keep], q[2][:, keep])
        c, up, foe = envs[0].vec.get_clocks(), envs[0].alive[:, 0], envs[0].alive[:, 0] & (envs[0].obs[:, 0, F.V2_ENEMY_OFF + 4] > .5)
        for ok, at, s in ((up, 0, 0), (foe, his, 1)):
            np.testing.assert_allclose(q[0][ok][:, [at, at + 1, at + 4, at + 5]], c[ok, s][:, [0, 1, 3, 2]] / [P.DASH_CD_S, P.SLASH_CD_S, 1, 1], atol=1e-6)
            off += (np.abs(q[2][ok][:, [at, at + 1, at + 5]] - q[0][ok][:, [at, at + 1, at + 5]]) > .1).sum(0).tolist() + [(c[ok, s, 3] > 0).sum()]
        looks += up.sum() + foe.sum(); d = r.integers(0, 53, 12); x = np.stack([np.where(r.random(12) < .7, d, 1)] + [np.zeros(12, np.int64)] * 3, -1); R = []
        for e in envs: torch.manual_seed(t); R.append(e.step(x)[1]); e.pop_infos()
        np.testing.assert_array_equal(R[0], R[1]); pay[0] += np.abs(R[0] - R[2]).sum(); np.testing.assert_array_equal(envs[0].learner_obs(), envs[2].learner_obs())  # the actor's inputs stay
    print("told otherwise before, of", looks, "looks (dash, slash, stun, recalls):", off, "reward", pay[0]); assert off[:3].min() > 5 and off[3] > 20 and pay[0] > 0


def test_the_quick_exam_and_a_match_see_the_same(tmp_path):
    from allen_bot import field_eval, quickexam as Q, submission_v2 as S
    from allen_bot.test_quickexam import FULL, RECIPE
    from bfu_sim.scoring import DeathMatchScore
    from tournament.backends import SimBackend
    who = {}
    for name, seed, kw in (("a", 1, dict(map=True)), ("b", 2, dict(map=True, clock=True)), ("blind", 1, {})):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, **kw}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1); p.actor_enc.self_enc[0].weight[:, np.r_[RAY_AT:RAY_AT + 32, T.EDGE_AT]].normal_(std=1.)
            for h in p.actor_heads: h.weight.normal_(std=.3)
        torch.save(p.state_dict(), tmp_path / f"{name}.pt"); S.export(str(tmp_path / f"{name}.pt"), str(tmp_path / f"{name}.npz")); who[name] = ("net", str(tmp_path / f"{name}.npz"), False)
    be = SimBackend(record_replays=False); bots = {(s, x): field_eval._make(who[x][1], 0, False) for s in (0, 1) for x in who}
    jobs = [("a", "b", k, 4000 + 7 * k) for k in (0, 3, 6, 9)] + [("blind", "b", k, 4000 + 7 * k) for k in (0, 6)]; it = iter(jobs); new = {j: (w, t) for j, w, _, t in Q.Table(who, 6, False, None).play(lambda: next(it, None))}
    for a, b, k, seed in jobs:
        pair = [bots[0, a], bots[1, b]]; pair[0].seed, pair[1].seed = seed, seed + 101; r = be.play_round(pair if k % 2 == 0 else pair[::-1], Q.MAPS[(k // 2) % 6], seed, scorer=DeathMatchScore(2, 1000))
        assert new[a, b, k, seed] == (r.winner_seat, r.ticks), (a, b, k)
    assert any(new["a", "b", k, 4000 + 7 * k] != new["blind", "b", k, 4000 + 7 * k] for k in (0, 6))


def _play(e, r, t, n=12):
    x = np.stack([np.where(r.random(n) < .7, r.integers(0, 53, n), 1)] + [np.zeros(n, np.int64)] * 3, -1)
    torch.manual_seed(t); out = e.step(x); e.pop_infos()
    return x, out


def test_a_round_that_starts_midway_has_its_own_rays(monkeypatch):
    new_sim(); e = pool_env(monkeypatch, True, map_truth=True, true_critic=True, seat_flip=0., mid_starts=.9, mid_mix=(1., 0., 0.), mid_lag=(.3, 2.)); r, mid = np.random.default_rng(3), 0
    fresh = T.MapTruth(e.arena_infos, 12, fast=True)
    for t in range(900):
        before = list(e.mid.cur); _play(e, r, t); new = np.array([m is not None and m is not b for m, b in zip(e.mid.cur, before)]); mid += new.sum()
        if new.any():
            mw, _, pb = (np.asarray(x) for x in e.vec.get_map_dynamic()); want = fresh.rays(e.get_arena_indices(), e.obs[:, 0], mw, pb)
            np.testing.assert_array_equal(e.learner_obs()[new, RAY_AT:RAY_AT + 32], want[new]); np.testing.assert_array_equal(e.true_obs()[new, 0][:, T.RAYS], want[new])
    assert mid > 20


def test_a_pool_net_sees_what_a_learner_would(monkeypatch):
    """The same moment told to a net on seat 1 out of the pool, and to the match bot sitting there: every input."""
    from allen_bot.submission_v2 import AllenBotV2, export
    from allen_bot.test_submission_inputs import _map_state
    new_sim(); torch.manual_seed(1); probe = pool_env(monkeypatch, True); arch = dict(obs_dim=probe.obs_dim, menu=True, rel=True, true=True, lstm=16, map=True, clock=True)
    net = AllenPolicy(**arch); e = pool_env(monkeypatch, True, nets=(net,), map_truth=True, true_critic=True, dash_clock=True, sd_curriculum=(.6, 1., 2.)); n = 12; ask, heard, said = e.pool._ask, {}, {}
    def listen(env): q = ask(env); heard["f"] = q["feat"].copy(); return q
    e.pool._ask = listen
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        torch.save(net.state_dict(), f"{d}/a.pt"); export(f"{d}/a.pt", f"{d}/a.npz"); bots = [[AllenBotV2(weights_path=f"{d}/a.npz") for _ in range(2)] for _ in range(n)]
    def grab(self, f): said["f"] = np.asarray(f, np.float32).copy(); return [np.zeros(k, np.float32) for k in self.nvec]
    monkeypatch.setattr(AllenBotV2, "logits_from_features", grab)
    r, fresh, bad, looks, sudden = np.random.default_rng(4), np.ones(n, bool), np.zeros((2, e.obs_dim), int), np.zeros(2, int), 0
    for t in range(130):
        dyn, mine, raw, alive, held = tuple(np.asarray(x).copy() for x in e.vec.get_map_dynamic()), e.learner_obs().copy(), e.raw277.copy(), e.seat_alive.copy() & np.array([True, True] + [False] * 4), [e.throw_held.copy(), e.pool.held.copy()]
        alive[:, 0] &= e.alive[:, 0]; ai = e.get_arena_indices(); states = [_map_state(e, i, dyn) for i in range(n)]
        _play(e, r, t)
        for s, f in ((0, mine), (1, heard["f"])):
            for i in np.flatnonzero(alive[:, s]):
                b = bots[i][s]
                if fresh[i]: b.on_round_start(e.arena_infos[int(ai[i])])
                b.observe_map(states[i]); b._held = not fresh[i] and bool(np.asarray(held[s]).reshape(n, -1)[i, 0]); b.logits(raw[i, s]); bad[s] += np.abs(said["f"] - f[i]) > 1e-3; looks[s] += 1; sudden += raw[i, s, 273] - raw[i, s, 271] < 1.99
        fresh = e.ended.copy()
    print("looks", looks, "in sudden death", sudden, "off:", [[(int(c), int(bad[s, c])) for c in np.flatnonzero(bad[s])[:12]] for s in (0, 1)])
    assert looks.min() > 900 and sudden > 200 and (bad <= looks[:, None] * .002).all()


def test_shaping_adds_up_to_nothing_over_a_round(monkeypatch):
    """The water term of the reward: with rays of one kind before a decision and of another after it, standing at a border would pay again and again."""
    new_sim(); e = pool_env(monkeypatch, True, true_critic=True, round_end_early=True); e.cfg = type(e.cfg)(**{**vars(e.cfg), **{k: 0. for k in ("kill", "death", "win", "unarmed_death", "parry", "throw_cost", "bad_death", "w_danger", "w_armed", "w_zone", "w_aim")}, "w_hazard": .1, "gamma": 1.})
    from allen_bot.reward import potential
    r, N, wh = np.random.default_rng(5), 12, None
    total, first, rounds = np.zeros(12), None, 0
    phi = lambda: np.where(e.alive[:, 0], potential(e.true_obs()[:, 0], e.arena_wh[e.get_arena_indices()], e.cfg), 0.)
    first = phi(); worst = kept = 0.; ends = 0
    for t in range(1500):
        was = phi(); _, (_, rew, term, _, _) = _play(e, r, t); total += rew; now = phi(); over = e.ended; go = ~over & e.alive[:, 0]
        dead = e.died[:, 0]; kept = max(kept, np.abs(total - (was - first))[dead].max(initial=0.)); ends += (dead & over & (was < -.01)).sum()  # a death pays nothing back, also when it ends the round
        worst = max(worst, np.abs(total - (now - first))[go].max(initial=0.)); rounds += over.sum(); total[over], first[over] = 0., now[over]
    assert rounds > 10 and worst < 1e-4 and ends > 5 and kept < 1e-4, (rounds, worst, ends, kept)


def test_the_picture_is_where_the_map_is(infos):
    """Walls and water in the near picture against the exact shapes, averaged over each cell; the old picture stands a quarter unit too far up and right."""
    from allen_bot.mapgrid import MapGrid, NEAR_CELL, NEAR_N, _pts_in_shape
    r = np.random.default_rng(0); err = {}
    sub = (np.arange(8) + .5) / 8 - .5; sx, sy = (g.ravel() * NEAR_CELL for g in np.meshgrid(sub, sub))
    for which, g in (("old", MapGrid(infos)), ("new", MapGrid(T.floor_infos(infos)))):
        e = []
        for a, mi in enumerate(infos):
            b, M = mi["bounds"], 60; pos = np.stack([r.uniform(b["min_x"], b["max_x"], M), r.uniform(b["min_y"], b["max_y"], M)], 1); o = np.zeros((M, 277), np.float32); o[:, :2] = (pos - g.centers[a]) / g.half[a]; o[:, 273:275] = 1; o[:, 271:273] = -1
            pic = g.build(np.full(M, a), o, None, None, None)[:, :NEAR_N ** 2]; c = pos[:, None] + g.off_n[None]; moving = {int(m["wall_index"]) for m in mi.get("moving_walls", [])}; x, y = c[..., 0, None] + sx, c[..., 1, None] + sy; hit = np.zeros(x.shape, bool)
            for i, s in enumerate(mi["solid_walls"]):
                if i not in moving and not s.get("is_oob"): hit |= _pts_in_shape(x, y, s)
            e.append(np.abs(np.clip(hit.mean(-1) * 4, 0, 1) - pic).mean())
        err[which] = np.array(e)
    print("mean error by map:", {k: v.round(4) for k, v in err.items()}); wall = err["old"] > .005; assert wall.sum() >= 3 and (err["new"][wall] < .8 * err["old"][wall]).all(), err


def test_a_disc_stops_for_the_tick_in_which_it_meets_a_wall(monkeypatch):
    """Forecasts of flying discs with a wall on the way, against where they were 8 ticks later: with the rows' `exact` on and off. What the net is told is the first, with the switch only."""
    from allen_bot import inputfix as I
    new_sim(); e = pool_env(monkeypatch, False, n=24, map_truth=True, seed=9, learner_seats=1); real, told, looks, r = I.rollout_steered, [], [], np.random.default_rng(9); rounds = np.zeros(24, int)

    def both(*a, rows=None, **k):
        w = a[8]; was = w.exact.copy(); assert was.all(); f, tr = real(*a, rows=rows, **k); w.exact[:] = False; _, old = real(*a, rows=rows, **k); w.exact[:] = was; told.append((rows.copy(), a[0].copy(), f[:, 3:5].copy(), tr[:, 8].copy(), old[:, 8].copy())); return f, tr
    monkeypatch.setattr(I, "rollout_steered", both); e._refresh_features(np.ones(24, bool)); told.clear()
    from allen_bot.menu import KIND, THROW, open_kinds
    def discs(o, i):
        ai = e.get_arena_indices()[i]; wh = e.arena_wh[ai]; d = o[i, F.V2_DISC_OFF:F.V2_DISC_OFF + 144].reshape(12, 12); return o[i, :2] * wh / 2 + e.arena_centers[ai] + d[:, :2] * wh, d
    for t in range(330):
        f = np.asarray(e.learner_obs()); k = np.stack(open_kinds(f, True), -1); a = np.where((k[:, THROW]) & (r.random(24) < .5), r.choice(np.nonzero(KIND == THROW)[0], 24), r.integers(0, 16, 24))
        told.clear(); e.step(np.stack([a] + [np.zeros(24, np.int64)] * 3, -1)); e.pop_infos(); rounds += e.ended; o = np.asarray(e.obs)[:, 0].copy(); looks.append((o, [discs(o, i) for i in range(24)], rounds.copy(), e.alive[:, 0].copy(), list(told)))
    new, old = [], []
    for t in range(len(looks) - 4):
        _, D, n, up, said = looks[t]; _, D4, n4, up4, _ = looks[t + 4]
        for rows, at, f, x, y in said:
            for q, i in enumerate(rows):
                if not (up[i] and up4[i] and n[i] == n4[i]) or f[q, 0] < .5 or f[q, 1] * 30 > 7: continue
                p, d = D[i]; j = np.nonzero((d[:, 6] > .5) & (np.abs(p - at[q]).max(1) < 1e-3))[0]; p4, d4 = D4[i]
                g = np.nonzero((d4[:, 6] > .5) & (d4[:, 11] == d[j[0], 11]) & (d4[:, 8] == d[j[0], 8]))[0] if j.size else j
                if g.size: new.append(np.linalg.norm(x[q] - p4[g[0]])); old.append(np.linalg.norm(y[q] - p4[g[0]]))
    print("forecasts with a wall on the way:", len(new), "off by (median), before", np.median(old).round(3), "now", np.median(new).round(3)); assert len(new) > 60 and np.median(new) < .12 < .2 < np.median(old)


def test_who_misses_a_portal_does_not_go_through(infos):
    """The body is round: past the corner of the box it goes by. Straight ways of all kinds, against a picture of the round body on its way."""
    from allen_bot.livemap import LiveMap
    mi = infos[1]; lm = LiveMap([mi], 1); lm.sync(np.zeros(1, int), lm.home[:1], np.zeros((1, lm.n_pr))); r = np.random.default_rng(0); n = {k: 0 for k in ("both", "neither", "square only")}; R = .4
    g = lm.portal[0, 0]; turn = np.array([[g[4], g[5]], [-g[5], g[4]]])
    for _ in range(4000):
        a = r.uniform(-1.6, 1.6, 2) * (g[2:4] + R); b = a + r.uniform(-1.5, 1.5, 2); far = lambda p: np.linalg.norm(np.maximum(np.abs(p) - g[2:4], 0), axis=-1); way = far(a + np.linspace(0, 1, 400)[:, None] * (b - a))
        if abs(way.min() - R) < .01 or abs(far(a) - R) < .01: continue
        said = []
        for on in (False, True): lm.exact[:] = on; said.append(bool(lm.through_portal(np.zeros(1, int), (a @ turn + g[:2])[None].astype(np.float32), (b @ turn + g[:2])[None].astype(np.float32), R, .3)[0][0]))
        want = bool(way.min() < R and far(a) > R); assert said[1] == want, (a, b, way.min(), said); n["both" if said[0] and want else "neither" if not want and not said[0] else "square only"] += 1
    lm.exact[:] = False; assert min(n.values()) > 50, n


def test_the_rust_code_sees_the_walls_that_are_left(infos, monkeypatch):
    """The exams attach the Rust code when a LiveMap is made (fastpath.whole_process), and `only` then lays out new arrays: rays have to follow the gates and pots all the same."""
    from allen_bot import fastpath
    from allen_bot.livemap import LiveMap
    if not fastpath.available(): pytest.skip("an older simulator")
    r = np.random.default_rng(2); M = 40; ai = np.repeat([1, 0], M // 2); a = np.linspace(0, 2 * np.pi, M, endpoint=False); seen = []
    for early in (False, True):
        lm = LiveMap(infos, M)
        if early: fastpath.attach(lm)
        lm.only(r.random((len(infos), lm.sobj.shape[1])) < 2, r.random((len(infos), lm.cobj.shape[1])) < 2)
        if not early: fastpath.attach(lm)
        mw = lm.home[ai] + np.linspace(-2, 2, M)[:, None, None]; lm.sync(ai, mw.astype(np.float32), np.ones((M, lm.n_pr)))
        x = np.zeros(M, np.float32); seen.append([np.asarray(v).copy() for v in lm.fast.cast(np.arange(M), x, x, np.cos(a).astype(np.float32), np.sin(a).astype(np.float32), np.full(M, 40, np.float32), .3)])
    assert all(np.array_equal(p, q) for p, q in zip(*seen)) and np.isfinite(seen[0][0]).any()


def test_a_disc_goes_through_a_portal_when_the_games_does(infos):
    """maze: discs thrown at both portals and just past them. Asked on every tick of their way whether they are elsewhere in two ticks; the simulator says. And Rust = numpy, there and for discs of all kinds around the portals."""
    import bfu_sim.env as B
    from allen_bot import inputfix as I
    from allen_bot.fastpath import attach
    from allen_bot.livemap import LiveMap
    new_sim(); d = B._resolve_default_data_dir(); const = B._load_constants_cached(d / "game_constants.json")[0]; maze = B._load_arenas_cached(d / "arenas")[0]["maze"]
    mi = infos[1]; r = np.random.default_rng(8); z = np.zeros((6, 5), np.float32); b = mi["bounds"]; lo, hi = np.array([b["min_x"], b["min_y"]]) + 1, np.array([b["max_x"], b["max_y"]]) - 1; P, V, went, one = [], [], [], []
    for n in range(1000):
        s_ = mi["teleportals"][n % 2]["shape"]; pc = np.array([s_["cx"], s_["cy"]]); w = r.uniform(0, 2 * np.pi); at = pc + np.array([np.cos(w), np.sin(w)]) * r.uniform(3, 6); u = pc + r.uniform(-1.6, 1.6, 2) - at; u /= np.linalg.norm(u)
        if not ((at > lo) & (at < hi)).all(): continue
        s = B.SimCore(const, maze, 1, 2, False, False, obs_version=2); s.reset(1)
        for _ in range(200): s.step(z)
        s.debug_set_player_kinematics(1, *map(float, (lo + hi) / 2), 0., 0., 0., 1); s.debug_set_player_kinematics(0, *map(float, at), 0., 0., float(np.arctan2(u[1], u[0])), 1); x = z.copy(); x[0, :2] = u * .01; x[0, 2] = 1
        for _ in range(int(r.integers(2, 30))): s.step(x)
        way = []
        for _ in range(45):
            s.step(z); g = [k for k in (s.get_boomerang_state(j) for j in range(12)) if k.get("active", True) and k.get("owner_id", k.get("owner")) == 0 and k["state"] not in ("Inactive", "Dropped")]
            if not g: break
            way.append((g[0]["x"], g[0]["y"], g[0]["vx"], g[0]["vy"]))
        way = np.array(way or np.zeros((0, 4))); jump = np.nonzero(np.linalg.norm(np.diff(way[:, :2], axis=0), axis=1) > 3)[0]; end = jump[0] + 1 if len(jump) else len(way) - 3
        for t in range(1, max(end, 1)): P.append(way[t, :2]); V.append(way[t, 2:]); went.append(len(jump) > 0 and end - t <= 2); one.append((n, len(jump) > 0))
    P, V, went = np.array(P, np.float32), np.array(V, np.float32), np.array(went); lm = [LiveMap(infos, 1) for _ in range(2)]; attach(lm[0]); assert lm[0].fast is not None and lm[1].fast is None
    for m in lm: m.sync(np.array([1]), m.home[1][None], np.zeros((1, m.n_pr)))
    def ask(P, V, exact, H=2, kind=None):
        K = len(P); f = np.float32; out = []; kind = np.zeros(K, np.int8) if kind is None else kind
        for m in lm:
            m.exact[:] = exact; no = np.zeros(K, bool); two = np.zeros((K, 2), f)
            out.append(I.rollout_steered(P, V, np.zeros((K, 2), f), kind, np.full(K, 4, f), np.full(K, 25.6, f), (no, two, two, np.zeros((K, H + 1, 2), f), np.zeros(K, f)), two, m, np.zeros(K, np.int64), None, H, True)); m.exact[:] = False
        np.testing.assert_array_equal(out[0][0], out[1][0]); np.testing.assert_array_equal(out[0][1], out[1][1]); return np.linalg.norm(out[0][1][:, H] - P, axis=1) > 3
    now, before = ask(P, V, True), ask(P, V, False); one = [(n, bool(a)) for n, a in one]; lies = lambda q: len({n for (n, any_), x in zip(one, q) if x and not any_})
    print("throws", len({n for n, _ in one}), "through", len({n for n, a in one if a}), "said so of others, before", lies(before), "now", lies(now), "missed", len({n for (n, a) in one if a} - {n for (n, a), x in zip(one, now) if x}))
    assert lies(before) >= 3 and lies(now) <= 1 and {n for n, a in one if a} == {n for (n, a), x in zip(one, now) if a and x}
    for g in infos[1]["teleportals"]:
        K = 20000; c = np.array([g["shape"]["cx"], g["shape"]["cy"]]); w = r.uniform(0, 2 * np.pi, K); v = np.stack([np.cos(w), np.sin(w)], 1) * r.uniform(0, 40, (K, 1)); ask((c + r.uniform(-2.5, 2.5, (K, 2))).astype(np.float32), v.astype(np.float32), True, 8, r.integers(0, 4, K).astype(np.int8))


@pytest.mark.parametrize("rust", (True, False))
def test_a_pool_net_without_the_switch_is_left_alone_by_its_neighbours(monkeypatch, rust):
    """One extractor works for all pool seats: what a net without --map-truth is told may not depend on whether one with it plays in the match next door. Both seats play the same dice, whoever sits there."""
    from allen_bot.menu import THROW, KIND, decode as decode_menu
    new_sim(); torch.manual_seed(1); probe = pool_env(monkeypatch, True); arch = dict(obs_dim=probe.obs_dim, menu=True, rel=True, true=True, lstm=16); told, plain = AllenPolicy(map=True, **arch), AllenPolicy(**arch)
    seen = []
    for nets in ((told, plain), (plain, plain)):
        e = pool_env(monkeypatch, rust, n=16, nets=nets, seed=9); r = np.random.default_rng(4); one = []
        def act_env(env, e=e, r=r, one=one):
            f = e.pool._ask(env)["feat"]; one.append((f.copy(), env.is_snap[:, 1] & env.seat_alive[:, 1], env.snap_idx[:, 1].copy())); o = env.obs[:, 1]; d = o[:, F.V2_ENEMY_OFF:F.V2_ENEMY_OFF + 5]; armed = o[:, 6] > .5
            x = np.where(armed & (r.random(16) < .5), r.choice(np.nonzero(KIND == THROW)[0], 16), r.integers(0, 33, 16)); seq, held = decode_menu(x, d[:, :2] * env.arena_wh[env.get_arena_indices()], 2, np.zeros(16, bool))
            e.pool.held[:] = held; out = np.zeros((2, 16, 6, 5), np.float32); out[:, :, 1] = seq; return out
        e.pool.act_env = act_env; d = np.random.default_rng(5)
        for t in range(300): e.learner_obs(); e.step(np.stack([np.where(d.random(16) < .7, d.integers(0, 53, 16), 1)] + [np.zeros(16, np.int64)] * 3, -1)); e.pop_infos()
        seen.append(one)
    looks = beside = 0
    for (f, on, who), (g, on2, who2) in zip(*seen):
        np.testing.assert_array_equal(on, on2); np.testing.assert_array_equal(who, who2); q = on & (who == 1); np.testing.assert_array_equal(f[q], g[q]); looks += q.sum(); beside += q.sum() * (on & (who == 0)).any()
    assert beside > 1000, (looks, beside)
