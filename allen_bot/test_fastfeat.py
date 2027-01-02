"""D85: the Rust grid and route inputs (`_sim_core.AllenFeat`) match the numpy reference the submission runs.

Grid: bit-identical. Route: same decisions; values within float rounding (the numpy code mixes float32 with
Python floats, whose rounding differs between numpy 1 and 2). A row may differ only when an agent sits exactly on a
cell boundary, so a tiny share of rows is allowed to disagree and the share is asserted.
"""
import os

import numpy as np
import pytest

from allen_bot import fastfeat
from allen_bot.zonenav import ZoneNav

ARENAS = "rooms,maze,enclosed,square,temple,pinball,island,crate_yard,city_docks,marketplace"
pytestmark = pytest.mark.skipif(not fastfeat.available(), reason="_sim_core built without AllenFeat")


def _env(n=20, sd=None, seed=3):
    old = os.environ.get("ALLEN_ARENAS")
    os.environ["ALLEN_ARENAS"] = ARENAS
    try:
        from allen_bot.env import AllenVecEnv
        return AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2,
                           oob_feats=True, grid_feats=True, path_feats=True, bias_dir=True, sd_curriculum=sd)
    finally:
        if old is None:
            os.environ.pop("ALLEN_ARENAS", None)
        else:
            os.environ["ALLEN_ARENAS"] = old


def _cmp_route(ref, core, ai, raw, alive, pb, mw, rep, biased, through=False):
    """-> (rows, rows that differ by more than 1e-4, largest difference among the rest)."""
    pbr, mwr = np.repeat(pb, rep, 0), np.repeat(mw, rep, 0)
    if biased:
        f0, z0, e0 = ref.biased_feats(ai, raw, alive=alive, pb=pbr, mw=mwr, through=through)
    else:
        f0, z0 = ref.feats(ai, raw, alive=alive, pb=pbr, mw=mwr, through=through)
        e0 = np.zeros_like(z0)
    f1, z1, e1 = core.route(ai, raw, alive, pb, mw, rep, biased, through)
    with np.errstate(invalid="ignore"):
        d = np.abs(f0 - f1).max(1)
        for x0, x1 in ((z0, z1), (e0, e1)):
            same_inf = np.isinf(x0) & np.isinf(x1)
            d = np.maximum(d, np.where(same_inf, 0.0, np.nan_to_num(np.abs(x0 - x1), nan=np.inf, posinf=np.inf)))
    bad = d > 1e-4
    return len(d), int(bad.sum()), float(d[~bad].max(initial=0.0))


def test_live_env_grid_exact_and_route_close():
    rows = bad = 0
    worst = 0.0
    for sd in (None, (1.0, 0.5, 6.0)):  # second pass: sudden death from the first seconds
        env = _env(sd=sd)
        assert env.fast is not None and isinstance(env.zonenav, fastfeat.FastZoneNav)
        ref = ZoneNav(env.arena_infos)
        rng = np.random.default_rng(1)
        env.reset()
        for step in range(500):
            a = np.stack([rng.integers(0, 17, env.num_agents), rng.integers(0, 2, env.num_agents),
                          rng.random(env.num_agents) < 0.1, rng.random(env.num_agents) < 0.3], -1).astype(np.int64)
            env.step(a)
            if step % 5:
                continue
            ai = np.repeat(env.get_arena_indices(), 6)
            raw = np.ascontiguousarray(env.raw277.reshape(-1, env.raw277.shape[-1]), np.float32)
            mw, sw, pb = (np.asarray(x) for x in env.vec.get_map_dynamic())
            alive = rng.random(len(ai)) < 0.9
            g0 = env.mapgrid.build(ai, raw, np.repeat(mw, 6, 0), np.repeat(sw, 6, 0), np.repeat(pb, 6, 0), alive=alive)
            g1 = env.fast.grid(ai, raw, mw, sw, pb, alive, 6)
            assert g0.shape == g1.shape and np.array_equal(g0, g1), f"grid differs at step {step}"
            for biased in (True, False):
                n, b, w = _cmp_route(ref, env.fast, ai, raw, alive, pb, mw, 6, biased, step % 2 == 0)  # D318: through the portals or not
                rows, bad, worst = rows + n, bad + b, max(worst, w)
    print(f"live: rows {rows} differ {bad} worst-close {worst:.2e}")
    assert bad <= rows * 0.002 and worst <= 1e-4


def test_random_states_gates_crates_switches():
    """Random positions, enemy slots, sudden-death rectangles, gate positions and broken crates."""
    env = _env(n=4)
    ref = ZoneNav(env.arena_infos)
    rng = np.random.default_rng(7)
    A = len(env.arena_infos)
    mw0, sw0, pb0 = (np.asarray(x) for x in env.vec.get_map_dynamic())
    rows = bad = 0
    worst = 0.0
    for _ in range(40):
        M = 96
        ai = rng.integers(0, A, M)
        raw = np.zeros((M, 277), np.float32)
        raw[:, 0:2] = rng.uniform(-1.02, 1.02, (M, 2))
        for s in range(5):
            b = 15 + 16 * s
            raw[:, b:b + 2] = rng.uniform(-0.6, 0.6, (M, 2))
            raw[:, b + 4] = rng.random(M) < 0.5
        shrink = rng.random(M) < 0.5
        t = np.where(shrink, rng.uniform(0.0, 1.0, M), 0.0).astype(np.float32)
        raw[:, 271], raw[:, 272], raw[:, 273], raw[:, 274] = -1 + t, -1 + t * 0.8, 1 - t, 1 - t * 0.8
        raw[:, 275] = shrink & (rng.random(M) < 0.5)
        mw = np.zeros((M,) + mw0.shape[1:], np.float32)
        for m in range(M):
            for g, gate in enumerate(ref.gates[ai[m]]):
                k = rng.integers(0, 4)
                if k == 0:
                    continue  # zeros = "use home"
                p0, p1 = gate["positions"][0], gate["positions"][-1]
                u = (0.0, 1.0, rng.random())[k - 1]
                mw[m, g] = (p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u)
        pb = (rng.random((M, pb0.shape[1])) < 0.4).astype(np.float32)
        sw = (rng.random((M, sw0.shape[1])) < 0.5).astype(np.float32) * 0.3
        alive = rng.random(M) < 0.95
        g0 = env.mapgrid.build(ai, raw, mw, sw, pb, alive=alive)
        g1 = env.fast.grid(ai, raw, mw, sw, pb, alive, 1)
        assert np.array_equal(g0, g1)
        for biased in (True, False):
            n, b, w = _cmp_route(ref, env.fast, ai, raw, alive, pb, mw, 1, biased)
            rows, bad, worst = rows + n, bad + b, max(worst, w)
    print(f"random: rows {rows} differ {bad} worst-close {worst:.2e}")
    assert bad <= rows * 0.002 and worst <= 1e-4


def test_env_obs_same_with_and_without_rust():
    """Whole observation vector, fast path vs ALLEN_FAST_FEATS=0, same seed and actions."""
    outs = []
    for flag in ("1", "0"):
        os.environ["ALLEN_FAST_FEATS"] = flag
        try:
            env = _env(n=12, seed=11)
            assert (env.fast is not None) == (flag == "1")
            rng = np.random.default_rng(2)
            obs = [env.reset().copy()]
            for _ in range(150):
                a = np.stack([rng.integers(0, 17, env.num_agents), rng.integers(0, 2, env.num_agents),
                              rng.random(env.num_agents) < 0.1, rng.random(env.num_agents) < 0.3], -1).astype(np.int64)
                obs.append(env.step(a)[0].copy())
            outs.append(np.stack(obs))
        finally:
            os.environ.pop("ALLEN_FAST_FEATS", None)
    d = np.abs(outs[0] - outs[1]).max(-1)
    print(f"env obs: rows {d.size} differ {(d > 1e-4).sum()} worst {d.max():.2e}")
    assert (d > 1e-4).mean() <= 0.002


def test_route_through_switches_matches():
    """The rare branch: the target can only be reached after hitting a switch. Gates are closed on purpose, and the
    test asserts the branch really ran (a slash hint at a switch, or a route whose target is a switch)."""
    env = _env(n=2)
    ref = ZoneNav(env.arena_infos)
    calls = {"n": 0}
    orig = ref._toggled

    def counted(*a):
        calls["n"] += 1
        return orig(*a)

    ref._toggled = counted
    rng = np.random.default_rng(3)
    gated = [a for a in range(len(ref.gates)) if ref.gates[a] and ref.switches[a]]
    assert gated
    mw0, _, pb0 = (np.asarray(x) for x in env.vec.get_map_dynamic())
    rows = bad = through = 0
    for _ in range(60):
        M = 64
        ai = rng.choice(gated, M)
        raw = np.zeros((M, 277), np.float32)
        raw[:, 0:2] = rng.uniform(-0.95, 0.95, (M, 2))
        raw[:, 15:17] = rng.uniform(-0.9, 0.9, (M, 2))
        raw[:, 19] = 1.0
        raw[:, 271:275] = (-1, -1, 1, 1)
        mw = np.zeros((M,) + mw0.shape[1:], np.float32)
        for m in range(M):
            for g, gate in enumerate(ref.gates[ai[m]]):
                mw[m, g] = gate["positions"][rng.integers(len(gate["positions"]))]
        pb = np.zeros((M, pb0.shape[1]), np.float32)
        for m in range(M):
            c0 = calls["n"]
            n, b, _ = _cmp_route(ref, env.fast, ai[m:m + 1], raw[m:m + 1], np.ones(1, bool), pb[m:m + 1], mw[m:m + 1], 1, True)
            hit = calls["n"] > c0
            through += hit
            rows, bad = rows + n, bad + b
    print(f"switch routes: rows {rows}, through a switch {through}, differ {bad}")
    assert through >= 50, "the switch branch was not exercised"
    assert bad <= 0.002 * rows


def test_env_is_freed():
    """D86: the gate callback used to keep every dropped env's route tables alive."""
    import gc
    import weakref

    env = _env(n=2)
    r = weakref.ref(env.zonenav)
    del env
    gc.collect()
    assert r() is None


def test_the_way_starts_on_my_side_of_the_wall():
    """D243: who leans on a wall stands in a cell that nobody can walk in; the best cell around it could lie behind the wall. The second half of the maps knows (true_routes)."""
    from allen_bot.mapgrid import _pts_in_shape
    from allen_bot.zonenav import true_routes
    env = _env(n=2); A = len(env.arena_infos); ref = ZoneNav([*env.arena_infos, *true_routes(env.arena_infos)]); assert ref.side[0] is None and ref.side[A] is not None
    rng, S = np.random.default_rng(5), np.linspace(.03, 1., 30); mw0, _, pb0 = (np.asarray(x) for x in env.vec.get_map_dynamic()); rows = bad = 0; through, looks, longer = np.zeros(2, int), 0, 0
    for a in (0, 1):  # rooms, maze
        mi = env.arena_infos[a]; mid, half = np.array(mi["center"]), np.array(mi["size"]) / 2; moving = {int(m["wall_index"]) for m in mi["moving_walls"]}
        walls = [w for i, w in enumerate(mi["solid_walls"]) if i not in moving]; solid = lambda x, y: np.any([_pts_in_shape(x, y, w) for w in walls], 0)
        p = mid + rng.uniform(-.95, .95, (6000, 2)) * half; ring = np.linspace(0, 2 * np.pi, 13)[:-1]
        free = ~solid(p[:, 0], p[:, 1]); touch = np.zeros(len(p), bool)
        for r, out in ((.4, False), (.6, True)):  # not in a wall, and close to one
            h = solid(p[:, :1] + r * np.cos(ring), p[:, 1:] + r * np.sin(ring)).any(1); free, touch = (free, h) if out else (free & ~h, touch)
        p = p[free & touch][:500]; M = len(p); raw = np.zeros((M, 277), np.float32); raw[:, :2] = (p - mid) / half; foe = mid + rng.uniform(-.9, .9, (M, 2)) * half
        raw[:, 15:17] = (foe - p) / (2 * half); raw[:, 19] = 1.; raw[:, 271:275] = -1, -1, 1, 1; assert M > 200
        mw = np.zeros((M,) + mw0.shape[1:], np.float32); pb = np.zeros((M, pb0.shape[1]), np.float32)
        for g, gate in enumerate(ref.gates[a]): mw[:, g] = gate["home"]
        d = []
        for k in (0, 1):
            n, b, _ = _cmp_route(ref, env.fast, np.full(M, a + k * A), raw, np.ones(M, bool), pb, mw, 1, True); rows, bad = rows + n, bad + b
            f, _, e = ref.biased_feats(np.full(M, a + k * A), raw, pb=pb, mw=mw); d.append(e)
            through[k] += (np.isfinite(e) & solid(p[:, :1] + S * f[:, 1:2], p[:, 1:] + S * f[:, 2:3]).any(1)).sum()
        ok = np.isfinite(d[0]) & np.isfinite(d[1]); looks += M; longer += (d[1] - d[0] > 3)[ok].sum(); assert (d[1] >= d[0] - 1e-3)[ok].all()
    print(f"beside a wall {looks}: the arrow goes through it {through}, the way is 3 or more longer {longer}; Rust differs in {bad} of {rows}")
    assert bad <= .005 * rows and through[0] > 40 and through[1] < through[0] / 8 and longer > 20
