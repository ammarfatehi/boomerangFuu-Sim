"""The Rust predictions of training (`_sim_core.AllenPath`, fastpath.py) give the same bits as the numpy code the match bot runs."""
import os

import numpy as np
import pytest

from allen_bot import dashpath, fastpath, inputfix

pytestmark = pytest.mark.skipif(not fastpath.available(), reason="_sim_core built without AllenPath")
EVENT, ALL = "rooms,maze,enclosed,square,temple,pinball", "rooms,maze,enclosed,square,temple,pinball,island,crate_yard,city_docks,marketplace"


def same(a, b, what):
    if a is None or b is None:
        assert a is None and b is None, what
    elif isinstance(a, tuple):
        assert len(a) == len(b), what
        for k, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{what}[{k}]")
    else:
        assert a.shape == b.shape and a.dtype == b.dtype, f"{what}: {a.shape} {a.dtype} / {b.shape} {b.dtype}"
        bad = np.nonzero(~((a == b) | (np.isnan(a) & np.isnan(b)) if a.dtype.kind == "f" else a == b))
        assert bad[0].size == 0, f"{what}: {bad[0].size} of {a.size} differ, first at {[int(q[0]) for q in bad]}: {a[bad][:3]} / {b[bad][:3]}"


def test_cosine_is_numpys():
    x = np.concatenate([np.linspace(0, 1.6, 3_000_001), np.random.default_rng(0).random(2_000_000) * 1.5708]).astype(np.float32)
    same(np.cos(x), fastpath.core_class().cos(x), "cos")


@pytest.mark.parametrize("arenas,recall,seed", [(EVENT, 0.2, 1), (EVENT, 0.0, 2), (ALL, 0.1, 3)])
def test_every_call_of_real_play(monkeypatch, arenas, recall, seed):
    """Two players press at random in 48 games; every question the Rust code is asked is asked of numpy too."""
    monkeypatch.setenv("ALLEN_ARENAS", arenas)
    monkeypatch.setenv("ALLEN_FAST_INPUTS", "0")  # with all inputs in Rust (fastinputs.py) these are not called from here
    from allen_bot.env import AllenVecEnv
    from allen_bot.menu import N_MOVES
    env = AllenVecEnv(num_envs=48, learner_seats=2, active_players=2, seed=seed, oob_feats=True, path_feats=True, grid_feats=True, recall_feats=True, menu=True, true_inputs=True, opp_mix=(1, 0, 0))
    live, n = env.live, dict(run=0, rows=0, brake=0, discs=0, steered=0, flying=0, cast=0, water=0, wet=0, portal=0)
    fast = live.fast
    assert fast is not None

    def ref(f, *a, **k):
        was, live.fast = live.fast, None
        try:
            return f(*a, **k)
        finally:
            live.fast = was

    class Both:
        sync = fast.sync  # test_fastlook.py

        def run(self, *a):
            *b, brake, rows, keep, last, discs = a
            n["run"] += 1; n["rows"] += len(rows); n["brake"] += brake is not None; n["discs"] += discs is not None; n["portal"] += int(live.has_portal[live.ai[rows]].sum())
            x, y = fast.run(*a), ref(dashpath._run, *b, brake, live, rows, keep, last, discs)
            same(y, x, "run")
            return x

        def steered(self, pos, vel, acc, phase, age, top, owner, target, rows, recall, H, traj):
            n["steered"] += 1; n["flying"] += len(pos)
            x = fast.steered(pos, vel, acc, phase, age, top, owner, target, rows, recall, H, traj)
            same(ref(inputfix.rollout_steered, pos, vel, acc, phase, age, top, owner, target, live, rows, recall, H, traj), x, "steered")
            return x

        def cast(self, *a):
            n["cast"] += len(a[0])
            x = fast.cast(*a)
            same(ref(live.cast, *a), tuple(x), "cast")
            return x

        def over_hazard(self, rows, p):
            x = fast.over_hazard(rows, p)
            n["water"] += len(rows); n["wet"] += int(x.sum())
            same(ref(live.over_hazard, rows, p), x, "over_hazard")
            return x

    live.fast = Both()
    rng = np.random.default_rng(seed)
    a = np.zeros((env.num_agents, 4), np.int64)
    for _ in range(260):
        new = rng.random(env.num_agents) < 0.35
        a[new, 0] = rng.integers(0, N_MOVES, int(new.sum()))
        if recall:
            a[rng.random(env.num_agents) < recall, 0] = N_MOVES - 1
        env.step(a)
        rows = rng.integers(0, env.num_agents, 40)
        wh = env.arena_wh[live.ai[rows]]
        at = (env.arena_centers[live.ai[rows]] + (rng.random((40, 2)) - 0.5) * wh * 1.05).astype(np.float32)
        ang = rng.random(40) * 6.3
        live.cast(rows, at[:, 0], at[:, 1], np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32), (rng.random(40) * 8).astype(np.float32), 0.5)
        live.over_hazard(rows, at)
    print(n)
    assert n["rows"] > 2000 and n["flying"] > 2000 and n["wet"] > 50 and (n["discs"] > 0 or arenas != EVENT) and n["portal"] > 0


def _inputs(n: int = 700, seed: int = 3) -> np.ndarray:
    """Rows of inputs with everything the menu looks at switched on and off at random."""
    from allen_bot.features import TOTAL_FEAT_DIM_PATH
    from allen_bot.recall import REC_W
    g = np.random.default_rng(seed)
    f = g.normal(0, 0.6, (n, TOTAL_FEAT_DIM_PATH + REC_W)).astype(np.float32)
    on = g.random(f.shape) < 0.5
    f[on] = g.choice(np.array([0.0, 1.0], np.float32), int(on.sum()))
    return f


def test_menu_in_numpy_has_the_bits_of_torch(monkeypatch):
    """rel_inputs and block run in numpy for torch inputs on the CPU."""
    import torch
    from allen_bot import menu as M
    f = torch.from_numpy(_inputs())
    logits = torch.zeros(len(f), M.N_MOVES)
    for n in (1, 5, 64, 700):
        fast = M.rel_inputs(f[:n]), M.block(logits[:n], f[:n], True, False, True)
        with monkeypatch.context() as m:
            m.setattr(M, "_plain", lambda x: None)
            slow = M.rel_inputs(f[:n]), M.block(logits[:n], f[:n], True, False, True)
        assert all(torch.equal(a, b) for a, b in zip(fast, slow))


def test_a_disc_of_ours_is_out():
    from allen_bot import menu as M
    from allen_bot.features import DISC_FEAT_DIM, DISC_SLICE_START
    f = _inputs()
    o = DISC_SLICE_START + np.arange(12) * DISC_FEAT_DIM
    f[::2, o + 6] = 0.0  # else one is nearly always out
    f[1::4, o[:-1] + 6] = 0.0  # only the last one
    out = np.any([(f[:, k + 6] > 0.5) & (f[:, k + 7] > 0.5) for k in o], 0)
    on = lambda i: f[:, i] > 0.5
    assert 0.1 < out.mean() < 0.9
    assert np.array_equal(M.open_kinds(f)[M.RECALL], out & ~on(6) & ~on(9) & ~on(10) & ~on(11) & ~on(12) & ~on(M._R + 4))


def test_sequences_are_cut_as_before():
    """Replay._cut against the loop over seats it replaced, and a batch sent ahead against the same one sent alone."""
    from allen_bot.lstm import Replay
    g = np.random.default_rng(5)
    for W, T, B in ((240, 32, 40), (0, 16, 7), (48, 16, 1)):
        begin = np.maximum.accumulate(np.where(g.random((W + T, B)) < 0.04, np.arange(W + T)[:, None], -1), 0)[W:]
        seats = g.permutation(B)[:max(1, B // 2)]
        c, bg, ids, seq = Replay._cut(dict(begin=begin, W=W, R=W + T), seats), begin[:, seats], {}, np.zeros((T, len(seats)), np.int64)
        for i in range(len(seats)):
            for b in np.unique(bg[:, i]):
                seq[bg[:, i] == b, i] = ids.setdefault((i, int(b)), len(ids))
        k, start = len(ids), np.array([max(b, 0) for _, b in ids])
        assert np.array_equal(c["seq"], seq) and len(c["who"]) == -(-k // 16) * 16
        assert np.array_equal(c["who"][:k], [i for i, _ in ids]) and np.array_equal(c["early"][:k], [b < 0 for _, b in ids])
        assert np.array_equal(c["seat"], seats[c["who"]]) and np.array_equal(c["pos"], W + np.arange(T)[:, None] - start[seq])
        assert np.array_equal(c["at"][:, :k], np.minimum(start[None] + np.arange(W + T)[:, None], W + T - 1))


def test_who_is_near_a_ray_is_looked_up(monkeypatch):
    """Speed 45: with the index of the walls every ray meets what numpy says, on all maps, with gates elsewhere and pots broken, and also from outside of the map or without end."""
    monkeypatch.setenv("ALLEN_ARENAS", ALL)
    from allen_bot.env import AllenVecEnv
    from allen_bot.livemap import LiveMap
    infos = AllenVecEnv(num_envs=2, learner_seats=2, active_players=2, seed=1, true_inputs=True, menu=True, oob_feats=True, path_feats=True, grid_feats=True, recall_feats=True, opp_mix=(1, 0, 0)).arena_infos
    A, g, f = len(infos), np.random.default_rng(5), np.float32
    M = 6 * A
    a, b = LiveMap(infos, M), fastpath.attach(LiveMap(infos, M))
    assert a.n_mw and a.n_pr and b.fast is not None and hasattr(b.fast.core, "index")
    hits = 0
    for turn in range(4):
        ai = g.integers(0, A, M)
        mw = a.home[ai] + g.normal(0, 3, (M, a.n_mw, 2)).astype(f) * (turn > 0)
        pb = (g.random((M, a.n_pr)) < 0.4 * (turn > 1)).astype(f)
        a.sync(ai, mw, pb), b.sync(ai, mw, pb)
        for radius in (0.0, 0.3, 0.48):
            for far in (0.3, 2.0, 9.0, 60.0, 3e8, np.inf):
                K, t = 1500, g.random(1500) * 2 * np.pi
                q = (g.integers(0, M, K), g.uniform(-20, 20, K).astype(f), g.uniform(-14, 14, K).astype(f), np.cos(t).astype(f), np.sin(t).astype(f), np.full(K, far, f))
                with np.errstate(all="ignore"):
                    x, y = a.cast(*q, radius), b.cast(*q, radius)
                same(tuple(x), tuple(y), f"radius {radius}, reach {far}"); hits += int(x[0].sum())
    assert hits > 20_000
