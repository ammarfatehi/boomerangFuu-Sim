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
