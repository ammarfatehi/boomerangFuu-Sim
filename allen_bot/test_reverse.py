"""D98: the reverse curriculum starts rounds before our own kills, for the right enemy, and moves back as we succeed."""
import copy

import numpy as np
import pytest
import torch

from allen_bot.policy import AllenPolicy
from allen_bot.reverse import BINS, CAP, STEP_N, ReverseStarts
from allen_bot.snapshot import SnapshotPool, pool_member

KW = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")


def _env(n=24, opps=("net", "net2"), **kw):
    """Random nets as enemies: they die often enough that random buttons score kills."""
    from allen_bot.env import AllenVecEnv

    env = AllenVecEnv(num_envs=n, seed=5, **{**KW, **kw})
    pool = SnapshotPool(None, "cpu", seed=1)
    for i, o in enumerate(opps):
        torch.manual_seed(i)
        pool.add_net(AllenPolicy(obs_dim=env.obs_dim).eval() if o.startswith("net") else pool_member(o))
    pool.fixed_weights = [1.0] * len(opps)
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    return env


def _acts(rng, n):
    return np.stack([rng.integers(0, 17, n), rng.random(n) < 0.8, rng.random(n) < 0.05, rng.random(n) < 0.3], -1).astype(np.int64)


def _enemy(env):
    return np.where(env.is_snap[:, 1], env.snap_idx[:, 1], env.script_idx[:, 1])


def test_rounds_start_before_our_kills_against_the_drawn_enemy():
    env, rng = _env(reverse=0.5), np.random.default_rng(1)
    rv: ReverseStarts = env.mid
    drawn = {}
    real = env._draw_opponents
    env._draw_opponents = lambda e: (real(e), drawn.__setitem__(e, int(_enemy(env)[e])))[0]
    infos, kills, busy, starts = [], 0, [], 0
    for t in range(2600):
        obs, r, *_ = env.step(_acts(rng, 24))
        assert np.isfinite(obs).all() and np.isfinite(r).all()
        for e in np.nonzero(env.ended)[0]:
            m = rv.cur[e]
            if m is not None:
                starts += 1
                assert m["opp"] == drawn[int(e)] == _enemy(env)[e], "practice is against the enemy that was drawn"
                assert m["bin"] <= rv.front[m["opp"]]
                assert int(env.start_tick[e]) > 0
        infos += env.pop_infos()
        if t > 1300:
            busy.append(sum(m is not None for m in rv.cur) / 24)
    mid, full = [i for i in infos if i["mid"]], [i for i in infos if not i["mid"]]
    assert starts > 30 and len(full) > 20 and {i["mid"] for i in mid} == {"kill"}
    assert all(i["start_tick"] > 0 and i["mid_front"] > 0 for i in mid) and all(i["start_tick"] == 0 for i in full)
    assert np.mean(busy) == pytest.approx(0.5, abs=0.06), "the share is a share of the games running, whatever their length"
    for (k, b), q in rv.buf.items():
        assert len(q) <= CAP
        for m in q:
            assert BINS[b] - 1e-6 <= m["lag"] < BINS[b + 1] + 1e-6 and m["opp"] == k
    near, whole = np.mean([i["kills"] > 0 for i in mid]), np.mean([i["kills"] > 0 for i in full])
    assert near > whole + 0.15, f"a kill is closer from there: {near:.2f} vs {whole:.2f}"


def test_replaying_the_same_buttons_gives_the_kill_again():
    """The saved distance is right: from a moment `lag` s before a kill, the same buttons kill after exactly that long."""
    n = 24
    env, rng = _env(n, opps=("net",), reverse=0.5), np.random.default_rng(2)  # practice rounds included
    rv = env.mid
    log, hits = [], []
    orig = rv._pick_kill

    def note(e):
        orig(e)
        hits.append((rv.t, e, [m for q in rv.buf.values() for m in q if "chk" not in m]))
        for m in hits[-1][2]:
            m["chk"] = 1

    rv._pick_kill = note
    for _ in range(1500):
        log.append(_acts(rng, n))
        env.step(log[-1])
    todo = [(t, e, m) for t, e, ms in hits for m in ms][:60]
    assert len(todo) > 12
    rv._pick_kill, rv._start_midway = (lambda e: None), (lambda e: False)
    ok = 0
    for i in range(0, len(todo), n):
        part = todo[i:i + n]
        env.ep_kills[:] = 0
        for slot, (_, _, m) in enumerate(part):
            rv.restore(slot, m)
        env._refresh_features(reset_mask=np.zeros(n, bool))
        when = {}
        for s in range(int(BINS[-1] / rv.dt) + 2):
            a = np.zeros((n, 4), np.int64)
            for slot, (t, e, m) in enumerate(part):
                j = t - int(round(m["lag"] / rv.dt)) + s  # first decision after the copy
                if j < t:
                    a[slot] = log[j][e]
            before = env.ep_kills[:, 0].copy()
            env.pop_infos()
            env.step(a)
            got = (env.ep_kills[:, 0] > before) | np.isin(np.arange(n), [x["env"] for x in env.pop_infos() if x["kills"] > 0])
            for slot in np.nonzero(got)[0]:
                when.setdefault(int(slot), s + 1)
        for slot, (_, _, m) in enumerate(part):
            ok += when.get(slot) == int(round(m["lag"] / rv.dt))
    assert ok == len(todo), (ok, len(todo))


def test_frontier_moves_with_results():
    rv = ReverseStarts.__new__(ReverseStarts)
    rv.front, rv.score = {}, {}
    f = lambda: rv.front.get(0, 0)
    go = lambda b, wins, n=STEP_N: [rv._note(0, b, i < wins) for i in range(n)]
    go(0, 12)
    assert f() == 1 and rv.front_s(0) == BINS[2], "60% -> one bin back"
    go(0, 0, 100)
    assert f() == 1, "only results at the frontier count"
    go(1, 11)
    assert f() == 1
    go(1, 5)
    assert f() == 0, "25% -> closer again"
    for _ in range(30):
        go(f(), STEP_N)
    assert f() == len(BINS) - 2 and rv.front_s(0) == BINS[-1]
    assert rv.front_s(1) == BINS[1], "each enemy has its own frontier"


def test_off_changes_nothing_and_bad_mixes_are_refused():
    a, b = _env(8), _env(8, reverse=1e-12)
    r1, r2 = np.random.default_rng(2), np.random.default_rng(2)
    for _ in range(200):
        for u, v in zip(a.step(_acts(r1, 8)), b.step(_acts(r2, 8))):
            np.testing.assert_array_equal(u, v)
    for kw in (dict(mid_starts=0.3), dict(memory=4), dict(active_players=3)):
        with pytest.raises(ValueError):
            _env(4, reverse=0.5, **kw)


def test_works_through_the_rollout_workers():
    from allen_bot.parallel_env import ParallelAllenEnv

    env = ParallelAllenEnv(workers=2, num_envs=16, seed=5, reverse=0.5, **KW)
    try:
        pol = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim).eval()
        env.setup_rollouts(200)
        for _ in range(3):
            roll, _t = env.rollout(pol.actor_state_dict())
        assert np.isfinite(roll["obs"]).all() and np.isfinite(roll["rew"]).all()
        assert all("mid_front" in i for i in env.pop_infos())
    finally:
        env.close()
