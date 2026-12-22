"""D94: slowed opponents act late by exactly the asked number of ticks and speed up as we win."""
import numpy as np
import pytest

from allen_bot.snapshot import SnapshotPool, pool_member

KW = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)


def _env(monkeypatch, ramp, n=12):
    from allen_bot.env import AllenVecEnv

    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed")
    env = AllenVecEnv(num_envs=n, seed=3, **KW)
    pool = SnapshotPool(None, "cpu", seed=1)
    pool.add_net(pool_member("mickbot"))
    pool.fixed_weights, pool.ramp_start = [1.0], ramp
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    return env, pool


def test_ramp_moves_with_results():
    pool = SnapshotPool(None, "cpu", seed=0)
    pool.ramp_start = 12
    d = [pool.round_delay(0) for _ in range(2000)]
    assert set(d) == {0, 12} and 0.2 < np.mean(np.array(d) == 0) < 0.3, "a quarter of the rounds at full speed"
    for _ in range(25):
        pool.note_ramp(0, 1.0, 0)  # full-speed rounds don't move it
    assert pool.ramp[0][0] == 12
    for k in range(25):
        pool.note_ramp(0, float(k % 10 < 7), 12)
    assert pool.ramp[0][0] == 11, "70% -> one tick faster"
    for _ in range(25):
        pool.note_ramp(0, 0.0, 11)
    assert pool.ramp[0][0] == 12, "lost them all -> one tick slower"
    while pool.ramp[0][0]:
        pool.note_ramp(0, 1.0, pool.ramp[0][0])
    assert {pool.round_delay(0) for _ in range(100)} == {0}
    assert pool.round_delay(1) in (0, 12), "each member has its own ramp"


def test_enemy_repeats_its_own_past_decisions(monkeypatch):
    env, _ = _env(monkeypatch, 9)
    rng, sent = np.random.default_rng(0), []
    env.opp_delay[:, 1] = np.arange(12)
    env._late[:] = 0.0
    for t in range(80):
        a = rng.random((12, 6, 5)).astype(np.float32)
        sent.append(a.copy())
        out = env._slow_opponents(a)
        np.testing.assert_array_equal(out[:, 0], sent[-1][:, 0])  # we are never slowed
        for e in range(12):
            np.testing.assert_array_equal(out[e, 1], sent[t - e][e, 1] if t >= e else np.zeros(5))
        if t == 50:
            env._late[:, 3] = 0.0  # what a new round does
            sent = [np.where(np.arange(12)[:, None, None] == 3, 0.0, x).astype(np.float32) for x in sent]


@pytest.mark.parametrize("ramp", [0, 9])
def test_rounds_report_their_delay(monkeypatch, ramp):
    env, pool = _env(monkeypatch, ramp)
    now, infos = env.opp_delay[:, 1].copy(), []
    for _ in range(400):
        env.step(np.tile([16, 0, 0, 0], (12, 1)))
        for i in env.pop_infos():
            assert i["opp_delay"] == now[i["env"]]
            infos.append(i)
        now = env.opp_delay[:, 1].copy()
    assert len(infos) > 20
    if ramp:
        assert {i["opp_delay"] for i in infos} >= {0} and max(i["opp_delay"] for i in infos) >= 9 and pool.ramp[0][0] >= 9
    else:
        assert env._late is None and not any(i["opp_delay"] for i in infos)
