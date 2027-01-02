"""D66: live PFSP pool - weights follow the learner's running win rate vs each net."""
import numpy as np
import pytest
import torch.nn as nn

from allen_bot.snapshot import SnapshotPool


def test_live_pfsp():
    pool = SnapshotPool(nn.Linear(2, 2), "cpu", max_size=8, seed=0)
    for _ in range(3):
        pool.add_net(nn.Linear(2, 2))
    pool.enable_live([0.5, 0.5, 0.5])
    for _ in range(400):
        pool.record(0, 1.0)  # we always beat net 0
        pool.record(1, 0.0)  # we always lose to net 1
    assert pool.p_win[0] > 0.95 and pool.p_win[1] < 0.05 and abs(pool.p_win[2] - 0.5) < 1e-9
    w = pool.live_weights()
    assert w[0] == 0.05 and w[1] > 0.9 and abs(w[2] - 0.25) < 1e-9
    picks = np.bincount([pool.sample_index() for _ in range(5000)], minlength=3) / 5000
    assert picks[1] > 0.7 and picks[0] < 0.06, picks


def test_the_first_members_keep_their_share():
    """D218: 7 practice bots had 11% of the time beside 15 bots of the league that beat us, and what they taught was forgotten."""
    pool = SnapshotPool(nn.Linear(2, 2), "cpu", max_size=30, seed=0)
    for _ in range(12):
        pool.add_net(nn.Linear(2, 2))
    p = [0.95, 0.9, 0.5] + [0.3] * 9; pool.enable_live(p, keep=(3, 0.5)); w = pool.live_weights()
    assert abs(w[:3].sum() - 0.5) < 1e-9 and abs(w.sum() - 1) < 1e-9
    assert np.allclose(w[:3] / w[2], np.array([0.05, 0.05, 0.25]) / 0.25) and np.allclose(w[3:], w[3])  # inside a group as before
    pool.enable_live(p); assert pool.live_weights()[:3].sum() / pool.live_weights().sum() < 0.08


def test_by_time_shares_time_not_rounds():
    length, want = [240.0, 1800.0, 480.0], np.array([4.0, 1.0, 1.0]) / 6
    for by_time in (False, True):
        pool = SnapshotPool(nn.Linear(2, 2), "cpu", max_size=8, seed=0)
        for _ in range(3):
            pool.add_net(nn.Linear(2, 2))
        pool.fixed_weights, pool.by_time = [4.0, 1.0, 1.0], by_time
        played, rng = np.zeros(3), np.random.default_rng(1)
        for g in range(12000):
            k = pool.sample_index()
            t = length[k] * rng.uniform(0.5, 1.5)
            pool.note_ticks(k, t)
            played[k] += t * (g > 500)
        share = played / played.sum()
        assert (np.abs(share - want).max() < 0.03) == by_time, (by_time, share)


def test_env_reports_opponent_and_round_length(monkeypatch):
    from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import pool_member

    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed")
    env = AllenVecEnv(num_envs=12, learner_seats=1, active_players=2, seed=3, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)
    pool = SnapshotPool(None, "cpu", seed=1)
    pool.add_net(pool_member("mickbot"))
    pool.add_net(pool_member("mickbot"))  # two of him: Juker never ends a round against someone standing still
    pool.fixed_weights, pool.by_time = [1.0, 1.0], True
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(env.N):
        env._draw_opponents(e)
    now, infos = env.script_idx[:, 1].copy(), []
    for _ in range(500):  # stand still: the enemy comes and ends it
        env.step(np.tile([16, 0, 0, 0], (12, 1)))
        for i in env.pop_infos():
            assert i["opp"] == now[i["env"]], "the round is credited to the opponent that played it"
            infos.append(i)
        now = env.script_idx[:, 1].copy()
    assert len(infos) > 20 and pool.n_timed == [sum(i["opp"] == k for i in infos) for k in (0, 1)]
    for k in (0, 1):  # the average starts at 10 s
        t = [i["ticks"] for i in infos if i["opp"] == k]
        assert min(t) <= pool.avg_ticks[k] <= max(t + [600])


def test_keep_as_shares_the_kept_time_by_fixed_weights():
    """D222: our net beats Mick 97 to 3; by the win rates he got 7% of the time beside old nets of ours that teach little"""
    pool = SnapshotPool(None, "cpu", seed=1); pool.nets = [object()] * 5; pool.enable_live([.97, .7, .95, .5, .3], keep=(3, .5), keep_as=[2, 2, .5]); w = pool.live_weights()
    assert np.allclose(w[:3], np.array([2, 2, .5]) / 4.5 * .5) and np.isclose(w[3:].sum(), .5) and np.isclose(w[4] / w[3], .49 / .25)
    pool.p_win[:3] = [.1, .1, .1]; assert np.allclose(pool.live_weights()[:3], w[:3])
    for bad in (dict(keep=None, keep_as=[1, 1]), dict(keep=(3, .5), keep_as=[1, 1]), dict(keep=(2, .5), keep_as=[1, 0])):
        with pytest.raises(AssertionError): pool.enable_live([.5] * 5, **bad)


def four(p, split=(.35, .35, .2, .1), groups=(2, 3), n=9):
    pool = SnapshotPool(None, "cpu", seed=1); pool.nets = [object()] * n; pool.enable_live(p, split=split, groups=groups); return pool


def test_four_groups_keep_their_shares_of_the_time():
    """D303: 35% practice, 35% strong ones, 20% the rest, 10% those we get worse against; nobody does: to the strong ones"""
    p = [.9, .5, .4, .3, .5, .6, .7, .8, .5]; w = four(p).live_weights()
    assert np.allclose([w[:2].sum(), w[2:5].sum(), w[5:].sum()], [.35, .45, .2]) and np.isclose(w[3] / w[2], .49 / .36)  # inside a group as before
    big = four(p + [.1] * 60, n=69).live_weights(); assert np.allclose([big[:2].sum(), big[2:5].sum(), big[5:].sum()], [.35, .45, .2])  # 60 more that beat us change nothing for the others
    for bad in (dict(split=(.5, .3, .1, .2)), dict(split=(.6, .5, -.1, 0)), dict(groups=(2, 7)), dict(groups=(0, 3)), dict(groups=(2, 9))):
        with pytest.raises(AssertionError): four(p, **bad)
    pool = four(p); pool.by_time, pool.avg_ticks = True, [240.0, 1800.0, 480.0, 600.0, 900.0, 300.0, 1200.0, 240.0, 600.0]; time = np.zeros(9)
    for _ in range(20000): k = pool.sample_index(); time[k] += pool.avg_ticks[k]
    assert np.abs(time / time.sum() - w).max() < .015  # shares of time, not of rounds


def test_those_we_get_worse_against_get_their_own_share():
    pool = four([.5] * 9); rng = np.random.default_rng(2)
    for _ in range(600):
        for k in range(9): pool.record(k, float(rng.random() < .7))
    before, usual = list(pool.slip), pool.live_weights()
    for _ in range(50): pool.record(6, 0.0)  # of the rest, and nothing but losses
    w = pool.live_weights(); assert max(before) < .15 and pool.slip[6] > .3 and np.isclose(w.sum(), 1)
    used = .1 * min(1, sum(pool.slip) / .3); assert np.isclose(w[2:5].sum(), .45 - used + used * sum(pool.slip[2:5]) / sum(pool.slip)) and w[6] > usual[6] + .07
    for _ in range(300): pool.record(6, float(rng.random() < .75))  # learned again
    assert pool.slip[6] < .1 and pool.live_weights()[6] < .1
    again = four([.5] * 9); again.p_win, again.n_games = list(pool.p_win), list(pool.n_games); again.carry_slip((pool.p_last, pool.p_best)); assert np.allclose(again.live_weights(), pool.live_weights())  # resume.pt
    again.carry_slip(None); assert max(again.slip) == 0  # of a run that had no such groups
    few = four([.9] * 9); [few.record(1, 0.0) for _ in range(40)]; assert max(few.slip) == 0  # met too little to know a best


if __name__ == "__main__":
    test_live_pfsp()
    test_by_time_shares_time_not_rounds()
    print("test_pool_live OK")


def test_a_family_gets_one_bots_time():
    """Row 230: 20 saves of one bot weigh as much as one bot, and inside the family those we lose to most get more"""
    def of(p, family, **more):
        pool = SnapshotPool(None, "cpu", seed=1); pool.nets = [object()] * len(p); pool.enable_live(p, family=family, **more); return pool
    share = lambda pool: (w := pool.live_weights()) / w.sum()
    w = share(of([.5] * 24, [0, 1, 2, 3] + [4] * 20)); assert np.allclose(w[:4], .2) and np.isclose(w[4:].sum(), .2)  # without a family: 1/24 and 20/24
    w = of([.5, .9, .3], [0, 1, 1]).live_weights(); assert np.isclose(w[1:].sum(), (.05 + .49) / 2) and np.isclose(w[2] / w[1], .49 / .05)
    p = [.9, .5, .4, .3, .6, .7, .8, .5]; assert np.array_equal(of(p, None).live_weights(), of(p, list(range(8))).live_weights())  # nobody has a relative: to the bit as before
    w = of([.5] * 30, [0, 1] + [2] * 27 + [3], keep=(2, .5)).live_weights(); assert np.allclose([w[:2].sum(), w[2:29].sum(), w[29]], [.5, .25, .25])
    w = of([.5] * 30, [0, 1, 2, 3] + [3] * 25 + [4], split=(.35, .35, .2, .1), groups=(2, 2)).live_weights()  # the newest save is a strong bot, its 25 older ones are one bot of the rest
    assert np.allclose([w[:2].sum(), w[2], w[3], w[4:29].sum(), w[29]], [.35, .225, .225, .1, .1])
    a, b = of([.5] * 9, list(range(9)), split=(.35, .35, .2, .1), groups=(2, 3)), of([.5] * 28, list(range(8)) + [8] * 20, split=(.35, .35, .2, .1), groups=(2, 3))
    a.slip, b.slip = [0.0] * 8 + [.1], [0.0] * 8 + [.1] * 20; assert np.allclose([a.live_weights()[8], a.live_weights()[2:5].sum()], [b.live_weights()[8:].sum(), b.live_weights()[2:5].sum()])  # the extra time too
    b.by_time = True; b.avg_ticks = [300.0 + 40 * i for i in range(28)]; b.slip = [0.0] * 28; time = np.zeros(28)
    for _ in range(20000): k = b.sample_index(); time[k] += b.avg_ticks[k]
    assert abs(time[8:].sum() / time.sum() - b.live_weights()[8:].sum()) < .012  # shares of time, not of rounds
    with pytest.raises(AssertionError): of([.5] * 3, [0, 1])
