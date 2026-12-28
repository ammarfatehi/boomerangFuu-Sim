"""D186: rewinding. Needs BFU_SERIAL=1 and a simulator that knows it."""
import os

import numpy as np
import pytest
import torch

from allen_bot import rewind as R
from allen_bot.menu import N_MOVES

serial = pytest.mark.skipif(os.environ.get("BFU_SERIAL") != "1" or not hasattr(os, "fork"), reason="needs BFU_SERIAL=1 and fork")


def test_tries_are_open_different_and_hold_the_likeliest():
    g = np.random.default_rng(0); L = g.normal(size=(200, N_MOVES)); L[g.random(L.shape) < .6] = -1e8; L[0] = -1e8; L[0, 5] = 0.
    M = R.tries(L, g); assert M.shape == (200, R.TRIES) and (M[0] == [5] + [-1] * (R.TRIES - 1)).all()
    for l, m in zip(L, M):
        k = m[m >= 0]; assert len(set(k)) == len(k) == min(R.TRIES, (l > -1e6).sum()) and (l[k] > -1e6).all() and set(np.argsort(-l)[:min(R.LIKELY, len(k))]) <= set(k)


def _rig(**kw):
    os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.policy import AllenPolicy
    env = ParallelAllenEnv(workers=2, num_envs=12, seed=5, learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True, true_inputs=True)
    env.set_pool(None, dict(ckpts=["juker", "mickbot"], weights=[1., 1.], live=False, p_win=None, window=200., prob=1., max_size=2, state=None, tmpl_ckpt=None, by_time=True, **kw))
    torch.manual_seed(0); p = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, menu=True, rel=True, true=True, lock=True, lstm=16).eval(); torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.5); return env, p


@serial
def test_the_real_games_do_not_notice():
    """Same seeds with and without rewinding in between: every number of the later rollouts is the same."""
    got = []
    for on in (False, True):
        env, p = _rig()
        try:
            env.setup_rollouts(16, 16, True); sd, out = p.actor_state_dict(), []
            for i in range(5):
                roll, _ = env.rollout(sd); out.append({k: np.array(roll[k]) for k in ("obs", "priv", "act", "rew", "fresh", "state")})
                if on and i % 2: env.rewind(9 + i, .998)
            got.append(out)
        finally: env.close()
    for a, b in zip(*got): assert all(np.array_equal(a[k], b[k]) for k in a)


@serial
def test_moment_memory_and_ratings_line_up():
    env, p = _rig()
    try:
        env.setup_rollouts(16, 16, True); sd = p.actor_state_dict(); roll, _ = env.rollout(sd); roll, _ = env.rollout(sd); last = np.array(roll["obs"][16]); env.rewind(3, .998)
        assert np.array_equal(roll["r_first"][0], last); m = np.array(roll["r_move"]); live = np.array(roll["r_live"][0]); st, first = np.array(roll["r_state"][0]), np.array(roll["r_first"][0])
        with torch.no_grad(): L = p.step(torch.from_numpy(first), torch.from_numpy(st))[0][0].numpy()
        assert (np.take_along_axis(L, np.maximum(m, 0).T, 1)[(m >= 0).T] > -1e6).all() and live.any()
        assert np.abs(roll["r_obs"][0] - roll["r_obs"][1])[live].max() > .01, "different moves, same place"
        nxt, _ = env.rollout(sd); assert np.array_equal(nxt["state"], st) and np.array_equal(nxt["obs"][0], first)  # the memory of that very moment, and play goes on from there
        r = R.Rated(); s = r.add(p, env.rewind(4, .998), .998); assert s["moments"] > 0 and r.loss(p) is not None
    finally: env.close()


def test_the_pull_finds_the_best_move_and_keeps_what_was_not_tried():
    env_obs, B = 40, 64
    class Net(torch.nn.Module):
        def __init__(s): super().__init__(); s.b = torch.nn.Parameter(torch.zeros(N_MOVES)); s.b.data[3] = 3.
        def step(s, o, st): return [s.b.expand(len(o), -1)], st
        def get_value(s, o, priv=None): return o[:, 0]
    p = Net(); r = R.Rated(); m = np.tile(np.arange(R.TRIES)[:, None], (1, B)); worth = np.where(m == 6, 1., 0.).astype(np.float32); was = torch.softmax(p.b, 0).detach().clone()
    roll = dict(r_state=np.zeros((1, 2, B, 4), np.float32), r_first=np.zeros((1, B, env_obs), np.float32), r_live=np.ones((1, B), bool), r_move=m, r_obs=np.repeat(worth[..., None], env_obs, 2), r_priv=np.zeros((R.TRIES, B, 2), np.float32), r_rew=np.zeros((R.TRIES, B), np.float32), r_over=np.zeros((R.TRIES, B), bool))
    s = r.add(p, roll, .998); o = torch.optim.Adam(p.parameters(), .05); assert s["moments"] == B and .5 < s["best_left"] < 1
    for _ in range(300): l = r.loss(p); o.zero_grad(); l.backward(); o.step()
    b = p.b.detach(); odds = float((b[6] - b[3]).exp()) / float((was[6] / was[3])); print(odds, np.exp(.998 ** R.STEPS / R.TEMP)); assert abs(np.log(odds) - .998 ** R.STEPS / R.TEMP) < .1 and torch.allclose(b[R.TRIES:], torch.zeros(N_MOVES - R.TRIES))


def test_luck_does_not_lift_rare_moves():
    """No move is better than another, the ratings are pure luck: his odds stay where they were."""
    B, D = 4000, 4
    class Net(torch.nn.Module):
        def __init__(s): super().__init__(); s.b = torch.nn.Parameter(torch.zeros(N_MOVES)); s.b.data[3] = 5.
        def step(s, o, st): return [s.b.expand(len(o), -1)], st
        def get_value(s, o, priv=None): return o[:, 0]
    p = Net(); r = R.Rated(); g = np.random.default_rng(0); m = np.tile(np.arange(R.TRIES)[:, None], (1, B)); luck = g.normal(0, .3, (R.TRIES, B)).astype(np.float32)
    roll = dict(r_state=np.zeros((1, 2, B, 4), np.float32), r_first=np.zeros((1, B, D), np.float32), r_live=np.ones((1, B), bool), r_move=m, r_obs=np.repeat(luck[..., None], D, 2), r_priv=np.zeros((R.TRIES, B, 2), np.float32), r_rew=np.zeros((R.TRIES, B), np.float32), r_over=np.zeros((R.TRIES, B), bool))
    was = torch.softmax(p.b, 0)[3].item(); r.add(p, roll, .998); o = torch.optim.Adam(p.parameters(), .01)
    for _ in range(600): l = r.loss(p); o.zero_grad(); l.backward(); o.step()
    now = torch.softmax(p.b.detach(), 0)[3].item(); print(was, now); assert abs((1 - now) / (1 - was) - 1) < .25  # with the cross entropy the rest would have doubled
