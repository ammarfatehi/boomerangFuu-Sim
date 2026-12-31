"""The ticks in Rust (`_sim_core.AllenTick`, fasttick.py) are the numpy ones to the last bit: two envs with the same seed and the same buttons, one of each, in step."""
import os

import numpy as np
import pytest

from allen_bot import fasttick
from allen_bot.env import BIASES
from allen_bot.situations import GRID2
from allen_bot.test_fastinputs import ALL, EVENT, same

os.environ.setdefault("ALLEN_WALL_BUILD", "1")  # the wall pays need their table (walltab.py)
pytestmark = pytest.mark.skipif(not fasttick.available(), reason="_sim_core built without AllenTick, or its exp is not numpy's here")
BASE = dict(learner_seats=1, active_players=2, oob_feats=True, path_feats=True, grid_feats=True, recall_feats=True, menu=True, true_inputs=True)
W = dict(win=1.0, kill=.7, death=-.3, unarmed_death=-.15, parry=.1, throw_cost=-.03, w_armed=.15, w_aim=.05, w_danger=.3)
_R = np.random.default_rng(4)
PAID = {k: float(v) for k, v in zip(_R.choice(GRID2, 160, replace=False).tolist() + ["kill", "sunk", "bank", "clash", "bounce", "lever", "crate"], np.round(_R.normal(0, .2, 167), 3))}
CASES = {
    "duel": (EVENT, dict(seat_flip=.5, opp_mix=(1, 0, 0)), W),
    "simulator's bots": (ALL, dict(seat_flip=.5, opp_mix=(.3, .4, .3), spawn_jitter=2.0, vuln_death=-.2), dict(W, w_danger=.2)),
    "four": (ALL, dict(active_players=4, learner_seats=2, opp_mix=(.6, .2, .2)), dict(W, opp_kill=-.1)),
    "six, round goes on": (EVENT, dict(active_players=6, learner_seats=3, opp_mix=(1, 0, 0), round_end_delay_s=1.45), W),
    "pool, walking pay": (EVENT, dict(seat_flip=.5, round_end_delay_s=1.45, pool=("mickbot", "juker", "aimbot:1.0", "aimbot:1.0:recall", "aimbot:0.3")), dict(W, w_nav=.1)),
    "mid-round starts": (EVENT, dict(seat_flip=.5, mid_starts=.5, pool=("mickbot", "aimbot:1.0", "aimbot:1.0:recall")), W),
    "wild starts": (EVENT, dict(seat_flip=.5, wild_starts=.6, pool=("mickbot", "aimbot:0.6")), W),
    "own circumstances": (EVENT, dict(seat_flip=.5, wild_starts=.7, wild_when="his_empty", pool=("mickbot", "aimbot:0.6")), W),
    "random pay": (ALL, dict(seat_flip=.5, wild_starts=.5, round_end_delay_s=1.45, bias=dict(PAID, grid=1, cap=.3, fade=1), pool=("mickbot", "aimbot:0.6")), W),
    "random pay in own circumstances": (ALL, dict(seat_flip=.5, wild_starts=1.0, wild_when="his_stun", round_end_delay_s=1.45, bias=dict(PAID, grid=1, cap=.3, fade=1), pool=("mickbot", "juker")), W),  # a bot of the sweeps from seed 56 on
    "pay for a style": (EVENT, dict(seat_flip=.5, bias={**{k: .1 for k in BIASES if k not in ("look", "cap", "fade", "vary")}, "dash": -.05, "cap": .4, "fade": 1}, pool=("juker", "aimbot:1.0")), W),
    "pay for rare kills": (EVENT, dict(seat_flip=.5, round_end_delay_s=1.45, bias=dict(vary=.4, fade=1), pool=("mickbot", "juker", "aimbot:1.0")), W),  # D284
    "pay for a style, four": (ALL, dict(active_players=4, learner_seats=2, opp_mix=(.6, .2, .2), bias=dict(combo=.2, back_kill=.3, stun=.1, near=.1, far=-.1, throw=-.02)), W),
    "older inputs": (EVENT, dict(seat_flip=.5, true_inputs=False, pool=("mickbot", "aimbot:1.0")), W),
    "no menu, no recall": (EVENT, dict(true_inputs=False, menu=False, recall_feats=False, opp_mix=(1, 0, 0)), W),
    "switched button": (EVENT, dict(menu=False, throw_toggle=True, true_inputs=False, pool=("mickbot", "aimbot:1.0")), W),
    "dash ahead": (EVENT, dict(seat_flip=.5, dash_ahead=True, pool=("mickbot", "aimbot:1.0")), W),
    "goals": (EVENT, dict(seat_flip=.5, goals=True, pool=("juker", "aimbot:1.0")), W),
}


def state(env) -> dict:
    skip = {"_feat_obs", "opp_mix", "raw277", "oob_side"}  # the last two are there as _next too
    out = {k: v for k, v in vars(env).items() if isinstance(v, np.ndarray) and k not in skip}
    out.update({f"priv.{k}": v for k, v in vars(env.priv).items() if isinstance(v, np.ndarray)})
    out.update({f"paid.{k}": v for k, v in env._paid.items()})
    if env.events is not None:
        out.update({f"events.{k}": v for k, v in vars(env.events).items() if isinstance(v, np.ndarray)})
        out.update({f"since.{k}": v for k, v in getattr(env.events, "since", {}).items()})
    return out


def make(monkeypatch, fast: bool, seed: int, kw: dict, weights: dict, n: int):
    from allen_bot.env import AllenVecEnv
    from allen_bot.reward import RewardCfg
    monkeypatch.setenv("ALLEN_FAST_TICK", str(int(fast)))
    monkeypatch.setenv("ALLEN_FAST_INPUTS", str(int(fast)))
    kw = {**BASE, **kw}
    pool = kw.pop("pool", None)
    env = AllenVecEnv(num_envs=n, seed=seed, reward_cfg=RewardCfg(**weights), **kw)
    assert (env.fast_tick is not None) == fast
    if pool:
        from allen_bot.policy import AllenPolicy
        from allen_bot.snapshot import SnapshotPool, pool_member
        from allen_bot.memory import split_memory
        from allen_bot.recall import split_rec
        p = SnapshotPool(AllenPolicy(obs_dim=split_rec(split_memory(env.obs_dim)[0])[0]), "cpu", seed=1)
        for x in pool:
            p.add_net(pool_member(x, obs_dim=env.obs_dim, device="cpu"))
        env.pool, env.snapshot_prob = p, 1.0
        for e in range(n):
            env._draw_opponents(e)
    return env


@pytest.mark.parametrize("name", CASES)
def test_the_same_bits(monkeypatch, name):
    from allen_bot.menu import MOVES, N_MOVES
    arenas, kw, weights = CASES[name]
    monkeypatch.setenv("ALLEN_ARENAS", arenas)
    menu = kw.get("menu", True)
    n, hits = 24, [i for i, m in enumerate(MOVES) if m[0] == "slash"]
    a, b = (make(monkeypatch, f, 7, kw, weights, n) for f in (False, True))
    rng = np.random.default_rng(3)
    act = np.zeros((a.num_agents, 4), np.int64)
    seen = dict(over=0, paid=0, died=0)
    for t in range(420):
        if t % 100 == 50:
            a.shaping_scale = b.shaping_scale = 1.0 - t / 500
        new = rng.random(len(act)) < .35
        act[new, 0], act[new, 1] = rng.integers(0, N_MOVES if menu else 9, int(new.sum())), rng.integers(0, 5 if kw.get("goals") else 2, int(new.sum()))
        if menu:
            act[rng.random(len(act)) < .15, 0] = N_MOVES - 1
        else:
            act[new, 2], act[new, 3] = rng.random(int(new.sum())) < .1, rng.random(int(new.sum())) < .2
        e = a.obs[:, :a.L, 14:16] * a.arena_wh[a.get_arena_indices()][:, None]
        near = (np.linalg.norm(e, axis=-1) < 5).reshape(-1) & (rng.random(len(act)) < .3)
        act[near, 0 if menu else 3] = rng.choice(hits, int(near.sum())) if menu else 1
        for k, (x, y) in enumerate(zip(a.step(act.copy()), b.step(act.copy()))):
            same(x, y, ("inputs", "reward", "terminal", "truncated", "mask")[k], t)
            if k == 1:
                seen["paid"] += int((x != 0).sum())
        p, q = state(a), state(b)
        assert p.keys() == q.keys()
        for k in p:
            same(p[k], q[k], k, t)
        same(a.privileged_obs(), b.privileged_obs(), "critic inputs", t)
        i, j = a.pop_infos(), b.pop_infos()
        assert i == j
        seen["over"] += len(i)
        seen["died"] += int(a.died.sum())
    print(name, seen)
    assert seen["over"] > (15 if a.active_players == 2 else 2) and seen["paid"] > 1000 and seen["died"] > 5


@pytest.mark.parametrize("flip", (0, .5))
def test_who_watches_sees_every_tick(monkeypatch, flip):
    """A tool's own object around the simulator, or its own function in place of _tick: the ticks go through it, and play stays the same."""
    monkeypatch.setenv("ALLEN_ARENAS", EVENT)
    a, b, c, d = (make(monkeypatch, f, 7, dict(seat_flip=flip, opp_mix=(1, 0, 0)), W, 8) for f in (False, True, True, True))

    class Around:
        def __init__(self, x): self.x, self.n = x, 0
        def __getattr__(self, k): return getattr(self.x, k)
        def step(self, *z):
            self.n += 1
            return self.x.step(*z)

    b.vec = Around(b.vec)
    seen, tick = [], c._tick
    c._tick = lambda *z: (seen.append(1), tick(*z))[1]
    if flip:
        d.vec._vec = Around(d.vec._vec)
    rng = np.random.default_rng(3)
    for t in range(60):
        act = np.zeros((8, 4), np.int64)
        act[:, 0] = rng.integers(0, 53, 8)
        outs = [e.step(act.copy()) for e in (a, b, c, d)]
        for o in outs[1:]:
            for k, (x, y) in enumerate(zip(outs[0], o)):
                same(x, y, str(k), t)
    assert b.vec.n == len(seen) == 120 and (not flip or d.vec._vec.n == 120)


def test_the_aimbots_pictures(monkeypatch):
    """Observations play seldom shows: threats, shots, empty hands, at random."""
    from allen_bot.aimbot import AimBot
    monkeypatch.setenv("ALLEN_ARENAS", EVENT)
    env = make(monkeypatch, True, 1, dict(opp_mix=(1, 0, 0)), W, 64)
    rng = np.random.default_rng(5)
    kinds = np.zeros(4, int)
    for t in range(300):
        o = np.zeros((64, 6, 269), np.float32)
        o[..., :6] = rng.normal(0, .5, (64, 6, 6))
        ang = rng.random((64, 6)) * 6.3
        o[..., 4], o[..., 5] = np.cos(ang), np.sin(ang)
        o[..., 6], o[..., 7], o[..., 8], o[..., 9:12] = rng.random((64, 6)) < .6, rng.random((64, 6)) < .2, (rng.random((64, 6)) < .3) * .15, rng.random((64, 6, 3)) < .1
        for k in range(5):
            o[..., 14 + 15 * k:18 + 15 * k], o[..., 18 + 15 * k] = rng.normal(0, .15, (64, 6, 4)), rng.random((64, 6)) < .5
        for k in range(12):
            d = 89 + 12 * k
            p = rng.normal(0, .2, (64, 6, 2))
            o[..., d:d + 2], o[..., d + 2:d + 4] = p, -p * rng.random((64, 6, 1)) * 4 + rng.normal(0, .05, (64, 6, 2)) if k % 3 else 0
            o[..., d + 6], o[..., d + 7] = rng.random((64, 6)) < .25, rng.random((64, 6)) < .4
        o[..., 233:265], o[..., 265], o[..., 266:268] = rng.random((64, 6, 32)) * .4, np.where(rng.random((64, 6)) < .5, 1, .7), rng.normal(0, .3, (64, 6, 2))
        env.obs[:] = o
        env._opp_dash_cd[:], env._opp_slash_cd[:] = (rng.random((2, 64, 6)) < .3) * .3
        wh = env.arena_wh[env.get_arena_indices()]
        on = rng.random((64, 6)) < rng.random()
        for skill, recall in ((1.0, False), (.4, False), (1.0, True)):
            env._aim_rec[:] = rng.random((64, 6)) < .3
            was, r = env._aim_rec.copy(), np.random.default_rng(t)
            x, y = AimBot(skill, seed=t, recall=recall), AimBot(skill, seed=t, recall=recall)
            x._recall_toggle = r.random(int(on.sum())) < .5
            y._recall_toggle = x._recall_toggle.copy()
            e, s = np.nonzero(on)
            want, got = np.zeros((2, 64, 6, 5), np.float32)
            want[e, s] = x.act(o[e, s], wh[e], dash_ready=env._opp_dash_cd[e, s] <= .01, slash_ready=env._opp_slash_cd[e, s] <= .01, recalled=was[e, s])
            env.fast_tick.aimbot(y, env, wh, on, got)
            same(want, got, f"aimbot {skill} {recall}", t)
            if recall:
                was[e, s] = x.recalling
                same(was, env._aim_rec, "recalling", t)
            else:
                same(x._recall_toggle, y._recall_toggle, "tap", t)
            kinds += [int(want[..., 2].sum()), int(want[..., 3].sum()), int(want[..., 4].sum()), int(on.sum())]
        w = np.repeat(wh, 6, 0)
        from allen_bot.reward import potential
        same(potential(o.reshape(-1, 269), w, env.cfg), env.fast_tick.potential(o.reshape(-1, 269), w), "potential", t)
    print(kinds)
    assert (kinds > 1000).all()


def test_a_counter_set_up_after_the_env_is_heard():
    """D217: tendency.py switches the events on when the env is there already; the fast ticks passed it by and it counted no round at all."""
    from allen_bot.situations import Situations
    from allen_bot.test_midstart import _env
    from allen_bot.test_wildstart import _kw
    env = _env("mickbot", 8, **_kw()); assert env.fast_tick is not None and env.fast_tick.free(env)
    env.grid = True; env.bias = {"time": 0.0}; env.events = Situations(8, env.arena_wh, env.arena_centers, env.arena_walls); seen = []; real = env._new_round; env._new_round = lambda fin: (seen.append(fin.sum()), real(fin))[1]
    assert env.fast_tick.free(env); m = np.zeros((8, 4), np.int64); m[:, 0] = 16
    for _ in range(400): env.step(m)
    assert len(seen) == 800 and sum(seen) == len(env.pop_infos()) > 0
