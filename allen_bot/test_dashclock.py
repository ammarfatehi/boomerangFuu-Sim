"""D239: the dash clocks as the game runs them: a slash out of a dash gives back what was left of it. Against the simulator's own clock, in numpy and in Rust, for ourselves and the enemy."""
import os

import numpy as np
import pytest
import torch

os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
from allen_bot import features as F
from allen_bot.physics import ArenaWalls

HIS = F.OPP_SLICE_START + F.OPP_BASE_W + F.OPP_ENG_W


class Dasher:
    """Runs around the enemy, dashes a lot and often slashes in the middle of it."""

    def __init__(self, seed):
        self.r, self.left = np.random.default_rng(seed), -1

    def act(self, o):
        d = o[15:17] + self.r.normal(0, .3, 2)
        go = self.left < 0 and self.r.random() < .06
        if go: self.left = int(self.r.integers(2, 26))
        self.left -= 1
        return np.array([*(d / max(np.linalg.norm(d), 1e-5)), 0, go, self.left in (0, 1)], np.float32)


@pytest.fixture(scope="module")
def looks():
    """-> (inputs without, inputs with, my clock, his clock, both in s) a decision"""
    from bfu_sim.env import BoomerangFuEnv
    out = []
    for k in range(16):
        arena = ("rooms", "square", "temple", "maze")[k % 4]
        e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
        e.reset(seed=900 + k, options={"arena_id": arena, "active_players": 2, "powerups_enabled": False})
        mi, bots, fe = e.get_map_info(), [Dasher(k), Dasher(k + 50)], [F.FeatureExtractor(1, oob=True, fix=True) for _ in range(2)]
        kw = dict(arena_walls=ArenaWalls.from_map_info(mi), arena_centers=np.array([mi["center"]], np.float32)); wh = np.array([mi["size"]], np.float32)
        for t in range(700):
            if len(e.agents) < 2: break
            ob, P = e.get_observations_version(2), e.get_snapshot()["players"]
            if t % 2 == 0:
                raw = np.clip(F.adapt_obs_277(np.array(ob["player_0"], np.float32)), -10, 10)[None]
                a, b = fe[0].transform(raw, wh, **kw)[0], fe[1].transform(raw, wh, dash_clock=np.ones(1, bool), **kw)[0]
                if P[0]["alive"] and P[1]["alive"] and t > 80: out.append((a, b, max(P[0]["dash_cd"], 0), max(P[1]["dash_cd"], 0)))
            e.step({f"player_{i}": x.act(np.array(ob[f"player_{i}"], np.float32)) for i, x in enumerate(bots)})
    return [np.array(x) for x in zip(*out)]


def test_it_is_the_games_clock(looks):
    a, b, mine, his = looks; assert len(a) > 1000
    for at, true in ((F.MY_DASH_AT, mine), (HIS, his)):
        old, new = (np.abs(x[:, at] * F.DASH_CD_S - true) > .05 for x in (a, b))
        print(f"wrong by more than .05 s: {old.mean():.2%} -> {new.mean():.2%} of {len(a)}")
        assert old.mean() > .03 and new.mean() < old.mean() / 4
    rest = np.delete(np.arange(a.shape[1]), [F.MY_DASH_AT, HIS]); assert np.array_equal(a[:, rest], b[:, rest])  # nothing else moves
    assert (b[:, [F.MY_DASH_AT, HIS]] <= a[:, [F.MY_DASH_AT, HIS]]).all()


def test_a_bump_and_a_new_round_give_nothing_back():
    def see(dash, slash):
        o = np.zeros((2, F.V2_OBS_DIM), np.float32); o[:, 6] = 1; o[:, 9], o[:, 10] = dash, slash; return o
    fe = F.FeatureExtractor(2, oob=True, fix=True); wh, on = np.full((2, 2), 30, np.float32), np.ones(2, bool); clock = lambda o, **k: fe.transform(o, wh, dash_clock=on, **k)[:, F.MY_DASH_AT] * F.DASH_CD_S
    clock(see(0, 0)); clock(see(1, 0)); t = clock(see(1, 0))[0]; assert abs(t - (.55 - 1 / 30)) < 1e-5
    x = clock(see(0, np.array([1, 0]))); assert abs(x[0] - (t - 1 / 30 - (.2 - 2 / 30))) < 1e-5 and abs(x[1] - (t - 1 / 30)) < 1e-5  # a slash, a bump
    fe.reset_all(); clock(see(0, 0)); clock(see(1, 0)); assert clock(see(0, 1), reset_mask=on).max() == 0  # the next round began: no old dash is looked at


def test_training_in_rust_and_numpy_and_for_the_pool(monkeypatch):
    from bfu_sim._sim_core import VecSimCore
    if not hasattr(VecSimCore, "set_spawn_alts"): pytest.skip("an older simulator")
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_clock
    from allen_bot.snapshot import SnapshotPool
    kw = dict(num_envs=8, learner_seats=1, active_players=2, seed=3, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True, true_inputs=True, seat_flip=.5)
    monkeypatch.setenv("ALLEN_FAST_INPUTS", "1"); envs = [AllenVecEnv(dash_clock=True, **kw), AllenVecEnv(**kw)]
    monkeypatch.setenv("ALLEN_FAST_INPUTS", "0"); envs.append(AllenVecEnv(dash_clock=True, **kw)); assert envs[0].fe.fast is not None and envs[2].fe.fast is None
    arch = dict(obs_dim=envs[0].obs_dim, menu=True, rel=True, true=True, lstm=16); torch.manual_seed(1); told = AllenPolicy(clock=True, **arch); assert ckpt_has_clock(told.state_dict()) and arch_from_state_dict(told.state_dict())["clock"]
    masks = []
    for e in envs:
        torch.manual_seed(5); e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.; e.pool.add_net(told); e.pool.add_net(AllenPolicy(**arch))
        for i in range(8): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    diff = 0; r = np.random.default_rng(0)
    for t in range(150):
        o = [e.learner_obs().copy() for e in envs]; np.testing.assert_array_equal(o[0], o[2]); diff += (o[0][:, F.MY_DASH_AT] != o[1][:, F.MY_DASH_AT]).sum()
        x = np.stack([np.where(r.random(8) < .6, r.integers(0, 53, 8), 0)] + [np.zeros(8, np.int64)] * 3, -1)
        for e in envs:
            torch.manual_seed(t); e.step(x); e.pop_infos()
        if t == 0:
            p = envs[0].pool; was = p.fe_t.transform
            p.fe_t.transform = lambda *a, **k: (masks.append((k["dash_clock"].copy(), envs[0].snap_idx[:, 1].copy(), k["alive_mask"].copy())), was(*a, **k))[1]
    assert diff > 0 and len(masks) > 100 and all(np.array_equal(m, live & (who == 0)) for m, who, live in masks) and any(m.any() for m, *_ in masks)
