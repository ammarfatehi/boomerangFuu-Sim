"""D83: the training env starts rounds like the tournament harness, and the hooks are inert when off."""
import json

import numpy as np
import pytest

from bfu_sim._sim_core import VecSimCore
from allen_bot.env import AllenVecEnv
from allen_bot.eval_bots import load_world
from allen_bot.spawns import spawn_alts

ARMED = 6  # raw obs: self armed flag


@pytest.fixture(autouse=True)
def _our_maps(monkeypatch):
    """The maps we train and compete on. On Donut, Drift and Split the simulator starts players up to 5.3, 2.5 and .8 from the map's spawn points even without offsets (2026-12-31, not looked into: no bot plays there)."""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball,crate_yard,marketplace")


def _pos(env):
    wh = env.arena_wh[env.get_arena_indices()]
    return env.obs[:, :2, 0:2] * wh[:, None, :] * 0.5  # (N, 2 players, xy) arena units


def _spawns(env):
    return [np.asarray([[p["x"], p["y"]] for p in json.loads(j)["player_spawns"]]) for j in _jsons()]


def _jsons():
    return load_world()[1]


def test_hooks_off_is_bit_identical():
    const, jsons, _ = load_world()
    a = VecSimCore(const, jsons, 16, seed=5, active_players=2, powerups_enabled=False, obs_version=2)
    b = VecSimCore(const, jsons, 16, seed=5, active_players=2, powerups_enabled=False, obs_version=2)
    b.set_spawn_alts([])
    b.set_spawn_swap(0.0)
    b.set_sd_curriculum(0.0, 0.0, 0.0)
    b.reset_all(active_players=2, powerups_enabled=False)
    a.reset_all(active_players=2, powerups_enabled=False)
    rng = np.random.default_rng(0)
    bt = np.zeros((16, 6), np.int32)
    for _ in range(400):
        act = rng.uniform(-1, 1, (16, 6, 5)).astype(np.float32)
        act[..., 2:] = act[..., 2:] > 0.6
        oa, ob = a.step(act, bt), b.step(act, bt)
        assert np.array_equal(np.asarray(oa[0]), np.asarray(ob[0]))


def test_delay_and_jitter_off_starts_on_spawn_points_armed():
    env = AllenVecEnv(num_envs=64, learner_seats=1, active_players=2, seed=3, obs_version=2,
                      combat_delay_s=0.0, spawn_jitter=0.0)
    sp, ai, pos = _spawns(env), env.get_arena_indices(), _pos(env)
    for e in range(env.N):
        d = np.linalg.norm(pos[e][:, None] - sp[ai[e]][None], axis=-1).min(1)
        assert d.max() < 1e-3, (e, d)
    assert (env.obs[:, :2, ARMED] > 0.5).all()


def test_tournament_start_is_the_default():
    env = AllenVecEnv(num_envs=256, learner_seats=1, active_players=2, seed=3, obs_version=2)
    assert env.combat_delay_s == 1.2 and env.spawn_jitter == 1.5
    sp, ai, pos = _spawns(env), env.get_arena_indices(), _pos(env)
    d = np.asarray([np.linalg.norm(pos[e][:, None] - sp[ai[e]][None], axis=-1).min(1) for e in range(env.N)])
    assert d.max() <= 1.5 + 1e-3, d.max()
    assert d.mean() > 0.5 and (d > 1.0).mean() > 0.2, (d.mean(), (d > 1.0).mean())  # uniform in the disc: mean 1.0
    assert not (env.obs[:, :2, ARMED] > 0.5).any(), "nobody holds a disc at the start"
    a = np.zeros((env.num_agents, 4), np.int64)
    a[:, 0] = 16  # stand still
    armed_at = np.full(env.N, -1)
    for k in range(45):  # 90 ticks
        env.step(a)
        now = (env.obs[:, 0, ARMED] > 0.5) & (armed_at < 0)
        armed_at[now] = (k + 1) * 2
    assert (armed_at > 0).all()
    assert 70 <= armed_at.min() and armed_at.max() <= 76, (armed_at.min(), armed_at.max())  # 1.2 s = 72 ticks


def test_offsets_survive_moving_gates():
    """D86: a gate that moves gives its world a private copy of the map; the next rounds on that map must still start off
    the exact spawn points. Every round here is on a gate map, so before the fix most later rounds failed."""
    jsons = [j for j in _jsons() if json.loads(j)["id"] in ("maze", "square")]
    if not jsons:
        pytest.skip("no gate map in ALLEN_ARENAS")
    const, _, _ = load_world()
    cd = json.loads(const)
    moved = later = exact = 0
    for j in jsons:  # one map per sim: the same map again after every reset
        sp = np.asarray([[p["x"], p["y"]] for p in json.loads(j)["player_spawns"]])
        b = json.loads(j)["bounds"]
        half = np.asarray([b["max_x"] - b["min_x"], b["max_y"] - b["min_y"]]) / 2
        mid = np.asarray([b["max_x"] + b["min_x"], b["max_y"] + b["min_y"]]) / 2
        v = VecSimCore(const, [j], 32, seed=9, active_players=2, powerups_enabled=False, obs_version=2)
        v.set_spawn_alts(spawn_alts([j], cd, 1.5))
        obs = np.asarray(v.reset_all(active_players=2, powerups_enabled=False))
        rng = np.random.default_rng(0)
        home = np.asarray(v.get_map_dynamic()[0]).copy()
        for _ in range(4):
            act = np.zeros((32, 6, 5), np.float32)
            for _t in range(900):  # walk around slashing: hits switches
                if _t % 20 == 0:
                    act[:, :2, :2] = rng.uniform(-1, 1, (32, 2, 2))
                act[:, :2, 4] = _t % 40 < 2
                v.step(act, np.zeros((32, 6), np.int32))
            moved += int((np.abs(np.asarray(v.get_map_dynamic()[0]) - home).max((1, 2)) > 0.1).sum())
            obs = np.asarray(v.reset_all(active_players=2, powerups_enabled=False))
            pos = obs[:, :2, :2] * half + mid
            d = np.linalg.norm(pos[:, :, None] - sp[None, None], axis=-1).min(-1)
            later += d.size
            exact += int((d < 2e-3).sum())
    assert moved > 5, "no gate moved: the test did not exercise the bug"
    assert exact <= 0.02 * later, (exact, later, moved)


def test_seat_swap_gives_the_learner_both_sides():
    sides = {}
    for swap in (0.0, 1.0, 0.5):
        env = AllenVecEnv(num_envs=256, learner_seats=1, active_players=2, seed=3, obs_version=2,
                          combat_delay_s=0.0, spawn_jitter=0.0, seat_swap=swap)
        sp, ai, pos = _spawns(env), env.get_arena_indices(), _pos(env)
        idx = np.asarray([np.linalg.norm(pos[e][:, None] - sp[ai[e]][None], axis=-1).argmin(1) for e in range(env.N)])
        four = np.asarray([len(sp[ai[e]]) > 3 for e in range(env.N)])
        assert four.any()
        sides[swap] = (idx[four, 0] >= 2).mean()
        assert (np.abs(idx[four, 0] - idx[four, 1]) == 2).all()  # still opposite spawn points
    assert sides[0.0] == 0.0 and sides[1.0] == 1.0 and 0.35 < sides[0.5] < 0.65, sides


def test_alts_are_valid_start_points():
    const, jsons, _ = load_world()
    from bfu_sim.spawn_jitter import SpawnChecker
    from training.map_info import build_map_info
    cd = json.loads(const)
    alts = spawn_alts(jsons, cd, 1.5)
    for j, t in zip(jsons, alts):
        a = json.loads(j)
        chk = SpawnChecker(build_map_info(a, cd))
        assert len(t) == len(a["player_spawns"])
        for sp, c in zip(a["player_spawns"], t):
            assert len(c) >= 1
            for x, y in c:
                assert np.hypot(x - sp["x"], y - sp["y"]) <= 1.5 + 1e-6
                assert (x, y) == (sp["x"], sp["y"]) or chk.path_ok(sp["x"], sp["y"], x, y)
