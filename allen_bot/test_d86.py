"""D86: regression tests for what the infrastructure review found."""
import json

import numpy as np
import pytest
import torch

from allen_bot.env import AllenVecEnv
from allen_bot.features import TOTAL_FEAT_DIM_PATH
from allen_bot.gate import verdict
from allen_bot.policy import AllenPolicy, critic_grid_of
from allen_bot.privileged import PRIV_TOTAL_DIM


def _env(n=16, **kw):
    kw.setdefault("seed", 5)
    return AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True,
                       grid_feats=True, path_feats=True, **kw)


def _acts(rng, n):
    return np.stack([rng.integers(0, 17, n), rng.integers(0, 2, n), rng.random(n) < 0.1, rng.random(n) < 0.3], -1).astype(np.int64)


def _run(env, steps, seed=1):
    rng, infos, rets = np.random.default_rng(seed), [], np.zeros(env.N)
    for _ in range(steps):
        _, r, *_ = env.step(_acts(rng, env.N))
        rets += r
        for i in env.pop_infos():
            infos.append((i, rets[i["env"]]))
            rets[i["env"]] = 0.0
    return infos


def test_round_end_window_matches_the_match_drivers():
    """Same seed and inputs through BoomerangFuEnv (what the tournament runs) and VecSimCore: same end tick and winner."""
    from bfu_sim._sim_core import VecSimCore
    from bfu_sim.env import BoomerangFuEnv
    from allen_bot.eval_bots import load_world

    const, jsons, _ = load_world()
    js = next(j for j in jsons if json.loads(j)["id"] == "rooms")
    v = VecSimCore(const, [js], 1, seed=0, active_players=2, powerups_enabled=False, obs_version=2)
    v.auto_reset = False
    v.set_round_end_delay(87)
    env = BoomerangFuEnv(arena_id="rooms", active_players=2, powerups_enabled=False)
    ends = 0
    for seed in range(12):
        v.reset_all(seeds=[seed], active_players=2, powerups_enabled=False)
        env.reset(seed=seed, options={"arena_id": "rooms", "active_players": 2, "powerups_enabled": False, "round_end_delay_s": 1.45})
        rng = np.random.default_rng(seed)
        a = np.zeros((1, 6, 5), np.float32)
        for t in range(4000):
            if t % 12 == 0:
                a[0, :2, :2] = rng.uniform(-1, 1, (2, 2))
                a[0, :2, 2:] = rng.random((2, 3)) < 0.4
            out = [np.asarray(x) for x in v.step(a, np.zeros((1, 6), np.int32))]
            _, _, term, trunc, _ = env.step({k: a[0, int(k[-1])] for k in env.agents})
            h_done = not env.agents or any(trunc.values())
            done = bool(out[3][0] | out[4][0])
            assert done == h_done, (seed, t, done, h_done, env.agents)
            if done:
                alive = [i for i in range(2) if out[2][0, i]]
                assert int(out[5][0]) == (alive[0] if len(alive) == 1 else -1)
                ends += 1
                break
    assert ends >= 8


def test_early_window_only_skips_dead_time():
    full, early = _run(_env(round_end_early=False), 1500), _run(_env(round_end_early=True), 1500)
    assert len(full) > 20 and len(early) > 20
    off = _env(round_end_delay_s=0.0)
    assert len(_run(off, 400)) >= 1


def test_every_round_starts_on_a_decision():
    """A round that ends on the first tick of a two-tick decision must not let the next one start on the second: rounds
    shifted by a tick were measurably easier for a trained net (.668 vs .640) and never happen in a match."""
    env = _env(16)
    rng, steps, odd = np.random.default_rng(3), np.zeros(16, int), 0
    for _ in range(2500):
        env.step(_acts(rng, 16))
        steps += 1
        for i in env.pop_infos():
            assert steps[i["env"]] == (i["ticks"] + 1) // 2, i
            odd += i["ticks"] % 2
            steps[i["env"]] = 0
    assert odd >= 5, "no round ended mid-decision: the test did not exercise the case"


def test_episode_return_is_that_episodes_reward():
    infos = _run(_env(), 1500)
    assert len(infos) > 20
    got = np.asarray([i["learner_return"] for i, _ in infos])
    want = np.asarray([w for _, w in infos])
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_rollout_worker_matches_a_directly_stepped_env():
    """Obs, rewards, terminals, masks and critic inputs, over enough decisions to include round ends."""
    from allen_bot.parallel_env import ParallelAllenEnv

    kw = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)
    T, par = 260, ParallelAllenEnv(workers=2, num_envs=16, seed=5, **kw)
    try:
        torch.manual_seed(0)
        pol = AllenPolicy(obs_dim=par.obs_dim, critic_priv_dim=par.priv_dim).eval()
        par.setup_rollouts(T)
        ends = 0
        ref = AllenVecEnv(num_envs=8, seed=5, **kw)
        for _ in range(2):
            roll, _t = par.rollout(pol.actor_state_dict())
            ref.shaping_scale = par.shaping_scale
            for t in range(T):
                np.testing.assert_array_equal(roll["obs"][t, :8], ref.learner_obs())
                np.testing.assert_array_equal(roll["priv"][t, :8], ref.privileged_obs())
                _, r, term, _, mask = ref.step(roll["act"][t, :8])
                np.testing.assert_array_equal(roll["rew"][t, :8], r)
                np.testing.assert_array_equal(roll["term"][t, :8], term)
                np.testing.assert_array_equal(roll["mask"][t, :8], mask)
                ends += int(term.sum())
        assert ends >= 3, "no round ended: the interesting part was not covered"
    finally:
        par.close()


@pytest.mark.parametrize("mode", ["own", "small", "actor", "none"])
def test_critic_modes_round_trip_and_never_touch_the_actor(mode):
    torch.manual_seed(0)
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, critic_priv_dim=PRIV_TOTAL_DIM, critic_grid=mode)
    o, pv = torch.rand(8, TOTAL_FEAT_DIM_PATH), torch.rand(8, PRIV_TOTAL_DIM)
    v = p.get_value(o, priv=pv)
    v.sum().backward()
    assert all(q.grad is None for q in p.actor_parameters())
    sd = p.state_dict()
    assert critic_grid_of(sd) == mode
    q = AllenPolicy.from_checkpoint(sd, obs_dim=TOTAL_FEAT_DIM_PATH, critic_priv_dim=PRIV_TOTAL_DIM)
    assert q.critic_grid == mode and torch.equal(q.get_value(o, priv=pv), v)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU only")
def test_apple_gpu_channels_last_gradients_match_cpu():
    import copy
    torch.manual_seed(0)
    cpu = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, critic_priv_dim=PRIV_TOTAL_DIM)
    gpu = copy.deepcopy(cpu).to("mps").to(memory_format=torch.channels_last)
    o, pv = torch.rand(256, TOTAL_FEAT_DIM_PATH), torch.rand(256, PRIV_TOTAL_DIM)
    for net, dev in ((cpu, "cpu"), (gpu, "mps")):
        lg = net.actor_logits(o.to(dev))
        (sum((x ** 2).sum(-1).mean() for x in lg) + (net.get_value(o.to(dev), priv=pv.to(dev)) ** 2).mean()).backward()
    for (n, a), (_, b) in zip(cpu.named_parameters(), gpu.named_parameters()):
        ga, gb = a.grad, b.grad.cpu()
        assert float((ga - gb).norm() / (ga.norm() + 1e-9)) < 1e-3, n


def test_gate_verdict_catches_one_sided_and_length_errors():
    rng = np.random.default_rng(0)

    def side(p0, p1, ticks, n=800):
        return [(float(rng.random() < (p0 if k % 2 == 0 else p1)), 0.0, rng.normal(ticks, 60), 0.0, k % 2, ("a", "b")[(k // 2) % 2]) for k in range(n)]

    ok = lambda t, h: all(v[4] for v in verdict(t, h, 0.07))
    assert ok(side(0.5, 0.4, 250), side(0.5, 0.4, 250))
    assert not ok(side(0.35, 0.35, 250), side(0.55, 0.15, 250)), "same average, wrong on both halves"
    assert not ok(side(0.5, 0.5, 247), side(0.5, 0.5, 307)), "round length"
