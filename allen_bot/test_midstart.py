"""D87: a restored moment is the same game: replaying the same buttons gives the same round, bit for bit."""
import copy

import numpy as np
import pytest
import torch

from allen_bot.env import AllenVecEnv
from allen_bot.policy import AllenPolicy
from allen_bot.snapshot import SnapshotPool, pool_member


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    # the event maps: on many of the other 73 a random player dies within a second or two and there is little to replay
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")


def _env(opp, n=12, seed=5, **kw):
    env = AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2, oob_feats=True,
                      grid_feats=True, path_feats=True, **kw)
    torch.manual_seed(0)
    net = AllenPolicy(obs_dim=env.obs_dim).eval()
    pool = SnapshotPool(copy.deepcopy(net), "cpu", seed=1)
    pool.add_net(net if opp == "net" else pool_member(opp, obs_dim=env.obs_dim, device="cpu"))
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    return env


def _acts(rng, n):
    return np.stack([rng.integers(0, 17, n), rng.integers(0, 2, n), rng.random(n) < 0.1, rng.random(n) < 0.3], -1).astype(np.int64)


@pytest.mark.parametrize("opp", ["mickbot", "juker", "net"])
def test_restored_moment_replays_bit_for_bit(opp):
    from allen_bot.midstart import MidStarts

    n, T0, T = 12, 90, 80
    env = _env(opp, n, mid_starts=1e-9)
    ms: MidStarts = env.mid
    rng = np.random.default_rng(0)
    for _ in range(T0):
        env.step(_acts(rng, n))
    # `snapshot()` belongs right before the feature refresh: catch it there
    got = {}
    orig = env._refresh_features

    def hook(reset_mask=None):
        if "s" not in got:
            got["s"] = ms.snapshot()
        return orig(reset_mask=reset_mask)

    env._refresh_features = hook
    env.step(_acts(rng, n))
    env._refresh_features = orig
    acts, first, first_priv = [_acts(rng, n) for _ in range(T)], env.learner_obs().copy(), env.privileged_obs().copy()
    ref, over = [], ~env.alive[:, 0]  # already dead at the snapshot: that round is as good as over
    for a in acts:
        o, r, term, _, mask = env.step(a)
        over |= term
        ref.append((o.copy(), env.privileged_obs().copy(), r.copy(), term.copy(), mask.copy(), over.copy()))
    # shuffle: env e continues from the moment of env perm[e]; also dirty the state in between
    for _ in range(25):
        env.step(_acts(rng, n))
    perm = rng.permutation(n)
    cuts = [ms._cut(got["s"], int(p)) for p in perm]
    env.ep_ret[:] = 0
    for e in range(n):
        ms.restore(e, cuts[e])
    env._refresh_features(reset_mask=np.zeros(n, bool))
    np.testing.assert_array_equal(env.learner_obs(), first[perm])
    k = 0
    for a, (o, p, r, term, mask, ov) in zip(acts, ref):
        o2, r2, term2, _, mask2 = env.step(a[perm])
        live = ~ov[perm]  # up to the end of that round; the next round is a new one on purpose
        np.testing.assert_array_equal(o2[live], o[perm][live])
        np.testing.assert_allclose(r2[live], r[perm][live], atol=1e-6)
        np.testing.assert_array_equal(mask2[live], mask[perm][live])
        k += int(live.sum())
    assert k > n * T * 0.5, "most rounds ended too early to prove much"


def test_moments_are_collected_and_used():
    env = _env("mickbot", 24, mid_starts=0.7)
    rng = np.random.default_rng(1)
    infos = []
    for _ in range(1600):
        obs, r, *_ = env.step(_acts(rng, 24))
        assert np.isfinite(obs).all() and np.isfinite(r).all()
        infos += env.pop_infos()
    mid = [i for i in infos if i["mid"]]
    full = [i for i in infos if not i["mid"]]
    assert len(mid) > 30 and len(full) > 10
    assert {i["mid"] for i in mid} >= {"death"}
    assert not [i for i in mid if i["start_tick"] <= 0]
    assert not [i for i in full if i["start_tick"] != 0]
    d = [m for m in env.mid.buf["death"]]
    assert all(m["uses"] < 12 and not (m["uses"] >= 4 and m["wins"] in (0, m["uses"])) for m in d)
    assert np.mean([i["ticks"] - i["start_tick"] for i in mid]) < np.mean([i["ticks"] for i in full])


def test_off_by_default_changes_nothing():
    a, b = _env("mickbot", 8), _env("mickbot", 8, mid_starts=1e-12)
    r1, r2 = np.random.default_rng(2), np.random.default_rng(2)
    for _ in range(300):
        x, y = a.step(_acts(r1, 8)), b.step(_acts(r2, 8))
        for u, v in zip(x, y):
            np.testing.assert_array_equal(u, v)


def test_temperature_is_applied_where_asked_and_stays_on_policy():
    """Hot rows are sampled, scored and updated at the same temperature: with unchanged weights the update sees zero KL."""
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.train_ppo import ppo_update

    kw = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True,
              mid_starts=0.9, mid_mix=(1.0, 0.0, 0.0), mid_lag=(0.5, 1.2), mid_temp=2.0)
    T, env = 300, ParallelAllenEnv(workers=2, num_envs=24, seed=5, **kw)
    try:
        torch.manual_seed(0)
        pol = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim).eval()
        with torch.no_grad():
            for h in pol.actor_heads:
                h.weight.mul_(60.0)  # a peaked policy, so a wrong temperature shows
        env.setup_rollouts(T)
        for _ in range(3):
            roll, _t = env.rollout(pol.actor_state_dict())
        hot = roll["temp"] == 2.0
        assert set(np.unique(roll["temp"])) == {1.0, 2.0} and 0.005 < hot.mean() < 0.7, hot.mean()
        f = {k: torch.from_numpy(np.array(roll[k][:T])) for k in ("obs", "priv", "act", "temp", "mask")}
        B = env.num_agents
        flat = lambda x: x.reshape((T * B,) + tuple(x.shape[2:]))
        with torch.no_grad():
            _, lp, _, v = pol.get_action_and_value(flat(f["obs"]), action=flat(f["act"]), priv=flat(f["priv"]), temp=flat(f["temp"]))
        opts = lambda: (torch.optim.SGD(pol.actor_parameters(), lr=0.0), torch.optim.SGD(pol.critic_parameters(), lr=0.0))
        run = lambda t: ppo_update(pol, *opts(), f["obs"], f["act"], lp.reshape(T, B), torch.randn(T, B), v.reshape(T, B), f["mask"],
                                   b_priv=f["priv"], update_epochs=1, critic_extra_epochs=0, b_temp=t)["approx_kl"]
        assert abs(run(f["temp"])) < 1e-6
        assert run(None) > 1e-4, "ignoring the temperature must show up as KL"
    finally:
        env.close()


def test_forced_presses_only_before_a_replayed_death_and_on_policy():
    """D118: a net that never dashes or slashes does so in the marked decisions only, at about the forced chance, and the
    update scores them the same way (unchanged weights: zero KL)."""
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.train_ppo import ppo_update

    kw = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True,
              mid_starts=0.9, mid_mix=(1.0, 0.0, 0.0), mid_lag=(0.5, 1.2), mid_press=0.1)
    T, env = 300, ParallelAllenEnv(workers=2, num_envs=24, seed=5, **kw)
    try:
        torch.manual_seed(0)
        pol = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim).eval()
        with torch.no_grad():
            for k in (2, 3):
                pol.actor_heads[k].bias.copy_(torch.tensor([30.0, -30.0]))
        env.setup_rollouts(T)
        for _ in range(3):
            roll, _t = env.rollout(pol.actor_state_dict())
        f = {k: torch.from_numpy(np.array(roll[k][:T])) for k in ("obs", "priv", "act", "press", "mask")}
        hot, act = roll["press"][:T] > 0, np.array(roll["act"][:T])
        assert set(np.unique(roll["press"])) == {0.0, np.float32(0.1)} and 0.005 < hot.mean() < 0.7, hot.mean()
        assert act[~hot][:, 2:].sum() == 0
        assert 0.05 < act[hot][:, 2:].mean() < 0.15, act[hot][:, 2:].mean()
        B = env.num_agents
        flat = lambda x: x.reshape((T * B,) + tuple(x.shape[2:]))
        with torch.no_grad():
            _, lp, _, v = pol.get_action_and_value(flat(f["obs"]), action=flat(f["act"]), priv=flat(f["priv"]), press=flat(f["press"]))
        opts = lambda: (torch.optim.SGD(pol.actor_parameters(), lr=0.0), torch.optim.SGD(pol.critic_parameters(), lr=0.0))
        run = lambda p: ppo_update(pol, *opts(), f["obs"], f["act"], lp.reshape(T, B), torch.randn(T, B), v.reshape(T, B), f["mask"],
                                   b_priv=f["priv"], update_epochs=1, critic_extra_epochs=0, b_press=p)["approx_kl"]
        assert abs(run(f["press"])) < 1e-6
        assert run(None) > 1e-4, "ignoring the forced presses must show up as KL"
    finally:
        env.close()


def test_death_starts_respect_the_lag_window():
    env = _env("mickbot", 24, mid_starts=0.5, mid_lag=(1.0, 2.0))
    rng = np.random.default_rng(1)
    lags = []
    for _ in range(1200):
        env.step(_acts(rng, 24))
        lags += [m["lag"] for m in env.mid.buf["death"]]
    assert len(lags) > 50 and min(lags) >= 1.0 - 1e-6 and max(lags) <= 2.0 + 0.11
    assert (env.decision_temp() == 1.0).all(), "no temperature unless asked for"


def test_drills_can_be_switched_on_and_off():
    env = _env("mickbot", 24, mid_starts=0.8)
    rng, seen = np.random.default_rng(1), []
    for share in (0.0, 0.8, 0.0):
        env.set_mid_share(share)
        for _ in range(150):  # rounds that started before the switch finish first
            env.step(_acts(rng, 24))
        env.pop_infos()
        started = 0
        for _ in range(500):
            env.step(_acts(rng, 24))
            started += sum(bool(i["mid"]) for i in env.pop_infos())
        seen.append(started)
    assert seen[0] == 0 and seen[1] > 10 and seen[2] <= 2, seen
