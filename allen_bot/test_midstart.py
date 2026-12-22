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
