"""D134: the scripted fighters play by the rules of the harness and of the training env, and each does what it is named for."""
import numpy as np
import pytest

from allen_bot import fmatrix as M
from allen_bot.fighters import KINDS, NAMES, make


@pytest.fixture(scope="module")
def played():
    out = {}
    for n in NAMES:
        M.F._C.clear()
        out[n] = [M.one((f"fighter:{n}", "mick", k, 77 + 7 * k)) for k in (0, 2, 4, 6, 8, 10)]
    return out


def _rates(rs):
    c = sum(r[3] for r in rs)
    return dict(throws=c[1] * 3600 / c[0], slashes=c[2] * 3600 / c[0], dashes=c[3] * 3600 / c[0])


def test_each_does_its_thing(played):
    r = {n: _rates(v) for n, v in played.items()}
    for n in ("sniper", "gunner", "yoyo"):
        assert r[n]["throws"] > 5, (n, r[n])
    assert r["ambusher"]["throws"] > 1 and r["slammer"]["dashes"] > 12, r
    assert r["slammer"]["throws"] < 1, r["slammer"]


def test_same_seed_same_round():
    for n in NAMES:
        a, b = ([M.F._C.clear(), M.one((f"fighter:{n}", "mick", 4, 91))][1] for _ in range(2))
        assert a[:3] == b[:3] and np.array_equal(a[3], b[3]), n


def test_numbers_can_be_set_and_typos_are_caught():
    assert make("sniper?near=9;far=12").near == 9.0
    with pytest.raises(AssertionError):
        make("sniper?neer=9")
    for k, c in KINDS.items():
        for name, (v, lo, hi) in {**c.BASE, **c.P}.items():
            assert lo <= v <= hi, (k, name)


def test_they_play_in_the_training_env():
    from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import SnapshotPool, pool_member
    env = AllenVecEnv(num_envs=12, learner_seats=1, active_players=2, seed=3, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)
    pool = SnapshotPool(None, "cpu", seed=1)
    for n in NAMES:
        pool.add_net(pool_member(f"fighter:{n}"))
    pool.fixed_weights = [1.0] * len(NAMES)
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(12):
        env._draw_opponents(e)
    env._refresh_features(np.ones(12, bool))
    rng, seen, thrown = np.random.default_rng(0), set(), 0
    was = env.obs[:, 1, 6] > 0.5
    for _ in range(500):
        env.step(np.stack([rng.integers(17, size=12), rng.integers(2, size=12) * 0, rng.integers(2, size=12) * 0, rng.integers(2, size=12) * 0], -1))
        seen |= {b._script_kind for b in env.mick.bots.values()}
        now = env.obs[:, 1, 6] > 0.5
        thrown += int((was & ~now).sum())
        was = now
    assert len(seen) >= 4 and thrown > 5, (seen, thrown)
    with pytest.raises(ValueError):
        pool_member("fighter:nobody")


def test_a_fighter_can_come_first_in_the_pool_of_the_workers():
    """D134: the workers take the pool's first net as their template and took the fighter for a file."""
    import subprocess
    import sys
    import tempfile
    d = tempfile.mkdtemp()
    r = subprocess.run([sys.executable, "-m", "allen_bot.train_ppo", "--total", "1000", "--out", d, "--no-resume", "--path-feats", "--privileged-critic", "--frame-skip", "2",
                        "--snapshot-prob", "1.0", "--pool-ckpts", "fighter:ambusher", "mickbot", "--pool-weights", "1", "1", "--snapshot-every", "1000000000000",
                        "--active-players", "2", "--learner-seats", "1", "--envs", "16", "--workers", "2", "--num-steps", "16", "--minibatch-size", "128",
                        "--update-epochs", "1", "--eval-every-steps", "1000000000"], capture_output=True, text=True, timeout=200)
    assert r.returncode == 0, r.stderr[-1500:]
