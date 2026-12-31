"""D275: dashright.py: what it does with the buttons, in the simulator, in training and in the fast exam; and the fight inputs next to the seat input."""
import numpy as np

from allen_bot.dashright import DashRight


def ticks(rows, on=True):
    d, out = DashRight(1), []
    for r in rows:
        a = np.array([r], np.float32)
        d.apply(a, np.array([on]))
        out.append(a[0].tolist())
    return out


def test_turns_first_then_dashes_once():
    R, U = [1, 0, 0, 0, 0], [0, 1, 0, 0, 0]
    assert ticks([R, [0, 1, 1, 1, 1], R, R]) == [R, [0, 1, 1, 0, 1], [0, 1, 1, 1, 0], R]  # the throw button stays as it was pressed; the slash was in the first tick
    assert ticks([R, [1, .1, 0, 1, 0]])[1][3] == 1 and ticks([R, [0, 0, 0, 1, 0]])[1][3] == 1  # the same way, or no stick: goes at once
    assert [x[3] for x in ticks([R, [0, 1, 0, 1, 0], [0, 1, 0, 1, 0], [0, 1, 0, 1, 0], U])] == [0, 0, 1, 1, 0]  # a button held down is one press
    assert ticks([R, [0, 1, 0, 1, 0]], on=False) == [R, [0, 1, 0, 1, 0]]


def test_rows_and_rounds_do_not_mix():
    d = DashRight(2, 2)
    a = np.zeros((2, 2, 5), np.float32)
    a[0, 1], a[1, 0] = [0, 1, 0, 1, 0], [0, 1, 0, 1, 0]
    d.apply(a, np.array([[False, True], [True, False]]))
    assert not a[..., 3].any() and d.waits[0, 1] and d.waits[1, 0]
    d.reset(0)  # a new round of match 0: nothing waits there
    a[:] = 0
    d.apply(a, np.ones((2, 2), bool))
    assert a[1, 0].tolist() == [0, 1, 0, 1, 0] and not a[0].any()


def env_of(right, opp="juker", **kw):
    from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import SnapshotPool, pool_member
    env = AllenVecEnv(num_envs=16, learner_seats=1, active_players=2, seed=3, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True,
                      true_inputs=True, dash_right=right, **kw)
    env.pool, env.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.0
    env.pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device="cpu"))
    for e in range(16):
        env._draw_opponents(e)
    env._refresh_features(np.ones(16, bool))
    return env


def test_in_training_every_dash_goes_where_the_stick_was():
    """Dashes of a scripted enemy, by the buttons that reach the simulator: with the repair none is pressed with a new direction, without it many are."""
    share = {}
    for right in (False, True):
        env, rng, last, was, n, off = env_of(right), np.random.default_rng(0), np.zeros((16, 2)), np.zeros(16, bool), 0, 0
        real = env._buttons

        def spy(a5, wh, held):
            nonlocal last, was, n, off
            out = real(a5, wh, held)
            a = out[0][:, 1]
            press = (a[:, 3] > .5) & ~was & (np.hypot(a[:, 0], a[:, 1]) > .1)
            cos = (a[:, :2] * last).sum(1) / np.maximum(np.hypot(*a[:, :2].T) * np.hypot(*last.T), 1e-6)
            n += press.sum(); off += (press & (cos < .96)).sum()
            last, was = a[:, :2].copy(), a[:, 3] > .5
            return out
        env._buttons = spy
        for _ in range(900):
            env.step(np.column_stack([rng.integers(16, 53, 16), *[np.zeros(16, int)] * 3]))
            env.pop_infos()
        share[right] = off / max(n, 1)
        assert n > 30
    assert share[False] > .15 and share[True] < .03, share


def test_fight_inputs_with_the_seat_input():
    """The stun and "can he slash" inputs come last, from the clocks as the game runs them: true against the simulator's own, the same with the Rust inputs as with numpy, and nothing else changes."""
    from allen_bot.features import FIGHT_AT, KILL_AT, OPP_BASE_W, OPP_ENG_W, OPP_FEAT_DIM, OPP_SLICE_START, SEAT_AT
    on = dict(seat_input=True, dash_clock=True, map_truth=True, push_input=True, edge_input=True)
    a, b, c = env_of(False, **on), env_of(False, **on, fight_inputs=True), env_of(False, **on, fight_inputs=True)
    assert b.fe.fight_late and not b.fe.fight
    c.fe.fast = None
    F0 = OPP_SLICE_START + FIGHT_AT
    mine = [KILL_AT, *range(F0, F0 + 4)] + [OPP_SLICE_START + k * OPP_FEAT_DIM + FIGHT_AT + j for k in range(1, 5) for j in range(4)]
    rest = np.setdiff1d(np.arange(a.obs_dim), mine)
    rng, seen, stuns = np.random.default_rng(1), 0, 0
    for _ in range(800):
        act = np.column_stack([rng.integers(0, 50, 16), *[np.zeros(16, int)] * 3])
        for e in (a, b, c):
            e.step(act)
            e.pop_infos()
        x, y, z = (np.array(e.learner_obs()) for e in (a, b, c))
        assert np.array_equal(x[:, rest], y[:, rest])
        assert np.allclose(y[:, mine], z[:, mine], atol=1e-5)
        o = b.obs[:, 0]
        live = b.alive[:, 0] & (o[:, 18] > .5)
        clock = y[:, OPP_SLICE_START + OPP_BASE_W + OPP_ENG_W + 1]
        can = (clock * .8 <= .05) & (o[:, 22] < .5) & (o[:, 26] < .5) & (o[:, 27] < .5)
        assert ((y[:, F0 + 1] > .5) <= can)[live].all()
        stunned = live & (o[:, 26] > .5)
        seen += live.sum(); stuns += stunned.sum()
        assert (y[live & ~stunned, F0] == 0).all() and np.abs(y[live, SEAT_AT]).min(initial=1) == 1
    assert seen > 2000 and stuns > 50
