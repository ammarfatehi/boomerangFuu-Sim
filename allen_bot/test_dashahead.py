"""D175: where a dash would end, asked before it starts, against the simulator."""
import numpy as np
import pytest

from allen_bot.dashahead import FAR, TURN, quick, water_behind
from allen_bot.livemap import LiveMap
from allen_bot.recall import DASH_W, REC_W, split_rec


def _sim(arena):
    """a fresh one for every dash: whoever fell or still dashes would spoil the next"""
    import bfu_sim.env as B
    d = B._resolve_default_data_dir(); const, _ = B._load_constants_cached(d / "game_constants.json"); s = B.SimCore(const, B._load_arenas_cached(d / "arenas")[0][arena], 1, 2, False, False, obs_version=2); s.reset(1)
    for _ in range(200): s.step(np.zeros((6, 5), np.float32))
    return s


def _map(arena, M):
    from bfu_sim.env import BoomerangFuEnv
    e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False); e.reset(seed=1); mi = e.get_map_info(); lm = LiveMap([mi], M)
    mw = np.array([[(w["cx"], w["cy"]) for w in (mi["solid_walls"][int(m["wall_index"])] for m in mi.get("moving_walls", []))] or [(0, 0)]] * M, np.float32)
    lm.sync(np.zeros(M, int), mw, np.zeros((M, lm.n_pr))); return lm, mi


def _dash(s, at, ang, far, ticks=16):
    """turn one tick, dash the next (as the menu does) -> (how far along each axis, still standing half a second later)"""
    z = np.zeros((6, 5), np.float32); s.debug_set_player_kinematics(1, float(far[0]), float(far[1]), 0.0, 0.0, 0.0, 1); s.debug_set_player_kinematics(0, at[0], at[1], 0.0, 0.0, 0.0, 1); s.set_player_state(0, {"slash_cd": 0.0, "dash_cd": 0.0}); s.step(z)
    u = np.cos(ang), np.sin(ang); z[0, :2] = u; s.step(z); z[0, 3] = 1; s.step(z); z[0, 3] = 0
    for _ in range(ticks - 2): s.step(z)
    p = s.get_player_state(0); return np.array([p["x"], p["y"]]), bool(p.get("falling", p.get("is_falling", False)))


@pytest.mark.parametrize("arena", ["rooms", "enclosed", "temple"])
def test_where_a_dash_ends(arena):
    lm, mi = _map(arena, 64); g = np.random.default_rng(3); from allen_bot.nav import NavTable; n = NavTable.build([mi]); cells = n.origins[0] + np.argwhere(n.grids[0]) + 0.5
    at = cells[g.choice(len(cells), 64, replace=False)].astype(np.float32); toward = g.random(64) * 2 * np.pi; foe = at + 9 * np.stack([np.cos(toward), np.sin(toward)], -1).astype(np.float32)
    out, end = quick(lm, np.arange(64), at, foe, np.ones(64, bool)); assert out.shape == (64, DASH_W) and np.isfinite(out).all() and out[:, :40:5].max() <= 1.02
    err = np.array([np.hypot(*(_dash(_sim(arena), at[i], toward[i] + TURN[k], cells[np.hypot(*(cells - at[i]).T).argmax()])[0] - end[i, k])) for i in range(64) for k in range(8)])
    print(arena, f"within 1: {(err < 1).mean():.2f}, median {np.median(err):.2f}"); assert (err < 1).mean() > 0.85


def test_the_pool():
    """Rooms: a dash from the edge crosses the pool (y -2.1 .. 2.1), one from further back stops at the shore, and nobody is told he is dry who is not."""
    lm, _ = _map("rooms", 2); x = lambda y: quick(lm, np.array([0]), np.array([[-9.0, y]], np.float32), np.array([[-9.0, y - 20]], np.float32), np.ones(1, bool)); f, e = x(2.8); assert e[0, 0, 1] < -2 and f[0, 1] == 0 and f[0, 4] == 0
    q = lambda px: quick(lm, np.array([0]), np.array([[px, 0.0]], np.float32), np.array([[px - 9, 0.0]], np.float32), np.ones(1, bool)); f, e = q(-1.8); p, _ = _dash(_sim("rooms"), (-1.8, 0.0), np.pi, (12.0, -12.0)); print(e[0, 0], p); assert f[0, 1] == 1 and f[0, 4] == 0 and np.hypot(*(p - e[0, 0])) < 0.6
    w = water_behind(lm, np.array([0, 0]), np.array([[-9.0, 3.0], [-9.0, 4.8]], np.float32), np.array([[-9.0, 4.8], [-9.0, 3.0]], np.float32)  # a wall at y 5
                    ); assert w[0, 0] < 0.9 and w[0, 1] == 1 and w[1, 0] == 1 and w[1, 1] < 0.9


def test_a_row_does_not_depend_on_the_others():
    lm, _ = _map("rooms", 40); g = np.random.default_rng(1); a, b = (g.uniform(-13, 13, (2, 40, 2))).astype(np.float32); r = np.arange(40); full = quick(lm, r, a, b, np.ones(40, bool))[0]
    for i in range(0, 40, 7): assert np.allclose(full[i], quick(lm, r[i:i + 1], a[i:i + 1], b[i:i + 1], np.ones(1, bool))[0][0], atol=1e-5)


def test_widths():
    from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
    from allen_bot.memory import split_memory
    for x in (P + REC_W, P + REC_W + DASH_W): assert split_rec(split_memory(x)[0]) == (P, True)
    assert abs(FAR - 5.7) < 0.3
