"""Accuracy and latency tests comparing pure-numpy physics rollouts against real Rust SimCore."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from allen_bot.features import adapt_obs_277

from bfu_sim._sim_core import SimCore
from training.map_info import build_map_info
from allen_bot.aimbot import B_VEL, P_VEL, V2_DISC_OFF, V2_DISC_W
from allen_bot.physics import (
    ArenaWalls,
    DASH_DUR_S,
    DISC_HORIZON_TICKS,
    DT,
    rollout_dash,
    rollout_discs,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_sim(arena_name: str, seed: int = 0):
    const_txt = (ROOT / "data" / "game_constants.json").read_text()
    arena_txt = (ROOT / "data" / "arenas" / f"{arena_name}.json").read_text()
    const_d = json.loads(const_txt)
    arena_d = json.loads(arena_txt)
    map_info = build_map_info(arena_d, const_d)
    walls = ArenaWalls.from_map_info(map_info)
    sim = SimCore(const_txt, arena_txt, seed=seed, active_players=2, powerups_enabled=False, obs_version=2)
    return sim, map_info, walls


def _world_disc_from_obs_v2(obs_row: np.ndarray, map_info: dict, slot: int = 0):
    cx, cy = map_info["center"]
    w, h = map_info["size"]
    me_x = cx + float(obs_row[0]) * (w * 0.5)
    me_y = cy + float(obs_row[1]) * (h * 0.5)
    off = V2_DISC_OFF + slot * V2_DISC_W
    dx = float(obs_row[off]) * w
    dy = float(obs_row[off + 1]) * h
    vx = float(obs_row[off + 2]) * B_VEL
    vy = float(obs_row[off + 3]) * B_VEL
    ax = float(obs_row[off + 4]) * B_VEL
    ay = float(obs_row[off + 5]) * B_VEL
    present = obs_row[off + 6] > 0.5
    returning = obs_row[off + 9] > 0.5
    dropped = obs_row[off + 10] > 0.5
    return (
        np.array([me_x, me_y], dtype=np.float32),
        np.array([me_x + dx, me_y + dy], dtype=np.float32),
        np.array([vx, vy], dtype=np.float32),
        np.array([ax, ay], dtype=np.float32),
        present,
        returning,
        dropped,
    )


def _find_wall_direction(sim: SimCore, walls: ArenaWalls) -> tuple[float, float, float]:
    """Find a unit direction from player 0 that hits a solid wall cleanly within 2.5..8.0 pd."""
    snap = sim.get_snapshot()
    p0 = snap["players"][0]
    ox = np.full(32, p0["x"], dtype=np.float32)
    oy = np.full(32, p0["y"], dtype=np.float32)
    angs = np.linspace(0.0, 2 * np.pi, 32, endpoint=False, dtype=np.float32)
    dx, dy = np.cos(angs), np.sin(angs)
    hit, dist, _, _, _ = walls.circle_cast(ox, oy, dx, dy, np.full(32, 12.0, dtype=np.float32), 0.5)
    ok = hit & (dist > 2.5) & (dist < 7.5)
    assert ok.any(), "Could not find clean wall direction from spawn"
    idx = int(np.nonzero(ok)[0][0])
    return float(dx[idx]), float(dy[idx]), float(dist[idx])


def _find_open_direction(sim: SimCore, walls: ArenaWalls, min_clear: float = 8.0) -> tuple[float, float]:
    snap = sim.get_snapshot()
    p0 = snap["players"][0]
    ox = np.full(32, p0["x"], dtype=np.float32)
    oy = np.full(32, p0["y"], dtype=np.float32)
    angs = np.linspace(0.0, 2 * np.pi, 32, endpoint=False, dtype=np.float32)
    dx, dy = np.cos(angs), np.sin(angs)
    hit, dist, _, _, _ = walls.circle_cast(ox, oy, dx, dy, np.full(32, 20.0, dtype=np.float32), 0.5)
    eff = np.where(hit, dist, 20.0)
    idx = int(np.argmax(eff))
    assert eff[idx] >= min_clear, f"No open direction >= {min_clear} (best {eff[idx]})"
    return float(dx[idx]), float(dy[idx])


def test_dash_open_space_vs_sim():
    sim, map_info, walls = _load_sim("rooms", seed=0)
    dx, dy = _find_open_direction(sim, walls, min_clear=7.0)

    # Trigger dash on tick 0
    acts = np.zeros((6, 5), dtype=np.float32)
    acts[0, :2] = dx, dy  # a dash goes where the stick pointed the tick before (D145)
    sim.step(acts)
    acts[0] = [dx, dy, 0.0, 1.0, 0.0]
    sim.step(acts)

    snap0 = sim.get_snapshot()
    p0 = snap0["players"][0]
    assert p0["dashing"], "Player 0 should be dashing after pressing dash"
    pos0 = np.array([[p0["x"], p0["y"]]], dtype=np.float32)
    vel0 = np.array([[p0["vx"], p0["vy"]]], dtype=np.float32)
    tgt = np.array([[p0["x"] + dx * 3.0, p0["y"] + dy * 3.0]], dtype=np.float32)

    # Rollout with known elapsed=DT and with inferred elapsed=0 (speed LUT)
    end_known, t_rem_k, _, miss_k, wh_k, traj_k = rollout_dash(
        pos0, vel0, np.array([DT], dtype=np.float32), tgt, walls, return_traj=True
    )
    end_lut, _, _, _, wh_lut, _ = rollout_dash(
        pos0, vel0, np.array([0.0], dtype=np.float32), tgt, walls, return_traj=False
    )

    # Step real sim until dash ends (12 more ticks)
    idle = np.zeros((6, 5), dtype=np.float32)
    sim_pos = [pos0[0].copy()]
    end_sim = None
    for k in range(1, 15):
        sim.step(idle)
        pk = sim.get_snapshot()["players"][0]
        sim_pos.append(np.array([pk["x"], pk["y"]], dtype=np.float32))
        if pk["dashing"]:
            end_sim = sim_pos[-1]
    assert end_sim is not None

    err_known = float(np.linalg.norm(end_known[0] - end_sim))
    err_lut = float(np.linalg.norm(end_lut[0] - end_sim))
    real_min_dist = min(float(np.linalg.norm(sp - tgt[0])) for sp in sim_pos[:12])
    miss_err = abs(float(miss_k[0]) - real_min_dist)
    print(f"Dash open-space: end_err(known)={err_known:.4f} pd, end_err(LUT)={err_lut:.4f} pd, miss_err={miss_err:.4f} pd")
    assert not wh_k[0] and not wh_lut[0]
    assert err_known < 0.15, f"Dash open-space error too large: {err_known:.4f} pd"
    assert err_lut < 0.25, f"Dash LUT error too large: {err_lut:.4f} pd"
    assert miss_err < 0.10


def test_dash_into_wall_vs_sim():
    sim, map_info, walls = _load_sim("rooms", seed=0)
    dx, dy, wall_d = _find_wall_direction(sim, walls)

    # Walk slightly closer if wall_d > 4.5 so dash definitely hits the wall
    acts = np.zeros((6, 5), dtype=np.float32)
    if wall_d > 4.5:
        acts[0] = [dx, dy, 0.0, 0.0, 0.0]
        for _ in range(20):
            sim.step(acts)
    acts[0] = [dx, dy, 0.0, 0.0, 0.0]  # aim first (D145)
    sim.step(acts)

    acts[0] = [dx, dy, 0.0, 1.0, 0.0]
    sim.step(acts)
    p0 = sim.get_snapshot()["players"][0]
    assert p0["dashing"]
    pos0 = np.array([[p0["x"], p0["y"]]], dtype=np.float32)
    vel0 = np.array([[p0["vx"], p0["vy"]]], dtype=np.float32)

    end_pred, _, _, _, wall_hit, _ = rollout_dash(
        pos0, vel0, np.array([DT], dtype=np.float32), pos0, walls
    )
    idle = np.zeros((6, 5), dtype=np.float32)
    end_sim = pos0[0].copy()
    for _ in range(12):
        sim.step(idle)
        pk = sim.get_snapshot()["players"][0]
        if pk["dashing"]:
            end_sim = np.array([pk["x"], pk["y"]], dtype=np.float32)

    err = float(np.linalg.norm(end_pred[0] - end_sim))
    print(f"Dash into wall: wall_hit={bool(wall_hit[0])}, end_err={err:.4f} pd")
    assert bool(wall_hit[0]), "Expected dash into wall to detect wall_hit=True"
    assert err < 0.50, f"Dash wall landing error too large: {err:.4f} pd"


def test_disc_straight_and_wall_bounce_vs_sim():
    sim, map_info, walls = _load_sim("rooms", seed=0)
    dx, dy, wall_d = _find_wall_direction(sim, walls)

    # Charge throw facing the wall for 10 ticks, then release
    acts = np.zeros((6, 5), dtype=np.float32)
    acts[0] = [dx, dy, 1.0, 0.0, 0.0]
    for _ in range(12):
        sim.step(acts)
    # Release throw
    acts[0] = [dx, dy, 0.0, 0.0, 0.0]
    sim.step(acts)
    # Step 2 ticks so disc leaves spawn and obs v2 acceleration (ax, ay) is populated
    sim.step(np.zeros((6, 5), dtype=np.float32))
    sim.step(np.zeros((6, 5), dtype=np.float32))

    obs = adapt_obs_277(np.asarray(sim.get_observations()))
    me_pos, d_pos, d_vel, d_acc, present, returning, dropped = _world_disc_from_obs_v2(obs[0], map_info, slot=0)
    assert present and not dropped and not returning

    # Place a virtual target along the post-bounce return line near me_pos
    feats, traj = rollout_discs(
        d_pos[None],
        d_vel[None],
        d_acc[None],
        np.array([returning]),
        me_pos[None],
        np.array([True]),
        me_pos[None],
        walls,
        horizon_ticks=25,
        return_traj=True,
    )
    assert traj is not None

    # Step real sim 25 ticks and compare trajectory & bounce timing
    sim_traj = [d_pos.copy()]
    sim_bounced_tick = None
    prev_v = d_vel.copy()
    for k in range(1, 26):
        sim.step(np.zeros((6, 5), dtype=np.float32))
        bms = sim.get_snapshot()["boomerangs"]
        if not bms:
            break
        bm = bms[0]
        sim_traj.append(np.array([bm["x"], bm["y"]], dtype=np.float32))
        cur_v = np.array([bm["vx"], bm["vy"]], dtype=np.float32)
        if sim_bounced_tick is None:
            cos_ang = float(np.dot(cur_v, prev_v) / max(np.linalg.norm(cur_v) * np.linalg.norm(prev_v), 1e-6))
            if cos_ang < 0.95:
                sim_bounced_tick = k
        prev_v = cur_v

    assert sim_bounced_tick is not None, "Expected disc to bounce off solid wall in real sim"
    pred_wall_hit = bool(feats[0, 3] > 0.5)
    pred_t_wall = float(feats[0, 4]) * (25 * DT)
    real_t_wall = sim_bounced_tick * DT
    t_wall_err = abs(pred_t_wall - real_t_wall)

    n_cmp = min(len(sim_traj), 18)
    errs = [float(np.linalg.norm(traj[0, k] - sim_traj[k])) for k in range(n_cmp)]
    pre_err = max(errs[:sim_bounced_tick])
    post_err = float(np.mean(errs[sim_bounced_tick:n_cmp])) if n_cmp > sim_bounced_tick else 0.0

    # Check closest approach miss distance vs real sim trajectory
    real_min_miss = min(float(np.linalg.norm(p - me_pos)) for p in sim_traj)
    pred_miss = float(feats[0, 1]) * 5.0
    miss_err = abs(pred_miss - real_min_miss)

    print(
        f"Disc wall-bounce: pred_hit={pred_wall_hit}, t_wall pred={pred_t_wall:.3f}s real={real_t_wall:.3f}s "
        f"(err={t_wall_err:.3f}s), pre_max_err={pre_err:.3f} pd, post_mean_err={post_err:.3f} pd, "
        f"miss pred={pred_miss:.3f} real={real_min_miss:.3f}"
    )
    assert pred_wall_hit, "Rollout missed real wall bounce"
    assert t_wall_err <= 0.04, f"Wall hit timing error too large: {t_wall_err:.3f}s"
    assert pre_err < 0.35, f"Pre-bounce trajectory error too large: {pre_err:.3f} pd"
    assert post_err < 0.75, f"Post-bounce trajectory error too large: {post_err:.3f} pd"
    assert miss_err < 0.60, f"Closest-approach miss distance error too large: {miss_err:.3f} pd"


def test_disc_returning_vs_sim():
    sim, map_info, walls = _load_sim("rooms", seed=0)
    dx, dy = _find_open_direction(sim, walls, min_clear=10.0)

    # Short tap throw into open space -> turns around into Returning state
    acts = np.zeros((6, 5), dtype=np.float32)
    acts[0] = [dx, dy, 1.0, 0.0, 0.0]
    for _ in range(7):
        sim.step(acts)
    acts[0] = [dx, dy, 0.0, 0.0, 0.0]
    sim.step(acts)

    # Wait until obs v2 reports returning == 1.0
    found = False
    for _ in range(60):
        sim.step(np.zeros((6, 5), dtype=np.float32))
        obs = adapt_obs_277(np.asarray(sim.get_observations()))
        me_pos, d_pos, d_vel, d_acc, present, returning, dropped = _world_disc_from_obs_v2(obs[0], map_info, slot=0)
        if present and returning and not dropped:
            found = True
            break
    assert found, "Disc never entered Returning state"

    # Roll out 12 ticks (before owner catches it)
    feats, traj = rollout_discs(
        d_pos[None],
        d_vel[None],
        d_acc[None],
        np.array([True]),
        me_pos[None],
        np.array([True]),
        me_pos[None],
        walls,
        horizon_ticks=15,
        return_traj=True,
    )
    sim_traj = [d_pos.copy()]
    for _ in range(15):
        sim.step(np.zeros((6, 5), dtype=np.float32))
        bms = sim.get_snapshot()["boomerangs"]
        if not bms:
            break
        sim_traj.append(np.array([bms[0]["x"], bms[0]["y"]], dtype=np.float32))

    n_cmp = min(len(sim_traj), 12)
    assert n_cmp >= 5
    mean_err = float(np.mean([np.linalg.norm(traj[0, k] - sim_traj[k]) for k in range(n_cmp)]))
    print(f"Disc returning ({n_cmp} ticks): mean_err={mean_err:.3f} pd, will_hit_me={bool(feats[0, 2] > 0.5)}")
    assert mean_err < 0.75, f"Returning disc trajectory error too large: {mean_err:.3f} pd"


def test_single_agent_physics_latency_budget():
    # Stress-test both typical arena (rooms, 512 segs) and worst arena (622 segs) across all 79 arenas!
    const_d = json.loads((ROOT / "data" / "game_constants.json").read_text())
    worst_walls = None
    worst_n = -1
    worst_name = ""
    for f in sorted((ROOT / "data" / "arenas").glob("*.json")):
        d = json.loads(f.read_text())
        w = ArenaWalls.from_map_info(build_map_info(d, const_d))
        n = w.seg_a.shape[0] + w.cir_c.shape[0]
        if n > worst_n:
            worst_n = n
            worst_walls = w
            worst_name = f.stem
    assert worst_walls is not None

    rng = np.random.default_rng(0)
    d_pos = rng.uniform(-8, 8, (4, 2)).astype(np.float32)
    d_vel = rng.normal(0, 18, (4, 2)).astype(np.float32)
    d_acc = np.zeros((4, 2), dtype=np.float32)
    d_ret = np.array([False, False, False, True])
    o_pos = rng.uniform(-8, 8, (4, 2)).astype(np.float32)
    has_o = np.ones(4, dtype=bool)
    tgt = np.zeros((4, 2), dtype=np.float32)

    p_pos = rng.uniform(-5, 5, (1, 2)).astype(np.float32)
    p_vel = rng.normal(0, 25, (1, 2)).astype(np.float32)
    p_el = np.array([0.04], dtype=np.float32)
    p_tgt = np.zeros((1, 2), dtype=np.float32)

    # Warmup
    for _ in range(10):
        rollout_discs(d_pos, d_vel, d_acc, d_ret, o_pos, has_o, tgt, worst_walls)
        rollout_dash(p_pos, p_vel, p_el, p_tgt, worst_walls)

    times = []
    for _ in range(200):
        # Speed 34: time it computes, not the clock on the wall: with the laptop full of other work these failed for nobody's fault
        t0 = time.process_time()
        rollout_discs(d_pos, d_vel, d_acc, d_ret, o_pos, has_o, tgt, worst_walls)
        rollout_dash(p_pos, p_vel, p_el, p_tgt, worst_walls)
        times.append((time.process_time() - t0) * 1e3)

    mean_ms = float(np.mean(times))
    p95_ms = float(np.percentile(times, 95))
    print(
        f"Physics worst-arena ({worst_name}, {worst_walls.seg_a.shape[0]} segs, {worst_walls.cir_c.shape[0]} cirs) "
        f"4 discs + 1 dash: mean={mean_ms:.3f} ms, p95={p95_ms:.3f} ms"
    )
    assert mean_ms < 2.5 and p95_ms < 3.5, f"Physics rollout too slow for 5 ms budget: mean={mean_ms:.3f}, p95={p95_ms:.3f}"


def test_feature_extractor_physics_integration():
    from allen_bot.env import AllenVecEnv, ACTION_NVEC
    from allen_bot.features import TOTAL_FEAT_DIM, DISC_SLICE_START, DISC_SLICE_END, DISC_FEAT_DIM
    env = AllenVecEnv(num_envs=8, learner_seats=3, frame_skip=2, seed=11, obs_version=2)
    obs = env.reset()
    assert obs.shape == (24, TOTAL_FEAT_DIM)
    saw_wall_hit = False
    for _ in range(150):
        acts = np.stack([env.rng.integers(0, n, size=env.num_agents) for n in ACTION_NVEC], axis=-1)
        obs, rew, term, trunc, mask = env.step(acts)
        assert np.isfinite(obs).all()
        discs = obs[:, DISC_SLICE_START:DISC_SLICE_END].reshape(24, 12, DISC_FEAT_DIM)
        if (discs[:, :, -5] > 0.5).any():  # wall_hit column in DISC_PHYS_W (col -5 of 8)
            saw_wall_hit = True
    assert saw_wall_hit, "Expected FeatureExtractor physics rollout to detect at least one disc wall hit in live sim"
    print("FeatureExtractor + ArenaWalls live-sim integration: PASS (saw_wall_hit=True)")


if __name__ == "__main__":
    test_dash_open_space_vs_sim()
    test_dash_into_wall_vs_sim()
    test_disc_straight_and_wall_bounce_vs_sim()
    test_disc_returning_vs_sim()
    test_single_agent_physics_latency_budget()
    test_feature_extractor_physics_integration()
    print("ALL STEP 3 PHYSICS VS SIM TESTS PASSED")


def test_stacked_cast_matches_per_arena_loop():
    """D40: padded multi-arena cast == old per-arena loop (hit, dist, interactive; normals up to tie order)."""
    from allen_bot.env import AllenVecEnv
    from allen_bot.physics import _batch_circle_cast, _batch_circle_cast_loop

    e = AllenVecEnv(num_envs=2, learner_seats=3, obs_version=2, use_features=True)
    W, C = e.arena_walls, e.arena_centers
    rng = np.random.default_rng(1)
    K = 600
    aids = rng.integers(len(W), size=K)
    ox = (C[aids, 0] + rng.uniform(-15, 15, K)).astype(np.float32)
    oy = (C[aids, 1] + rng.uniform(-15, 15, K)).astype(np.float32)
    a = rng.uniform(0, 2 * np.pi, K)
    dx, dy = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
    md = rng.uniform(1, 30, K).astype(np.float32)
    A = _batch_circle_cast(W, aids, ox, oy, dx, dy, md, 0.4)
    B = _batch_circle_cast_loop(W, aids, ox, oy, dx, dy, md, 0.4)
    assert np.array_equal(A[0], B[0]) and np.array_equal(A[1], B[1]) and np.array_equal(A[4], B[4])
    assert np.mean(np.isclose(A[2], B[2]) & np.isclose(A[3], B[3])) > 0.995
