"""Tests for the powerups_enabled setting on SimCore and BoomerangFuEnv."""

from __future__ import annotations

import numpy as np

from bfu_sim._sim_core import SimCore
from bfu_sim.env import BoomerangFuEnv


def _zero_actions() -> np.ndarray:
    return np.zeros((6, 5), dtype=np.float32)


def test_default_powerups_enabled_spawns_books() -> None:
    env = BoomerangFuEnv(arena_id="rooms", active_players=2)
    assert env.powerups_enabled is True
    assert env.sim.powerups_enabled is True

    env.reset(seed=7)
    zero = {a: np.zeros(5, dtype=np.float32) for a in env.agents}
    saw_book = False
    # A spawn attempt can fail (20 random points, LevelManager.FindSuitablePowerupSpawnPoint; about
    # 8% of attempts on rooms with two players); the next one comes 8-12 s later, up to 7 a round.
    for _ in range(4000):
        env.step(zero)
        if env.sim.debug_count_books() > 0:
            saw_book = True
            break
    assert saw_book, "Default powerups_enabled=True should spawn powerup books"
    assert len(env.get_snapshot()["powerups"]) > 0


def test_powerups_disabled_spawns_zero_books_and_persists_across_reset() -> None:
    env = BoomerangFuEnv(arena_id="rooms", active_players=2, powerups_enabled=False)
    assert env.powerups_enabled is False
    assert env.sim.powerups_enabled is False

    obs, _ = env.reset(seed=42)
    assert env.powerups_enabled is False
    assert env.sim.powerups_enabled is False
    assert env.sim.debug_count_books() == 0

    zero = {a: np.zeros(5, dtype=np.float32) for a in env.agents}
    # Step 600 ticks (10s @ 60Hz), well past book_initial_spawn_delay_s (2.112s) + book_spawn_interval_s (3.2s)
    for _ in range(600):
        obs, _, _, _, _ = env.step(zero)
        assert env.sim.debug_count_books() == 0
        assert env.get_snapshot()["powerups"] == []
        for a, vec in obs.items():
            assert np.all(vec[134:146] == 0.0), f"Expected zero book obs for {a} when powerups disabled"

    # Must persist across reset()
    env.reset(seed=99)
    assert env.powerups_enabled is False
    assert env.sim.powerups_enabled is False
    for _ in range(400):
        env.step(zero)
        assert env.sim.debug_count_books() == 0

    # Must also persist when switching arenas via reset(options={"arena_id": ...})
    env.reset(seed=101, options={"arena_id": "temple"})
    assert env.arena_id == "temple"
    assert env.powerups_enabled is False
    assert env.sim.powerups_enabled is False
    for _ in range(400):
        env.step(zero)
        assert env.sim.debug_count_books() == 0


def test_toggle_powerups_clears_books_and_resumes_spawning() -> None:
    env = BoomerangFuEnv(arena_id="rooms", active_players=2, powerups_enabled=True)
    env.reset(seed=11)
    sim = env.sim
    act = _zero_actions()

    # Wait for at least one book to spawn
    for _ in range(300):
        sim.step(act)
        if sim.debug_count_books() > 0:
            break
    assert sim.debug_count_books() > 0

    # Disabling via set_powerups_enabled(False) clears existing books immediately
    env.set_powerups_enabled(False)
    assert env.powerups_enabled is False
    assert sim.powerups_enabled is False
    assert sim.debug_count_books() == 0
    assert sim.get_snapshot()["powerups"] == []

    # Further stepping spawns zero books
    for _ in range(500):
        sim.step(act)
        assert sim.debug_count_books() == 0

    # Re-enabling via set_powerups_enabled(True) resumes spawning
    env.set_powerups_enabled(True)
    assert env.powerups_enabled is True
    assert sim.powerups_enabled is True
    saw_book_again = False
    for _ in range(400):
        sim.step(act)
        if sim.debug_count_books() > 0:
            saw_book_again = True
            break
    assert saw_book_again, "Re-enabling powerups should resume spawning books"


def test_simcore_direct_api_and_debug_grant_compat() -> None:
    env = BoomerangFuEnv(arena_id="rooms", active_players=2)
    sim = SimCore(
        env._constants_json,
        env._arenas_json["rooms"],
        seed=5,
        active_players=2,
        powerups_enabled=False,
    )
    assert sim.powerups_enabled is False

    act = _zero_actions()
    for _ in range(400):
        sim.step(act)
        assert sim.debug_count_books() == 0

    # debug_grant_powerup still works for targeted parity tests
    assert sim.debug_grant_powerup(0, "shield") is True
    assert sim.get_snapshot()["players"][0]["shield"] is True

    # Reset preserves powerups_enabled unless overridden
    sim.reset(12)
    assert sim.powerups_enabled is False
    assert sim.debug_count_books() == 0

    # Reset can explicitly re-enable powerups
    sim.reset(13, powerups_enabled=True)
    assert sim.powerups_enabled is True
    saw_book = False
    for _ in range(300):
        sim.step(act)
        if sim.debug_count_books() > 0:
            saw_book = True
            break
    assert saw_book

    # Property setter on SimCore also clears books
    sim.powerups_enabled = False
    assert sim.powerups_enabled is False
    assert sim.debug_count_books() == 0
