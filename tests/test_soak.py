"""Phase 2 exit gate: 1,000-match headless 6-player bot soak test."""

from __future__ import annotations

import time

import numpy as np

from bfu_sim.bots import BoomerangSpammerBot, ChaserBot, RandomBot
from bfu_sim.env import BoomerangFuEnv


def test_1000_match_soak() -> None:
    """Run 1,000 headless 6-player bot matches across all arenas with strict invariant checks."""
    num_matches = 1000
    env = BoomerangFuEnv(arena_id="bamboo_courtyard", record_replay=False)
    arenas = env.list_arenas()
    assert len(arenas) >= 3

    durations_s: list[float] = []
    total_ticks = 0
    total_kills = 0
    total_parries = 0
    total_pickups = 0
    wins_with_survivor = 0

    t0 = time.perf_counter()
    for match_idx in range(num_matches):
        aid = arenas[match_idx % len(arenas)]
        obs, _ = env.reset(seed=10_000 + match_idx, options={"arena_id": aid})
        bots = {
            "player_0": RandomBot(seed=match_idx * 6 + 0),
            "player_1": RandomBot(seed=match_idx * 6 + 1),
            "player_2": ChaserBot(seed=match_idx * 6 + 2),
            "player_3": ChaserBot(seed=match_idx * 6 + 3),
            "player_4": BoomerangSpammerBot(seed=match_idx * 6 + 4),
            "player_5": BoomerangSpammerBot(seed=match_idx * 6 + 5),
        }

        while env.agents:
            actions = {a: bots[a].act(obs[a]) for a in env.agents}
            obs, _, _, _, _ = env.step(actions)
            # Invariants: 0 NaNs, 0 Infs, 0 OOB escapes
            env.sim.check_invariants()
            for o in obs.values():
                assert np.all(np.isfinite(o)), f"Non-finite observation in match {match_idx}"

        ticks = env.sim.tick
        total_ticks += ticks
        durations_s.append(ticks / 60.0)
        if env.sim.winner_id is not None:
            wins_with_survivor += 1

        stats = env.sim.get_player_stats()
        total_kills += sum(s["kills"] for s in stats)
        total_parries += sum(s["parries"] for s in stats)
        total_pickups += sum(s["powerups_picked"] for s in stats)

    elapsed = time.perf_counter() - t0
    mean_dur = float(np.mean(durations_s))
    median_dur = float(np.median(durations_s))
    min_dur = float(np.min(durations_s))
    max_dur = float(np.max(durations_s))

    print(
        f"\n[SOAK 1000] elapsed={elapsed:.2f}s | total_ticks={total_ticks:,} | "
        f"mean={mean_dur:.2f}s | median={median_dur:.2f}s | min={min_dur:.2f}s | max={max_dur:.2f}s | "
        f"winner_matches={wins_with_survivor}/{num_matches} | kills={total_kills} | "
        f"parries={total_parries} | pickups={total_pickups}"
    )

    assert 15.0 <= mean_dur <= 45.0, (
        f"Mean round duration {mean_dur:.2f}s outside required [15.0s, 45.0s] window!"
    )
