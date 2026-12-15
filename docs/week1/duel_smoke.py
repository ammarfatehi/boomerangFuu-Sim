"""Run 84 sets of Week 1 fixtures using the release simulator and its v1 bots."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bfu_sim.bots import BoomerangSpammerBot, ChaserBot
from bfu_sim.env import BoomerangFuEnv

ARENAS = ("rooms", "enclosed", "maze")
SEATS = ("player_0", "player_1")


def run_arena(arena: str) -> tuple[str, int, int, int]:
    env = BoomerangFuEnv(
        arena_id=arena, active_players=2, merged_dash_slash=False,
        powerups_enabled=False, obs_version=1, record_replay=False,
    )
    games = ticks = draws = 0
    for series in range(84):
        for pair in range(2):
            seed = 20000 + 6 * series + 2 * ARENAS.index(arena) + pair
            for swapped in (False, True):
                obs, _ = env.reset(seed=seed)
                assert tuple(env.agents) == SEATS
                assert not env.powerups_enabled and not env.merged_dash_slash
                bots = [ChaserBot(seed), BoomerangSpammerBot(seed)]
                if swapped:
                    bots.reverse()
                queue = deque({s: np.zeros(5, dtype=np.float32) for s in SEATS} for _ in range(3))
                last = np.zeros((2, 2), dtype=bool)
                for tick in range(1, 4501):
                    actions = {}
                    for i, seat in enumerate(SEATS):
                        a = bots[i].act(obs[seat]).copy()
                        assert a.shape == (5,) and np.isfinite(a).all()
                        pressed = a[3:] >= 0.5
                        a[3:] = pressed & ~last[i]
                        last[i] = pressed
                        actions[seat] = a
                    queue.append(actions)
                    obs, rewards, _, _, info = env.step(queue.popleft())
                    env.sim.check_invariants()
                    assert all(np.isfinite(o).all() for o in obs.values())
                    assert np.isfinite(list(rewards.values())).all()
                    if not env.agents:
                        break
                    assert tuple(env.agents) == SEATS
                assert not env.agents and env.sim.tick == tick
                survivors = [i for i, seat in enumerate(SEATS) if info[seat]["alive"]]
                assert len(survivors) < 2 or tick == 4500
                assert env.sim.winner_id == (survivors[0] if len(survivors) == 1 else None)
                draws += env.sim.winner_id is None
                games += 1
                ticks += tick
    env.close()
    return arena, games, ticks, draws


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run_arena, ARENAS))
    print("arena games ticks draws")
    for row in results:
        print(*row)
    print("total", *(sum(row[i] for row in results) for i in (1, 2, 3)))
