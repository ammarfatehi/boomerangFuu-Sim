# Bot interface — frozen for release/2026-12-20

This is the contract between your bot and the competition harness, in the simulator and in the real
game. It is frozen on the `release/2026-12-20` branch: the observation layouts, the action format, the
hook calls and the simulator behind them do not change there (see [RELEASE.md](../RELEASE.md)).

**Before you submit, run the checker** (section 7). It loads your bot the way the event does, feeds it
real observations from both the simulator and the real-game converter, and fails loudly on anything that
breaks this contract. If you are an AI agent preparing a submission: run it, read every FAIL, fix, rerun.

## 1. Lifecycle

```
bot = YourBot()                         # once, in its own process for the real game
for each round:
    bot.reset(seed=...)                 # optional; called with no args if it takes none
    bot.on_round_start(map_info)        # optional; static map, see section 5
    every tick (60 Hz) while you are alive:
        bot.observe_map(map_state)      # optional; dynamic map, see section 5
        action = bot.act(obs)           # required
```

- `act` is called once per 60 Hz tick (16.7 ms), only while your player is alive. Dead players are not
  called; the harness sends zeros for them.
- The action you return for tick `t` is applied on the next tick (observe `t`, act on `t -> t+1`), in the
  sim and in the real game alike. No extra input delay is added for this interface.
- If you want to decide less often (frame skip), do it inside your bot and repeat your last action.
- Rounds start with the game's start-of-round disarm: nobody holds a boomerang for the first 1.2 s.
- Every player spawns facing **world-down** (in the arena frame: angle `-90° - box_rot_deg`), as in the
  real game. In **sim** matches each player additionally starts up to 1.5 arena units from its spawn
  point (random clear spot) so rounds differ; the real game spawns exactly on the points. Do not rely on
  exact spawn positions.

## 2. The bot class

```python
import numpy as np

class YourBot:
    obs_version = 2              # 1 -> 179 floats (default), 2 -> 277 floats. Nothing else is accepted.

    def reset(self, seed=None): ...                 # optional
    def on_round_start(self, map_info: dict): ...   # optional
    def observe_map(self, map_state: dict): ...     # optional
    def act(self, obs: np.ndarray) -> np.ndarray:   # required
        return np.zeros(5, np.float32)
```

- `obs` is a 1-D `float32` array of length 179 (v1) or 277 (v2). Treat it as read-only.
- Model files work too (`.onnx`, `.pt`, `.npz`); they are wrapped and always use obs v1 unless the
  wrapper says otherwise. A Python class gives you full control and is recommended.

## 3. Action (output)

`act` returns 5 float32 values:

| Index | Name | Range | Meaning |
|---:|---|---|---|
| 0 | `move_x` | -1..1 | Stick x in the arena frame (+x right). |
| 1 | `move_y` | -1..1 | Stick y in the arena frame (+y up). The vector is clamped to length 1. |
| 2 | `throw_hold` | 0..1 | **Level**: ≥ 0.5 = held. Holding aims/charges; going from held to not held throws. |
| 3 | `dash` | 0..1 | ≥ 0.5 = pressed. Holding it fires again as soon as the cooldown allows. A dash goes where the stick pointed on the **previous** step, as in the real game: turn first, press one step later. |
| 4 | `slash` | 0..1 | ≥ 0.5 = pressed. Same repeat rule as dash. |

The harness cleans every action before use: wrong length → all zeros; NaN → 0; ±inf → ±1; then clipped
to the ranges above. Relying on this is a bug: the checker FAILs on any action that needs cleaning.
Facing follows the stick (there is no separate aim output); with the stick at zero you keep your facing.

## 4. Observation (input)

All positions are in the **canonical arena frame**: the real-game bridge rotates and scales Unity
coordinates into exactly this frame, so a bot sees the same numbers in the sim and the game.

- **v1** (179 floats): layout in [training/README.md](../training/README.md) §2, "Observation Vector".
- **v2** (277 floats, recommended): only what a human sees on screen; layout in
  [training/README.md](../training/README.md) §2, "Observation Vector v2". Summary:

| Slice | Size | Contents |
|---|---:|---|
| `[0:4]` | 4 | self `x, y` (`(pos - center) / (size/2)`), `vx, vy` (`/ dash.speed`) |
| `[4:14]` | 10 | self P block: `facing_cos, facing_sin, has_boomerang, is_charging, charge_level, dashing, slashing, stunned, falling, out_of_bounds` |
| `[14]` | 1 | self player id (0..5) |
| `[15:95]` | 80 | 5 opponents × 16, alive nearest-first, then empty (all 0, id -1) |
| `[95:239]` | 144 | 12 discs × 12, nearest-first; empty slots 0 with owner -1 |
| `[239:271]` | 32 | 16 rays × (wall_dist, hazard_dist) / arena diag |
| `[271:275]` | 4 | live bounds rectangle (sudden death) |
| `[275]` | 1 | sudden death shrinking |
| `[276]` | 1 | players alive |

The exact per-field definitions in training/README.md are part of this contract. The checker and the
frozen-interface test (section 8) pin the layout; if your trained model expects anything else, it is
your model that is wrong.

## 5. Map hooks (optional)

`on_round_start(map_info)` — once per round, after `reset`, before the first `act`. `map_info` is a
plain dict (`training/map_info.py`, `schema_version` 1): the full arena geometry the simulator uses —
`solid_walls`, `breakable_props`, `lethal_hazards`, `floor_shapes`, `wet_floor_shapes`, `player_spawns`,
`moving_walls`, `switches`, `teleportals` — plus `bounds`, `center`, `size`, `diag`, `player_radius`,
`obs_scales`, `ray_dirs`, `zone`. Arena units, canonical frame, angles in radians.

`observe_map(map_state)` — every tick, right before `act`. Keys: `schema_version`, `tick`,
`zone_radius`, `zone_radius_norm`, `is_shrinking`, `broken_prop_ids`, `moving_walls`
(`wall_index, x, y, state, move_percent`), `switch_cooldowns`. `move_percent` is not reliable across
sim and game; do not use it.

## 6. Limits and rules

- **Speed:** `act` mean and p95 under 5 ms on one CPU core, including `observe_map`.
- **Deterministic** given the same `reset` seed and inputs. No crash, NaN or out-of-range output on the
  checker's 256 extreme observations.
- **Python 3.12**, numpy, onnxruntime 1.32, torch 2.15 (CPU). Nothing else without asking.
- **One process per bot in the real game; shared process in sim stages.** Put your code in a package
  named after you (`yourname_bot/`) so module names never clash.
- No network, no file writes, no reading other bots, game memory or files outside your folder.

## 7. Check your bot

From a checkout of `release/2026-12-20` (`uv sync`, `maturin develop --release`):

```
python scripts/check_bot.py submissions/yourname
```

It prints PASS/FAIL per check and exits non-zero on any FAIL:

1. **sim** — this checkout's simulator matches the frozen release fingerprint (so you train and test on
   the same physics as everyone else).
2. **load** — the folder loads the way the event loads it; `obs_version` is 1 or 2.
3. **contract** — `act` returns 5 finite float32 values already inside the ranges, for real observations.
4. **hooks** — `reset` / `on_round_start` / `observe_map` accept what the harness passes.
5. **stress** — 256 extreme observations: no crash, NaN or out-of-range output; deterministic after reset.
6. **speed** — mean and p95 under 5 ms.
7. **real-game inputs** — the same game states fed through the real-game converter give your bot the
   same observations as the sim, and your bot returns the same actions on both.
8. **match** — full sim rounds against the built-ins without errors, timeouts or illegal actions.

`--json report.json` writes the full report.

## 8. What is frozen and how it is guarded

`tests/test_release_freeze.py` pins, for this release: the observation sizes and layout fingerprints
(v1 and v2), the action format and cleaning, the map hook schemas, and a fingerprint of the simulator
(deterministic rollouts on several maps). Any change to the interface or the physics fails that test.
Such changes are only allowed under [RELEASE.md](../RELEASE.md).
