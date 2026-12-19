# Training and evaluation

## Week 1 · 1v1

Use the `release/v0.1.0` checkout with Python 3.11 or later and a current Rust toolchain. Run these commands from the repository root in a Linux VM.

```bash
uv sync --extra dev --extra train
source .venv/bin/activate
maturin develop --locked --release
python -m pytest -q tests/test_week1.py
```

Train two small PPO policies with different seeds and play one series.

```bash
python -m training.train_ppo --week1 --seed 42 --out-dir runs/citrus \
  --num-envs 16 --total-timesteps 24576 --snapshot-interval 1 --eval-interval 4 --normalize-obs
python -m training.train_ppo --week1 --seed 43 --out-dir runs/onion \
  --num-envs 16 --total-timesteps 24576 --snapshot-interval 1 --eval-interval 4
python -m scripts.run_week1 --seed 42 --out-dir runs/series \
  citrus=runs/citrus/policy_latest.npz onion=runs/onion/policy_latest.npz
```

- `--week1` fixes two active players, disables power-ups and curriculum changes, and rotates Rooms, Enclosed and Maze. The simulator delays both players’ actions by three ticks. Supply button levels every tick. The simulator detects dash and slash presses.
- Each agent receives 167 raw float32 values and returns five float32 values. [The encoder](../sim_core/src/week1.rs) defines the layout. The baseline learns from the observation alone. Custom policies can read static geometry from `env.get_map_info()` after reset.
- The trainer evaluates snapshots against built-in opponents over 12 games with swapped seats. It selects the best checkpoint by wins plus half the draws. Use `--smoke-test` for a shorter pipeline check.
- The [local evaluator](../scripts/run_week1.py) accepts 2–64 trusted v3 PPO exports. It writes standings, game outcomes and model hashes to `results.json` and per-seat timings to `timings.jsonl`. CPU is the default. Add `--device cuda:0` to share a single GPU.
- Calls alternate order each tick. A call over 4 ms repeats the previous controls. Three late calls in one game or one call over 12 ms forfeits the game. Two faults disqualify an entry and void its series. Series wins, draws and losses earn 3, 1 and 0 points.
- This local check excludes ZIP submission isolation, host fault adjudication and tournament hardware qualification. Short training runs verify the pipeline only.

## Six-player training and submission guide

Train an RL agent (or write a custom policy), validate it under the strict `< 5.0 ms` CPU latency budget, and enter it into the 6-player tournament on macOS, Windows, or Linux.

---

## 1. Environment Setup

Install dependencies with [`uv`](https://docs.astral.sh/uv/):

```bash
# Base simulator + validation tools
uv sync

# Add PyTorch + ONNX Runtime for PPO training and ONNX export
uv sync --extra train
```

If you are building the Rust simulator locally from source:

```bash
# macOS / Linux
uv run maturin develop --release

# Windows (PowerShell)
uv run maturin develop --release
```

---

## 2. Environment Contract

Every agent controls one seat (`player_0` .. `player_5`) in `bfu_sim.env.BoomerangFuEnv` (PettingZoo `ParallelEnv`, 60 Hz deterministic physics).

### Observation Vector v1 (default; `np.ndarray`, shape `(179,)`, `float32`)

| Slice | Size | Contents |
|---|---:|---|
| `[0:15]` | 15 | **Self:** `(x, y, vx, vy, facing_cos, facing_sin, has_boomerang, dash_cd, slash_cd, charge_level, powerups_onehot[5])` — powerups: `[shield, caffeinated, extra_boomerang, explosive, dash_through_walls]` |
| `[15:50]` | 35 | **Other 5 Players** (sorted nearest-first, `5 × 7`): `(dx, dy, vx, vy, alive, has_boomerang, has_shield)` |
| `[50:134]` | 84 | **Active Boomerangs** (up to 12 slots, zero-padded, `12 × 7`): `(dx, dy, vx, vy, is_mine, is_returning, is_explosive)` |
| `[134:146]` | 12 | **Power-Up Books** (up to 4 slots, zero-padded, `4 × 3`): `(dx, dy, powerup_type_norm)` (`1..5 / 5.0`, `0.0` if empty) |
| `[146:179]` | 33 | **Environment:** 16 uniformly spaced rays `× (wall_dist_norm, hazard_dist_norm)` (`32`) + `zone_radius_norm` (`1`) |

### Observation Vector v2 (opt-in, `obs_version = 2`; shape `(277,)`, `float32`)

**Rule: an agent sees only what a human player sees on screen.** Visible things are given as flags or values; hidden internals (cooldowns, dash/slash/stun/invulnerability timers, action phases, time-left, bounce counts, the out-of-bounds countdown, time until sudden death, the round clock) are not. The competition has no power-ups, so v2 has no power-up, shield, explosive, fire or book fields. v2 is its own layout: its indices are not v1's.

An agent opts in with the class attribute `obs_version = 2` (default 1). `validate_agent.py`, `run_tournament.py` and `run_live_game.py` give each agent its own version; `BoomerangFuEnv(obs_version=2)`, `SimCore/VecSimCore(..., obs_version=2)`, `SimCore.get_observations_version(2)`, `BoomerangFuEnv.get_observations_version(2)` and `BridgeObsConverter.build_obs(..., obs_version=2)` produce it.

Player block `P` (10 floats): `facing_cos, facing_sin, has_boomerang, is_charging, charge_level, dashing, slashing, stunned, falling, out_of_bounds`
- `is_charging`: throw held past the game's 0.10 s aim threshold (Unity `Actor.IsAiming`). `charge_level`: `aim_timer / max_charge_time`, `0..1`.
- `dashing`: 1 for the whole dash. `slashing`: 1 for the whole slash or lunge. `stunned`: knocked back/stunned. `falling`: falling into water/a pit. `out_of_bounds`: outside the live bounds (the player will die if they stay out; the countdown itself is hidden).

| Slice | Size | Contents |
|---|---:|---|
| `[0:4]` | 4 | **Self:** `x, y` (`(pos - center) / (size/2)`), `vx, vy` (`/ dash.speed`) |
| `[4:14]` | 10 | **Self** `P` block |
| `[14]` | 1 | **Self** player id (`0..5`) |
| `[15:95]` | 80 | **Opponents** `5 × 16`, alive nearest-first then empty: `dx, dy` (`/ arena size`), `vx, vy`, `alive`, `P` block (10), `player_id`. Empty/dead slots: all 0 and `player_id = -1`. The id lets agents track a player across ticks even as slots re-sort. |
| `[95:239]` | 144 | **Discs** `12 × 12`, nearest-first: `dx, dy, vx, vy` (`/ max_charge_throw_speed`), `ax, ay` (velocity change since the previous tick, same scale; 0 on a disc's first tick), `present`, `is_mine`, `owner_id` (`-1` none), `returning`, `dropped` (lying on the floor), `disc_tag` (stable per round; only equality across ticks is meaningful). Empty slots: all 0 and `owner_id = -1`. |
| `[239:271]` | 32 | **Rays:** 16 directions `× (wall_dist, hazard_dist) / arena diag` (same rays as v1) |
| `[271:275]` | 4 | Live bounds rectangle `min_x, min_y, max_x, max_y` (same normalization as self position; full arena until sudden death, then shrinks toward 10×10 wu) |
| `[275]` | 1 | Sudden death shrinking (walls closing in) |
| `[276]` | 1 | Players alive (count, `0..6`) |

Real game: every v2 field comes from the BfuBridge `tick` snapshot (`recorder/mod/StateSnapshot.cs`): `up`, `has_discs`, `is_aiming`, `aim_timer`, `is_dashing`, `is_attacking`/`is_lunging`, `is_stunned`, `state == "Falling"`, `is_out_of_bounds`, `id`; discs `id`, `owner_id`, `movement` (`Returning`/`Dropped`), `vel`; `boundary_center` + `boundary_size` (live bounds; assumed axis-aligned in the arena frame), `is_shrinking`. Disc acceleration and tags are computed by the converter from consecutive ticks (acceleration is 0 after a dropped tick).

### Map Data (`map_info` / `map_state`, optional, raw)

**Rule:** every agent may use full raw map data and encode it however it likes. Two optional hooks (agents without them keep working):

- `on_round_start(self, map_info: dict)` — called once per round after reset, before the first `act()`. Built by `training/map_info.py::build_map_info` from `data/arenas/<id>.json` (the same data `sim_core` simulates): `schema_version`, `arena_id`, `bounds`, `center`, `size`, `diag`, `player_radius`, `solid_walls`, `breakable_props`, `lethal_hazards` (water/pits), `floor_shapes`, `wet_floor_shapes`, `player_spawns`, `powerup_spawns`, `moving_walls`, `switches`, `teleportals`, `zone` (center, initial radius, sudden-death start/shrink rate/min radius, max round time), `ray_dirs`, and `obs_scales` (multiply an obs-normalized value by these to get arena units, e.g. opponent `dx * obs_scales.rel_dx`). All coordinates are arena units (1 = player diameter) in the same canonical frame as the obs.
- `observe_map(self, map_state: dict)` — called every tick just before `act()` with the dynamic map: `zone_radius`, `zone_radius_norm`, `is_shrinking`, `broken_prop_ids`, `moving_walls` (`wall_index, x, y, state, move_percent`), `switch_cooldowns`.

Both are delivered identically by `BoomerangFuEnv` (`get_map_info()`, `get_map_state()`), `validate_agent.py`, `run_tournament.py` and `run_live_game.py`. In the real game the BfuBridge tick already carries `broken_props`, `zone_radius`, `moving_obstacles` and `switches`; live moving obstacles are matched to `wall_index` by nearest path.

### Action Vector (`np.ndarray`, shape `(5,)`, `float32`)

| Index | Name | Bounds | Meaning |
|---:|---|---|---|
| `0` | `move_x` | `[-1.0, 1.0]` | Horizontal movement / aim direction |
| `1` | `move_y` | `[-1.0, 1.0]` | Vertical movement / aim direction |
| `2` | `throw_hold` | `[0.0, 1.0]` | `>= 0.5` holds charge; release throws; tap while unarmed recalls |
| `3` | `dash` | `[0.0, 1.0]` | `>= 0.5` triggers dash burst |
| `4` | `slash` | `[0.0, 1.0]` | `>= 0.5` triggers melee slash / mid-air boomerang parry |

---

## 3. Train with Vectorized Multi-Seat PPO + PFSP Self-Play

`training/train_ppo.py` runs CleanRL-style PPO with `TanhNormal` squashed-Gaussian movement, 3-button Steam action parity (`merged_dash_slash=False` default), single-source Rust event rewards (zero survival camping, ~3:1 Win:Kill alignment), truncated-episode GAE bootstrapping, Rust `VecSimCore` multi-seat rollouts with built-in Rust bots, a 50-snapshot PFSP league, staged 3-phase curriculum, and periodic fixed-seed deterministic held-out evaluation for `policy_best`.

### Quick Smoke Test (~2 seconds)
Verify the vectorized training loop, PFSP league, held-out eval, `metrics.jsonl`, and checkpoint exports end-to-end:

```bash
uv run python training/train_ppo.py --smoke-test --out-dir runs/smoke
```

### Full Training Run
```bash
# Default: 32 parallel Rust VecSimCore envs, multi-seat collection, CPU rollout + auto update device,
# 3-stage curriculum (2p clean -> 4p powerups -> 6p FFA), PFSP league (pool=50)
uv run python training/train_ppo.py \
  --total-timesteps 2000000 \
  --num-envs 64 \
  --num-steps 128 \
  --arenas all \
  --seed 42 \
  --out-dir runs/my_agent \
  --export-onnx
```

Key CLI options:
- `--num-envs 32` / `--num-steps 128` / `--learner-seats-per-env 4`: vectorized multi-seat collection (`--no-vec` forces single-env fallback)
- `--rollout-device cpu` / `--update-device auto` / `--cpu-threads 4`: CPU rollouts + auto CPU/MPS/CUDA update split (`< 8192` batch on CPU, `>= 8192` on MPS/CUDA)
- `--curriculum` / `--no-curriculum`: 3-stage progression (`2p` no-powerups clean static arenas → `4p` + powerups → `6p` FFA all arenas; excludes dynamic-gimmick static extracts in Stage 1–2)
- `--max-pool-size 50` / `--pfsp-p 2.0` / `--self-play-prob 0.7`: Prioritized Fictitious Self-Play league with permanent milestone anchors
- `--eval-interval 10` / `--eval-episodes 12`: fixed-seed deterministic held-out tournament evaluation (`3*Wins + 1*Kills`) used strictly to select `policy_best`
- `--gamma 0.995` / `--target-kl 0.03` / `--lr-schedule cosine` / `--ent-coef-start 0.015 --ent-coef-end 0.002`
- `--normalize-obs` (opt-in; disabled by default) / `--merged-dash-slash` (opt-in legacy 2-button mode; masks `action[4]` out of PPO) / `--tensorboard`

### Artifacts & Structured Telemetry (`metrics.jsonl`)
Artifacts written to `--out-dir`:
- `policy_best.pt` / `policy_latest.pt` — CPU-safe PyTorch checkpoints (`bfu_ppo_v1`, loaded with `weights_only=True`)
- `policy_best.npz` / `policy_latest.npz` — Zero-dependency pure-NumPy MLP weights (usable by `NumpyMLPSubmission`)
- `policy_best.onnx` / `policy_latest.onnx` — Cross-platform ONNX models (when `--export-onnx` is passed)
- `metrics.jsonl` — Append-only per-update JSONL log containing:
  - **PPO diagnostics**: `pg_loss`, `v_loss`, `ent_loss`, `move_ent`, `btn_ent`, `approx_kl`, `clipfrac`, `explained_variance`, `grad_norm`, `lr`, `ent_coef`, `move_std_x`, `move_std_y`, `adv_std`, `val_mean`, `ret_mean`
  - **Reward decomposition**: `rew_kill`, `rew_win`, `rew_death`, `rew_self_kill`, `rew_hazard`, `rew_sd`, `rew_parry`, `rew_shield_break`, `rew_pickup`, `rew_fall_save`, `rew_placement`, `rew_total`
  - **Gameplay & actions**: `ep_len_mean`, `ep_return_mean`, `kills_per_ep`, `win_rate`, `kills`, `death_{boom,slash,explosion,hazard,sd,self}`, `parries`, `shield_breaks`, `pickups`, `falls_saved`, `move_mag`, `throw_rate`, `dash_rate`, `slash_rate`
  - **Profiling & eval**: `sps`, `env_sps`, `collect_s`, `sim_s`, `infer_s`, `update_s`, `eval_s`, `eval_win_rate`, `eval_kills`, `eval_tournament_pts`, `eval_best`
- `train_summary.json` — Run summary, throughput, and artifact paths

### Measured Throughput Benchmarks (Apple Silicon macOS arm64, 79 arenas)
| Configuration | Peak Agent-SPS | Mean Agent-SPS (incl. eval) | Speedup vs v1 MPS (187 SPS) |
|---|---:|---:|---:|
| v1 baseline (`--device auto` MPS, 1 env) | 187 | 187 | 1× |
| v1 baseline (`--device cpu`, 1 env) | 1,620 | 1,620 | 8.7× |
| v2 `VecSimCore` (`num_envs=64`, CPU rollout + MPS update) | **48,422** | **34,752** | **186×–259×** |
| v2 `VecSimCore` (`num_envs=64`, CPU rollout + CPU update) | **50,067** | **35,440** | **190×–268×** |

---

## 4. Packaging Your Submission

You can submit any of the following formats:

1. **ONNX model (recommended for cross-platform speed):**
   Submit `my_agent.onnx` — loaded via `training.agents.OnnxAgent` (`CPUExecutionProvider`).
2. **CPU-safe PyTorch checkpoint:**
   Submit `my_agent.pt` — loaded via `training.agents.TorchAgent` (`map_location="cpu"`, `eval()`, `torch.inference_mode()`).
3. **Pure-NumPy weights (zero ML dependencies):**
   Submit `my_agent.npz` — loaded via `training.agents.NumpyMLPSubmission(weights_path=...)`.
4. **Custom Python module:**
   Write a `.py` file exporting a class with `act(self, obs: np.ndarray) -> np.ndarray` (and optional `reset(self) -> None`):

```python
import numpy as np
from training.agents import BaseAgent, ACTION_LOW, ACTION_HIGH

class MySubmission(BaseAgent):
    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        # Read nearest opponent relative vector (dx, dy) from obs[15:17]
        dx, dy = float(obs[15]), float(obs[16])
        norm = max(1e-6, (dx * dx + dy * dy) ** 0.5)
        action = np.array([dx / norm, dy / norm, 0.0, 0.0, 1.0 if norm < 0.15 else 0.0], dtype=np.float32)
        return np.clip(action, ACTION_LOW, ACTION_HIGH)
```

---

## 5. Validate Before Submitting

Every submission MUST pass `scripts/validate_agent.py` on CPU (`mean < 5.0 ms` and `p95 < 5.0 ms` across 1,000 forward passes, plus 200+ boundary/extreme/random observation checks and determinism verification):

```bash
# Built-in pure-NumPy MLP baseline (no PyTorch required)
uv run python scripts/validate_agent.py --agent training.agents:NumpyMLPSubmission

# Validate an ONNX model
uv run python scripts/validate_agent.py --onnx runs/my_agent/policy_best.onnx

# Validate a CPU-safe PyTorch checkpoint
uv run python scripts/validate_agent.py --torch runs/my_agent/policy_best.pt

# Validate a custom Python file + run a live match in BoomerangFuEnv
uv run python scripts/validate_agent.py --agent path/to/my_agent.py:MySubmission --with-env
```

---

## 6. Run a Local 6-Player Tournament & Watch Replays

Pit up to 6 submitted agents against each other across all arenas (missing seats are automatically filled with built-in bots):

```bash
uv run python scripts/run_tournament.py \
  --agents runs/my_agent/policy_best.onnx path/to/friend_agent.py:FriendBot training.agents:NumpyMLPSubmission \
  --rounds-per-arena 5
```

Replays and `leaderboard.json` are saved to `replays/tournament_<timestamp>/` and can be opened directly in the browser spectator client (`viewer/`).

---

## 7. Run Trained Models Live in Steam *Boomerang Fu* (`BfuBridge`)

When the `BfuBridge` BepInEx mod is running inside Steam *Boomerang Fu* (listening on `127.0.0.1:17777`), `scripts/run_live_game.py` streams live 60 Hz Unity snapshots through `training/bridge_obs.py` (exact `1.0 pd = 1.7556 wu` conversion + 16-ray analytical raycasting in `< 0.25 ms`), runs your models on CPU with `< 5.0 ms` latency telemetry, and sends edge-clean action commands back into the live game.

### Live Steam Match (Windows RTX 3080 PC)

```bash
uv run python scripts/run_live_game.py \
  --host 127.0.0.1 \
  --port 17777 \
  --map LevelRooms \
  --agents runs/my_agent/policy_best.onnx path/to/friend_agent.py:FriendBot bot:chaser \
  --save-replay replays/live_steam_rooms.json
```

- Supports 1–6 controlled agents (`.onnx`, CPU `.pt`, `.npz`, `module:Class`, `file.py[:Class]`, or `bot:chaser`/`bot:spammer`/`bot:random`). Any remaining seats are played by built-in Steam bots.
- With `--save-replay match.json`, the runner saves one Replay JSON v1 file per round. The first file is `match.json`, followed by `match_round002.json`, `match_round003.json`, and so on. Press `Ctrl-C` to save the current round and release control.
- Pass `--no-start-match` to attach to an already-running Steam match.

### Local End-to-End Dry Run (`--mock-bridge`, macOS / Linux / Windows)

Verify the full TCP JSON protocol, `bridge_obs.py` observation/action conversion, latency telemetry, and Replay JSON v1 export locally without launching Steam:

```bash
uv run python scripts/run_live_game.py \
  --mock-bridge \
  --ticks 180 \
  --map LevelRooms \
  --agents training.agents:NumpyMLPSubmission bot:chaser \
  --save-replay replays/mock_bridge_rooms.json
```

---

## 8. Check Sim-to-Real Parity (`scripts/check_bridge_parity.py`)

Measure exact geometric and physics agreement between the live Steam game (`BfuBridge` dumps/traces) and our Rust simulator (`sim_core`):

```bash
# 1. Compare a runtime Unity collider dump against our extracted arena JSON
uv run python scripts/check_bridge_parity.py --compare-maps \
  --recorder-map recorder/maps/LevelRooms.json \
  --sim-arena data/arenas/rooms.json

# 2. Replay a recorded 60 Hz JSONL trace from recorder/sdk/record_dataset.py through Rust SimCore
uv run python scripts/check_bridge_parity.py \
  --trace path/to/round_20261212_r1_LevelRooms.jsonl
```

Reports bounds/spawn alignment (`pd`), wall & water hazard IoU, and (for traces) per-tick player position/velocity, dash agreement, and boomerang trajectory error in `pd`.

