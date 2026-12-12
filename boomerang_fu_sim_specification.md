# Boomerang Fu AI Competition — Simulation & Development Spec

## 1. Project Overview
This project is a high-speed, deterministic, pure-simulation clone of *Boomerang Fu* built for a 6-player AI competition. 

* **Workflow:** Developed primarily by autonomous coding agents on macOS, packaged for cross-platform training (macOS/Windows/Linux), and run as a live 6-agent tournament on a Windows RTX 3080 PC.
* **Core Philosophy:** Extract ground-truth physics constants from the real PC game files, build a blazing-fast headless simulation for Reinforcement Learning (RL), and pair it with a decoupled browser-based spectator client for watching matches.

---

## 2. System Architecture
The codebase must be strictly separated into three decoupled layers:

1. **Headless Simulation Core (`sim_core/`):**
   * **Tech Stack:** Rust (`PyO3` + `maturin`) for maximum RL throughput, *or* Python + Numba/Cython for simplest packaging.
   * **Loop:** Fixed 60 Hz deterministic 2D physics with zero rendering dependencies.
   * **RL Wrapper:** Standard `PettingZoo` `ParallelEnv` (Python 3.11+, `pettingzoo>=1.28`, `gymnasium>=1.0`).
2. **Replay Format (`replays/`):**
   * Lightweight JSON or binary logs storing **per-tick state snapshots** (`tick`, `players`, `boomerangs`, `powerups`, `events`, `zone_radius`).
   * *Why snapshots?* Prevents floating-point divergence between Apple Silicon (ARM64) and Windows (x86_64) during replay playback.
3. **Spectator Client (`viewer/`):**
   * **Tech Stack:** Browser-based HTML5 Canvas or PixiJS app.
   * **Features:** Smooth 60 FPS playback, character colors/icons, boomerang spin and arc trails, dash ghosts, slash arcs, hitstop/screen-shake on kills, power-up badges, kill feed, and toggleable debug overlays (aim vectors, hitboxes).

---

## 3. Mechanics & Feature Whitelist (v1)

### In-Scope Core Mechanics
* **Movement:** Top-down 2D movement with snappy acceleration/deceleration.
* **Dash:** Burst movement with brief invulnerability/speed boost and cooldown.
* **Melee Slash:** Close-range directional arc attack with active frames and cooldown.
* **Boomerang Throw:** Tap-to-throw vs. hold-to-charge distance/speed curve; wall ricochet vs. floor drop.
* **Boomerang Recall:** Pulls thrown boomerang(s) back toward the owner.
* **Mid-Air Parry:** Slashing an incoming boomerang deflects it without killing the player.
* **Combat:** 1-hit KO (unless holding a Shield).
* **Arenas:** 3–5 static, flat arenas extracted from the real game (solid walls, breakable props, lethal water/cliffs).
* **Anti-Camping Sudden Death:** A shrinking lethal zone activates if a round exceeds 45 seconds.

### In-Scope Power-Ups (Max 3 Stacked per Player)
1. **Shield:** Absorbs 1 lethal hit.
2. **Caffeinated:** Increased movement speed and faster dash/slash cooldowns.
3. **Extra Boomerang:** Carry and throw 2 boomerangs.
4. **Explosive:** Thrown boomerang detonates on impact/recall with an AoE blast radius.
5. **Dash Through Walls:** Allows dashing across solid terrain obstacles.

### Explicitly Out of Scope (Do Not Implement in v1)
* Disguise, Telekinesis, Fire/Ice ground trails, Teleport, Multi-Boomerang (5-way split), moving platforms, portals, and dynamic arena hazards.

---

## 4. RL Environment & Submission Contract

### Observation Space (Per-Agent Fixed Vector)
All coordinates and velocities must be normalized relative to the arena dimensions and player-diameter units (`1.0 unit = player width`):
* **Self State:** `(x, y, vx, vy, facing_cos, facing_sin, has_boomerang, dash_cd, slash_cd, charge_level, active_powerups_onehot[5])`
* **Other 5 Players (Sorted by distance):** Relative `(dx, dy, vx, vy, alive, has_boomerang, has_shield)`
* **Active Boomerangs (Up to 12 slots, zero-padded):** Relative `(dx, dy, vx, vy, is_mine, is_returning, is_explosive)`
* **Power-Up Books (Up to 4 slots, zero-padded):** Relative `(dx, dy, powerup_type_id)`
* **Environment:** 16-ray lidar/raycast distances to nearest solid walls and lethal hazards + current sudden-death zone radius.

### Action Space
Continuous + discrete hybrid (or normalized `Box` mapped cleanly inside `step()`):
* `move_x`: $[-1.0, 1.0]$
* `move_y`: $[-1.0, 1.0]$
* `throw_hold`: $\{0, 1\}$ (hold to charge, release to throw; tap while unarmed to recall)
* `dash`: $\{0, 1\}$
* `slash`: $\{0, 1\}$

### Cross-Platform Model Submission Rules
* **Format:** `.onnx` (`onnxruntime`) or CPU-safe PyTorch checkpoint loaded via `torch.load(..., map_location="cpu")`.
* **Interface:** Single Python class implementing `act(self, obs: np.ndarray) -> np.ndarray`.
* **Latency Budget:** Strictly $< 5\text{ms}$ per forward pass on CPU.

---

## 5. Phased Execution Plan & Automated Gates

### Phase 0: Bootstrap (Human — ~30 min)
* Copy the Windows Steam install of *Boomerang Fu* (`App ID: 965680`) to a read-only local directory (e.g., `./raw_game_files/`), or download via `depotdownloader -app 965680 -os windows`.
* Commit this `SPEC.md` to the repository root.

### Phase 1: Automated Data Extraction (Agent)
* **Task:** Inspect `./raw_game_files/` to determine Mono (`Assembly-CSharp.dll`) vs. IL2CPP. Use CLI tools (`ilspycmd`, `Il2CppDumper`, `AssetRipper`) to extract exact physics constants, cooldowns, hitbox radii, and wall/hazard colliders for 3–5 static arenas.
* **Deliverables:**
  * `data/game_constants.json`
  * `data/arenas/*.json`
  * `data/EXTRACTION_NOTES.md` (documenting any inferred/estimated values)
* **Exit Gate:** JSON schema validation passes with zero missing required fields.

### Phase 2: Headless Core & RL Wrapper (Agent)
* **Task:** Build the 60 Hz deterministic physics engine, `PettingZoo` `ParallelEnv`, per-tick snapshot logger, and 3 scripted heuristic bots (Random, Chaser, Boomerang Spammer).
* **Exit Gates (Must Pass Automatically):**
  1. **Unit Tests:** Dash never tunnels through solid walls (without power-up); recall always returns to owner; parry deflects without killing; same-machine `(seed, actions)` runs are bit-identical.
  2. **1,000-Match Soak Test:** 1,000 headless 6-player bot matches with 0 crashes, 0 `NaN`s, 0 out-of-bounds escapes, and mean round duration between 15–45 seconds.
  3. **Performance Benchmark:** $\ge 10,000$ headless steps/second on 1 CPU core.

### Phase 3: Spectator Client & Feel Check (Agent $\rightarrow$ Human Gate 1)
* **Task:** Build the browser-based replay viewer (`viewer/`) and auto-render a 10-second MP4/GIF smoke test of a 6-bot match. Include a local keyboard-control hook for quick human playtesting.
* **Human Gate 1 (10 min):** Review the 10-second clip and playtest for 2 minutes. Adjust `data/game_constants.json` if movement, dash, or boomerang recall feels off before freezing physics for training.

### Phase 4: Competition SDK & Baseline (Agent)
* **Task:** Package the repo with `pyproject.toml` (plus GitHub Actions for `macos-arm64`, `win-amd64`, `linux-x86_64` wheels if using Rust/C++). Build a submission validator script (`scripts/validate_agent.py`) and a working PPO + self-play baseline training script with shaped rewards (kill bonus, hit bonus, survival bonus).
* **Exit Gate:** CI builds pass across all 3 OSes; baseline agent trains and passes `validate_agent.py` ($< 5\text{ms}$ inference).

### Phase 5: Training & Tournament Day (Friends + Runner)
* **Task:** Friends train and submit their 6 models. Run `scripts/run_tournament.py` on the Windows RTX 3080 PC to execute a multi-round bracket across all arenas, track leaderboard scores, and play back match replays in the browser spectator client.