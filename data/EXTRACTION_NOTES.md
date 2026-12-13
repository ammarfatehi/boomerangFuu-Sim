# Boomerang Fu — Phase 1 Ground-Truth Extraction Notes

> **STATUS: GROUND-TRUTH EXTRACTED**
>
> All constants in [`data/game_constants.json`](game_constants.json) and all 5 static arenas in [`data/arenas/`](arenas/) were extracted directly from *Boomerang Fu* (Steam App ID `965680`, Unity `2022.3.62f2`, **Mono** backend) by decompiling `Assembly-CSharp.dll` via `ilspycmd` and deserializing Unity binary assets/prefabs/scenes via `UnityPy` + `AssetRipper`.
>
> **Re-run extraction:**
> ```bash
> bash scripts/extract/decompile_and_rip.sh
> uv run --no-sync python scripts/extract/inspect_unity_assets.py
> uv run --no-sync python scripts/extract/extract_all.py
> uv run --no-sync python scripts/extract/validate_data.py
> ```

---

## 1. Coordinate System & Canonical Scale Normalization

- **Coordinate Plane:** **`XY`** (2D Unity Physics — `Physics2D`, `Collider2D`, `Vector2`, actors at `z = -0.25`, discs at `z = -0.75`).
- **Fixed Timestep (`TimeManager`):** `0.0166660007 s` (`60.002 Hz`), matching our `sim_hz = 60` (`dt = 1/60 s`).
- **Player Diameter World Scale (`D`):**
  - Source: `Player.prefab` root `Transform.localScale = (1.33, 1.33, 1.33)`, `CircleCollider2D.m_Radius = 0.66` (`Actor.Start()` line 600: `physicsColliderRadius = physicsCollider.radius * lossyScale.x`).
  - `physicsColliderRadius = 0.66 * 1.33 = 0.8778` Unity world units (`wu`).
  - **`player_diameter_world_units = D = 2 * 0.8778 = 1.7556 wu`.**
  - All lengths, radii, positions, velocities, and accelerations in `data/game_constants.json` and `data/arenas/*.json` are divided by `D = 1.7556` so `1.0 unit = 1 player diameter` (`player_radius = 0.5`).

### Collider Hierarchy Reference (`Player.prefab`, `Disc.prefab`, `Powerup.prefab`, `Explosion.prefab`)

| Prefab / Child GO | Unity Layer | Collider2D | Local Scale | World Radius / Reach (`wu`) | Normalized (`pd`) |
|---|---|---|---|---|---|
| `Player` (root) | `9: Player` | `CircleCollider2D(r=0.66)` | `1.33` | `0.8778` | `0.5000` |
| `Player/DamageCollider` | `12: PlayerDamage` | `CircleCollider2D(r=0.75)` | `1.0` (×1.33) | `0.9975` | `0.5682` |
| `Player/PickupCollider` | `13: PlayerPickup` | `CircleCollider2D(r=1.10)` | `1.0` (×1.33) | `1.4630` | `0.8333` |
| `Player/ShieldCollider` | `12: PlayerDamage` | `CircleCollider2D(r=1.40)` | `1.0` (×1.33) | `1.8620` | `1.0606` |
| `Player/MeleeCollider` | `11: PlayerMelee` | `PolygonCollider2D` (9 pts, `yOff=0.24`) | `(1.5, 1.9)` (×1.33) | max reach `3.3637`, `y∈[0.10,3.36]`, `|x|≤2.37`, span `174.6°` | reach `1.9160` |
| `Disc` (root, trigger) | `10: Projectile` | `CircleCollider2D(r=0.7125)` | `1.0` | `0.7125` | `0.4058` |
| `Disc` (wall CircleCast) | `Projectile.cs:37` | `projectileColliderRadius = 0.5f` | — | `0.5000` | `0.2848` |
| `Powerup` (root) | `14: Collectables` | `CircleCollider2D(r=0.666)` | `1.75` | `1.1655` | `0.6639` |
| `Explosion` (root) | `0: Default` | `CircleCollider2D(r=12.0)` | `1.0` | `radiusFinal = 12.0` | `6.8353` |

*(Note: `Physics2DSettings.m_QueriesHitTriggers = true`, `m_QueriesStartInColliders = false`, `m_Gravity = (0, 0)`.)*

---

## 2. Constant-by-Constant Provenance (`data/game_constants.json`)

| JSON Path | Value (`pd` / `s`) | Raw Unity Value | Source C# Class / Field & Serialized Asset |
|---|---|---|---|
| `meta.unity_version` | `"2022.3.62f2"` | `2022.3.62f2` | `globalgamemanagers` via `inspect_unity_assets.py` |
| `meta.source_fixed_delta_time` | `0.0166660007` | `0.0166660007` | `TimeManager["Fixed Timestep"]` |
| `meta.player_diameter_world_units` | `1.7556` | `2 * 0.66 * 1.33` | `Player.prefab` (`CircleCollider2D.m_Radius * localScale.x`) |
| `meta.coordinate_plane` | `"XY"` | 2D XY plane | `Actor.cs`, `Projectile.cs` (`Vector2`, `Physics2D`) |
| `movement.player_radius` | `0.5` | `0.8778 wu` | `Actor.physicsColliderRadius` |
| `movement.max_speed` | `8.4579` | `14.8486 wu/s` | 60 Hz steady state of `Actor.walkSpeed = 200`, `drag = 11`, `mass = 1` (unarmed `walkSpeedUnarmed = 230` → `17.0759 wu/s = 9.7265 pd/s`) |
| `movement.acceleration` | `93.0365` | `163.33 wu/s²` | Initial 60 Hz accel `200 * (1 - 11*dt)` (`Actor.cs:157,849`) |
| `movement.deceleration` | `93.0365` | `163.33 wu/s²` | Initial 60 Hz decel from `v_max` under `drag = 11` (`Actor.cs:88,849`) |
| `movement.turn_rate_rad_s` | `12.0` | `12f` | `Actor.turningSpeed = 12f` (`Quaternion.Slerp` rate, `Actor.cs:155,1494`) |
| `movement.charge_move_speed_multiplier` | `0.0` | `0f` | `Actor.aimSpeed = 0f` (`Actor.cs:169`, `Player.cs:1349`) |
| `dash.speed` | `33.0277` | `57.983 wu/s` | Peak dash speed from rest (`speedLimit*1.5 = 60 wu/s` impulse + `dashSpeed = 660` force + `drag = 11`, `Actor.cs:161,2164,2177`) |
| `dash.duration_s` | `0.2` | `0.2f` | `Actor.dashDuration = 0.2f` (`Actor.cs:163`) |
| `dash.cooldown_s` | `0.55` | `0.55f` | `Actor.dashCooldown = 0.55f` (`Actor.cs:165`) |
| `dash.invulnerable_duration_s` | `0.2` | `IsDashing` (`0.2f`) | `Actor.OnDamageColliderTriggered` (`if (IsDashing) return;`, `Actor.cs:1625`) |
| `dash.crosses_water` | `true` | `!IsDashing` | `Actor.FixedUpdate` line 684 (`if (!IsDashing && ...) StartFall()`) |
| `dash.velocity_curve` | 7 pts (`1.0→0.3806`) | Simulated 60 Hz | Exact 60 Hz `Actor.Dash()` + `CalculateDash()` + `MoveActor()` profile (exact travel `9.455 wu = 5.385 pd`, matching `Actor.dashDistanceInvulnerable = 9.45 wu`) |
| `slash.range` | `1.916` | `3.3637 wu` | `Player.prefab` → `MeleeCollider` `PolygonCollider2D` max forward distance |
| `slash.arc_angle_deg` | `174.6` | `-87.4° .. +87.3°` | `Player.prefab` → `MeleeCollider` `PolygonCollider2D` vertex angular span |
| `slash.windup_s` | `0.0` | `0f` | `Actor.Attack()` enables `meleeCollider` immediately (`IsAttacking = true`) |
| `slash.active_s` | `0.2` | `0.2f` | `Actor.attackDuration = 0.2f` (`Actor.cs:243,2584`) |
| `slash.recovery_s` | `0.3` | `0.5 - 0.2 = 0.3f` | `Actor.lungeCooldownDuration = 0.5f` minus `attackDuration = 0.2f` (`Actor.cs:247`) |
| `slash.cooldown_s` | `0.66` | `0.66f` | `Actor.attackCooldownDuration = 0.66f` (`Actor.cs:245`) |
| `slash.lunge_speed` | `18.9285` | `33.23 wu/s` | Peak lunge velocity (`speedLimit*0.66 = 26.4` impulse + `lungeSpeed = 800 * CubicIn` over `0.1125s`, `Actor.cs:185,249,2460,2591`) |
| `slash.parry_deflect_speed_multiplier` | `1.5` | `StartFreeform(2000f)` / `aimPower=1` | `Projectile.cs:607` (clamps enemy disc to `speedLimit`); `Disc.cs:1195` (sets own disc `aimPower = 1`, `1.5×` speedLimit) |
| `slash.parry_stun_or_hitstop_s` | `0.25` | `0.25f` | `Actor.OnMeleeColliderTriggered` (`TimeKeeper.FreezeFrame(0.25f)`, `Actor.cs:1878,1892`) |
| `boomerang.radius` | `0.4058` | `0.7125 wu` | `Disc.prefab` `CircleCollider2D.m_Radius` (wall CircleCast uses `0.5 wu = 0.2848 pd`) |
| `boomerang.pickup_radius` | `1.2392` | `2.1755 wu` | Sum of `PickupCollider (1.4630 wu) + Disc (0.7125 wu)` trigger overlap distance |
| `boomerang.tap_throw_speed` | `25.6323` | `45.0 wu/s` | `Projectile.OnEnable(): speedLimit = 45f`, `Disc.prefab: speedLimit = 45` |
| `boomerang.max_charge_throw_speed` | `38.4484` | `67.5 wu/s` | `Disc.StartThrow(): speedLimit += speedLimit * aimPower * 0.5f` (`Disc.cs:885`) |
| `boomerang.min_charge_time_s` | `0.1` | `0.1f` | `Actor.aimStartTime = 0.1f` (`Actor.cs:251`) |
| `boomerang.max_charge_time_s` | `1.0` | `0.1 + 0.9 = 1.0f` | `Actor.aimStartTime (0.1) + Player.prefab aimDuration (0.9)` (`Actor.cs:281,2517`) |
| `boomerang.flight_deceleration` | `32.0936` | `drag = 2.8/s` | Effective linear decel in `Movement.Free` from tap end speed to `10 wu/s` (`Disc.cs:588`, `Projectile.cs:55`) |
| `boomerang.min_lethal_speed` | `5.6961` | `10.0 wu/s` | `Disc.FixedUpdate`: transitions `Free → Dropped` (and `Projectile → Collectables` layer) at `vel < 10 wu/s` (`Disc.cs:588`) |
| `boomerang.drop_speed_threshold` | `5.6961` | `10.0 wu/s` | Same threshold (`Disc.cs:588`) |
| `boomerang.max_wall_bounces` | `12` | No hard cap | Real game has no bounce counter; `67.5 * 0.8^9 < 10.0 wu/s`, so `12` matches unbounded decay |
| `boomerang.wall_bounce_restitution` | `0.8` | `0.8f` | `Disc.prefab` & `Disc.OnEnable(): bounciness = 0.8f` (`Disc.cs:196`) |
| `boomerang.curve_steering_rate_rad_s` | `7.037` | `316.67 / 45.0` | Max angular turn rate from `Disc.ApplySpin` at `|spinAngle| = 90°`: `(throwSpeed/mass) / speedLimit_tap` (`Disc.cs:981-1005`) |
| `boomerang.recall_acceleration` | `180.3752` | `316.67 wu/s²` | `throwSpeed / mass = 190 / 0.6` (`Disc.CalculateReturn` / `CalculateRetrieve`, `Disc.cs:1014-1042`) |
| `boomerang.recall_max_speed` | `25.6323` | `45.0 wu/s` | `Projectile.speedLimit = 45f` (or `67.5 wu/s` if thrown fully charged) |
| `boomerang.recall_homing_turn_rate_rad_s` | `12.0` | `Lerp(..., dt*60)` | Thrust direction snaps to owner (`dt*60 = 1.0`) while velocity turns under `180.38 pd/s²` + `drag = 2.8` |
| `boomerang.friendly_fire_self_delay_s` | `0.1` | `4.5 wu / 45 wu/s` | `Projectile.OnEnable(): minDistanceFromOwner = 4.5f` (`2.563 pd`, `Projectile.cs:119,193`) |
| `boomerang.flies_over_water` | `true` | `IsDroppedInHazard()` | `Disc.cs:1266` — discs only float/drop in water when `Dropped` or slow `Free (<15 wu/s)` |
| `boomerang.orbit_charge_radius` | `5.6961` | `10.0 wu` | `Disc.Update()` proximity gate for Stage 1 orbit charge (`Vector2.Distance(DiscOwner, disc) < 10f`, `Disc.cs:405-417`) |
| `boomerang.orbit_shield_radius` | `2.848` | `5.0 wu` | `Disc.Update()` tighter proximity gate for Stage 2 free shield (`orbitIsCharged && dist < 5f`, `Disc.cs:421-430`) |
| `boomerang.orbit_duration_s` | `1.0` | `1.0f` | `Disc.orbitDuration = 1f` (`Disc.cs:55`, hardcoded; `Disc.prefab:494` `orbitIsCharged: 0`) |
| `boomerang.orbit_shield_duration_s` | `2.0` | `orbitDuration * 2f` | `Disc.Update()` cumulative threshold `orbitTimer > orbitDuration * 2f` calling `DiscOwner.StartShield(IsGoldenDisc)` (`Disc.cs:425-427`, `Player.cs:3054-3065`) |
| `boomerang.orbiter_launch_speed` | `34.1764` | `60.0 wu/s` | `Disc.TriggerOrbiter()` tangential launch speed cap (`speedLimit = 60f`, `Disc.cs:1084-1097`, triggered via `Player.TriggerDisc()`, `Player.cs:1772-1799`) |
| `combat.kill_hitstop_s` | `0.1` | `0.1f` | `Player.Die()` line 3680 (`TimeKeeper.FreezeFrame(0.1f)`) |
| `combat.water_kills_player` | `true` | `StartFall() → Die(fall)` | `Actor.cs:686,1993` (`fallDuration = 0.66s` water / `0.74s` cliff, `fallAffordance = 0.33s`) |
| `combat.self_boomerang_can_kill` | `false` | `component.owner != this` | `Actor.OnDamageColliderTriggered` line 1632 |
| `powerups.max_stacked` | `3` | `3` | `Player.maxActivePowerups = 3` (FIFO eviction via `powerupHistory`, `Player.cs:231,2981`) |
| `powerups.max_books_on_map` | `1` | `1` | `LevelManager.maxSpawnedPowerups = 1` (`LevelManager.cs:107`) |
| `powerups.book_pickup_radius` | `1.4972` | `2.6285 wu` | Sum of `PickupCollider (1.4630 wu) + Powerup (1.1655 wu)` trigger overlap |
| `powerups.book_spawn_interval_s` | `3.2` | `8 / (5 * 0.5) = 3.2s` | `LevelManager.InitNewLevel()` line 478 for 6 players (randomized `1.0–1.5×`) |
| `powerups.book_initial_spawn_delay_s` | `2.112` | `0.66 * 3.2 = 2.112s` | `LevelManager.StartSpawningPowerups()` line 603 |
| `powerups.shield.*` | `1 hit`, `0.85s`, `blocks_water=false` | `1`, `0.85f` | `Player.StartShield():3057`, `Player.ShieldTakesDamage():2466` (`TemporaryInvulnerability(0.85f)`) |
| `powerups.caffeinated.*` | `1.4×` move, `0.6×` dash CD, `0.66×` slash CD, `1.0×` charge | `1.4f`, `0.6f`, `0.66f`, `1.0f` | `Player.cs:1345,1404-1406,2117` (`PowerupType.MoveFaster`; also `dashForce *= 1.25f`, `dashTimer = 0.2*dur`) |
| `powerups.extra_boomerang.max_boomerangs` | `2` | `2` | `Player.cs:2643,2960` (`PowerupType.ExtraDisc`) |
| `powerups.explosive.*` | `r=6.8353`, `fuse=1.33s`, `detonates_on_recall=false`, `kills_owner=true` | `radiusFinal=12.0 wu`, `explosiveTimer=1.33s` | `Explosion.prefab` (`radiusFinal: 12`, `explosionDuration: 0.8`, `fadeDuration: 0.1`), `Grenade.prefab` (`explosiveTimer: 1.33`), `Disc.cs:292-297`, `Actor.cs:1748` |
| `powerups.dash_through_walls.*` | `1.0×` speed, `1.0×` dur, `clearance=6.0` | Dynamic extension | `Player.cs:1412-1445` (disables `obstacleLayer`, resets `dashTimer = 0.4 * dashDuration` if still overlapping wall at end) |
| `competition_rules.*` | `6 players`, `SD=45s`, `shrink=1.9936 pd/s`, `min_r=2.848 pd`, `cap=75s` | Competition override (`45s`/`75s`); `LevelManager` shrink `7 wu/s` width → `1.9936 pd/s`, `10 wu` width → `2.848 pd` | Competition spec overrides `MatchSettings.suddenDeathTime` (real game default `120s`) to `45.0s` + `75.0s` cap; shrink rate & min radius extracted from `LevelManager.cs:49-53` |

---

## 3. Extracted Real Flat Static Arenas (`data/arenas/*.json`)

All 80 gameplay scenes (`level2`..`level81`) were programmatically audited for dynamic scripts (`MovingObstacle*`, `MovingFloor*`, `Switch`, `Teleportal`, `Manhole`, `FallingFloor`, `TrapFloor`, `Trap`, `SinkWhenStoodOn`, `RotatingObstacleController`, `WobbleGround`, `TempHazard`), `isFallingApart`, `isTutorialLevel`, and `WetFloor` (layer 26 ice). Hide-and-Seek prop roots (`Level.hideAndSeekPropRoots`) and inactive GameObjects were excluded exactly as `Level.Init()` does in Deathmatch mode.

In *Boomerang Fu* (`LevelManager.IsPointOnHazard`), lethal water/cliffs are defined as the **complement of `Floor` colliders (layer 16)** inside `Level.box`. Our extractor computes `Bounds \ Union(Floor)` on a `0.08 pd` grid, traces exact connected contours, and simplifies them with Ramer-Douglas-Peucker (`eps = 0.116 pd`) into crisp OBBs/polygons. Power-up spawn points are sampled deterministically using `LevelManager.IsSpawnPointClear` (`3.0 wu = 1.709 pd` clearance from walls, hazards, and bounds).

The 3 dev placeholder arenas (`bamboo_courtyard.json`, `stone_temple.json`, `island_bridge.json`) were removed and replaced by **5 real, clean, flat, static 6-player arenas**:

| Arena ID | Display Name | Source Unity Scene | Size (`pd`) | Solid Walls | Breakable Props | Lethal Hazards | Spawns (P / Book) | Selection Rationale |
|---|---|---|---|---|---|---|---|---|
| `rooms` | Rooms | `Assets/Scenes/LevelRooms.unity` | `30.2 × 27.9` | 40 | 0 | 2 `water` ponds | 6 / 8 | Iconic base-game indoor corridor/room layout + 2 symmetrical side water ponds (0 dynamic scripts, 0 wet floor) |
| `temple` | Temple | `Assets/Scenes/LevelTemple.unity` | `45.6 × 29.6` | 111 | 0 | 0 | 6 / 8 | Iconic base-game symmetrical temple with enclosed perimeter & stone pillars; pure LOS & ricochet duel arena |
| `crate_yard` | Crate Yard | `Assets/Scenes/LevelCrate.unity` | `27.3 × 27.3` | 26 | 35 (`crate`) | 0 | 6 / 8 | Tight square arena with symmetric central blocks and 35 destructible crates that dynamically open sightlines |
| `pinball` | Pinball | `Assets/Scenes/LevelPinball.unity` | `35.3 × 29.0` | 59 | 8 (`crate`/`pot`) | 0 | 6 / 8 | Classic base-game circular bumper & angled-cliff ricochet arena (`Level.box` rotated 180°, normalized upright) |
| `toaster` | Toaster | `Assets/Scenes/LevelToaster.unity` | `43.3 × 29.6` | 29 | 7 (`pot`) | 6 `water` trenches | 6 / 8 | Classic base-game multi-zone arena separated by 6 crisp rectangular/beveled lethal water trenches & cover walls |

### 3.1 Visual Object Tag Vocabulary (`solid_walls[*].tag`, `breakable_props[*].kind`)

Every collider in `data/arenas/*.json` is classified from its full Unity Transform parent hierarchy (resolving generic child names like `ObstacleCollider`, `Collider`, and `Wall` to their true parent prefab such as `StoneLantern`, `GrassVase`, `RoyalTempleGate`, `RoyalTempleShade`, or `TerrainColliders/Wall`). Perimeter walls retain the `perimeter_` prefix so `sim_core`'s `is_perimeter` invariant is preserved identically (`LevelRooms` wall `IoU = 1.0000`, water `IoU = 1.0000`):

- **`rooms` (40 walls, 0 props, 2 water ponds):** `stone_wall` (`25`, OBB — `Cracked_StoneWall_*`), `rock_mesa` (`9`: 7 OBB + 2 poly — `Mountain_Cliff_*`), `tree_birch` (`4` + `1` `perimeter_tree_birch`, circle), `stone_lantern` (`1`, OBB — `StoneLantern/ObstacleCollider`), `water` (`2` poly ponds).
- **`crate_yard` (26 walls, 35 props, 0 hazards):** `rock_mesa` (`14`: 7 OBB + 7 poly — `Jungle_Village_Rock_*`), `perimeter_rock_mesa` (`11`: 8 OBB + 3 poly), `bush` (`1`, circle — `Jungle_Shrub_Orange_02`); breakables: `crate` (`35`, OBB — `Wood_Crate`).
- **`pinball` (59 walls, 8 props, 0 hazards):** `bumper` (`13`, poly — interior `Mountain_Plateau_*` & `Mountain_Cliff_03`), `perimeter_cliff_rim` (`26`: 7 OBB + 19 poly), `perimeter_stone_wall` (`8`, OBB — `Cracked_StoneWall_01`), `bamboo` (`9`, circle — `Bamboo_02/03/04`), `flag_pole` (`2`, OBB — `RoyalFlag`), `perimeter_pot` (`1`, poly — `GrassVase/ObstacleCollider`); breakables: `crate` (`6`, OBB), `pot` (`2`, circle).
- **`temple` (111 walls, 0 props, 0 hazards):** `stone_wall` (`70`, OBB — `RoyalTempleWall_*`, `RoyalTempleGate/Collider`, `RoyalTempleShade_*/Collider`, `RoyalTempleGardenBedPiece_*`), `rock_mesa` (`17`: 15 OBB + 2 poly — `Village_Rock_*`), `garden_bed` (`9`, OBB — `GardenBedGrass`), `stone_pillar` (`4`, OBB — `RoyalTempleTower`), `statue` (`4`, OBB — `GiantStatue_Fork/Knife`, `Plinth_Boomerang`), `perimeter_cliff_rim` (`3`, poly — `Cliff_Autumn_*`), `tree_green` (`3`, circle — `Tree_Fluffy_Green_*`), `flag_pole` (`1`, circle).
- **`toaster` (29 walls, 7 props, 6 water trenches):** `stone_wall` (`16` + `2` `perimeter_stone_wall`, OBB — `TerrainColliders/Wall`), `flag_pole` (`6`: 4 circle `PoleForBunting_A` + 2 OBB `RoyalFlag`), `tree_yellow` (`3` + `1` `perimeter_tree_yellow`, circle — `Tree_Fluffy_Yellow_*`), `statue` (`1`, OBB — `RoyalToasterKing`); breakables: `pot` (`7`, circle — `Pottery_01/03/04`); hazards: `water` (`6`: 3 OBB + 3 poly).

---

## 4. Mechanics & Formula Delta vs Current Sim (`sim_core/src/sim.rs`)

> **ACTION ITEM FOR `@sim-core`:** Do NOT just load the new `data/game_constants.json` numbers into the old placeholder formulas. Playtesting showed both **character movement** and **boomerang physics** felt off because `sim_core/src/sim.rs` used placeholder equations (linear accel/decel, moving while charging, straight-line non-returning boomerangs, continuous mid-flight curve steering, hard 3-bounce cap, instant-impact explosives). Port the exact real *Boomerang Fu* 60 Hz equations below into `sim_core/src/sim.rs`!

All equations below are given in **normalized player-diameter units** (dividing Unity world lengths/velocities/forces by `D = 1.7556`), at `dt = 1/60 s`.

### 4.1 Character Movement & Feel (`Actor.cs`, `Player.cs`)

#### A. Core Force + Multiplicative Drag Integration (Replaces Linear Accel/Decel Clamping)
In `Actor.FixedUpdate()` (`Actor.cs:844-897`) and `Player.GetMoveSpeed()` (`Player.cs:1335-1373`):
```rust
// Constants in normalized player-diameter units (divided by D = 1.7556):
const WALK_FORCE_ARMED: f32   = 200.0 / 1.7556; // 113.9212 pd/s² -> terminal 8.4579 pd/s
const WALK_FORCE_UNARMED: f32 = 230.0 / 1.7556; // 131.0093 pd/s² -> terminal 9.7265 pd/s (+15% faster when disarmed!)
const ACTOR_DRAG: f32         = 11.0;           // 1/s
const SPEED_LIMIT: f32        = 40.0 / 1.7556;  // 22.7842 pd/s (2x = 45.5685 pd/s while dashing)
const TURN_SLERP_RATE: f32    = 12.0;           // Actor.turningSpeed = 12f
const AIM_MOVE_LAG_DUR: f32   = 0.5;            // Actor.aimMoveLagDuration = 0.5f

// Per 60 Hz tick (in ApplyForces() -> MoveActor()):
// 1. Determine walk force:
let mut move_force = if player.boomerangs_held == 0 { WALK_FORCE_UNARMED } else { WALK_FORCE_ARMED };
if player.has_caffeinated() { move_force *= 1.4; }
if player.is_aiming {
    move_force = 0.0; // CRITICAL: aimSpeed = 0f! Player plants feet while charging throw!
} else if player.aim_move_lag > 0.0 {
    player.aim_move_lag = (player.aim_move_lag - dt / AIM_MOVE_LAG_DUR).max(0.0);
    // EaseOut(t) = sin(pi/2 * t); ramps smoothly back up from 0 -> move_force over 0.5s
    let lag_eased = (std::f32::consts::FRAC_PI_2 * player.aim_move_lag).sin();
    move_force *= 1.0 - lag_eased;
}
if player.retrieve_charge > 0.0 {
    move_force = 0.0; // retrieveSpeed = 0f: player plants feet while telekinetically pulling disc
}
if player.can_walk && !player.is_lunging && !player.is_stunned {
    vx += input_x * move_force * dt;
    vy += input_y * move_force * dt;
}

// 2. Multiplicative drag & speed cap (MoveActor() lines 847-866):
let drag_mult = (1.0 - ACTOR_DRAG * dt).clamp(0.0, 1.0); // ~0.8167 per tick at 60 Hz
vx *= drag_mult;
vy *= drag_mult;
let cap = if player.is_dashing { SPEED_LIMIT * 2.0 } else { SPEED_LIMIT };
clamp_magnitude(&mut vx, &mut vy, cap);

// 3. Facing rotation (RotateSmoothlyTo lines 1490-1495):
// Exponential slerp rather than linear clamp:
if player.can_rotate && !player.is_lunging && move_mag > 0.05 {
    let diff = wrap_angle(target_angle - player.facing);
    player.facing = wrap_angle(player.facing + diff * (dt * TURN_SLERP_RATE).clamp(0.0, 1.0));
}
```
**Delta vs current `sim.rs`:**
- Old `sim.rs` used linear acceleration/deceleration (`dv.clamp(max_dv)`) and allowed moving at `45%` speed while charging.
- Real *Boomerang Fu* has snappy exponential acceleration (`90%` speed in `0.18s`), smooth weighty slide-to-stop (`drag = 11.0`, `10%` speed in `0.20s`), **+15% movement speed when disarmed**, **complete foot-plant (`aimSpeed = 0`) while aiming/charging or recalling**, and a `0.5s` `aimMoveLag` ramp back up after releasing a throw!

#### B. Dash Mechanics & Post-Dash Commitment (`Actor.Dash`, `CalculateDash`, `CooldownDash`, `Player.Dash`)
```rust
const DASH_FORCE: f32    = 660.0 / 1.7556; // 375.9398 pd/s²
const DASH_DURATION: f32 = 0.20;           // IsDashing = true & invulnerable & crosses water
const DASH_COOLDOWN: f32 = 0.55;           // 0.33s when Caffeinated (* 0.6)

// On Dash() trigger (Actor.cs:2143-2168, Player.cs:1402-1416):
player.dash_dir = if move_mag > 0.05 { normalized(input) } else { facing_vec };
player.facing = atan2(dash_dir.y, dash_dir.x); // RotateSnapTo(dashDirection)
player.can_walk = false;
player.can_rotate = false;
player.can_dash = false;
player.is_dashing = true;
player.dash_timer = if caffeinated { DASH_DURATION * 0.2 } else { 0.0 };
player.dash_force = if caffeinated { DASH_FORCE * 1.25 } else { DASH_FORCE };
player.dash_cd = if caffeinated { DASH_COOLDOWN * 0.6 } else { DASH_COOLDOWN };
// Instant velocity impulse added to current velocity:
vx += SPEED_LIMIT * 1.5 * dash_dir.x; // +34.1764 pd/s!
vy += SPEED_LIMIT * 1.5 * dash_dir.y;

// Each 60 Hz tick in CalculateDash() (Actor.cs:2171-2200, Player.cs:1427-1447):
if player.dash_timer < DASH_DURATION {
    let t = (player.dash_timer / DASH_DURATION).clamp(0.0, 1.0);
    let ease_in = 1.0 - (std::f32::consts::FRAC_PI_2 * t).cos();
    let force = player.dash_force * (1.0 - ease_in);
    player.dash_timer += dt;
    vx += dash_dir.x * force * dt;
    vy += dash_dir.y * force * dt;
} else if player.is_dashing {
    // Dash Through Walls extension (Player.cs:1431-1444):
    if player.has_dash_through_walls() && overlaps_interior_wall(pos, 0.3 / 1.7556) {
        player.dash_timer = DASH_DURATION * 0.4; // keep phasing until cleanly out of wall!
        if player.dash_cd < player.dash_timer { player.dash_cd = DASH_DURATION; }
    } else {
        player.is_dashing = false;
    }
}

// CooldownDash() (Actor.cs:2202-2223):
// Because dashCooldownMoveThreshold == 0.0, can_walk & can_rotate remain FALSE during the
// entire 0.55s dashCooldown (0.20s active dash + 0.35s coast slide), UNLESS canceled by Attack()!
if player.dash_cd > 0.0 {
    player.dash_cd -= dt;
    if player.dash_cd > 0.0 {
        player.can_walk = false;
        player.can_rotate = false;
    } else {
        player.dash_cd = 0.0;
        player.can_walk = true;
        player.can_rotate = true;
        player.can_dash = true;
    }
}
```
- **Dash-Slash Cancel (`Actor.Attack()` line 2578):** Pressing Slash while `IsDashing` calls `StopDash()` and immediately transitions into a Melee Slash lunge!
- **Dash-Slam Collision (`Actor.CollisionEnter2D()` lines 1191-1218):** Dashing into a non-dashing player knocks them back (`dashSpeed * 0.5` pushback, `0.19s` push, `0.40s` stun) and cuts the dasher's velocity to `0`. Two dashing players colliding bounce off each other (`0.66s` stun).

#### C. Melee Slash & Lunge (`Actor.Attack`, `CalculateLunge`, `CooldownAttack`, `MeleeCollider`)
```rust
const LUNGE_FORCE: f32     = 800.0 / 1.7556; // 455.6847 pd/s²
const LUNGE_DURATION: f32  = 0.1125;         // 7 ticks
const LUNGE_LOCK_DUR: f32  = 0.50;           // can_walk=false, can_rotate=false during lunge cooldown
const ATTACK_ACTIVE: f32   = 0.20;           // meleeCollider.enabled = true immediately (0 windup!)
const ATTACK_COOLDOWN: f32 = 0.66;           // 0.15s reset after parry; 0.05-0.10s after disc catch

// On Attack() (Actor.cs:2565-2616):
// Requires HasDiscs > 0 (Note: real game has unarmed Disarm push when HasDiscs == 0, optional for sim)
// Instant burst + forward lunge:
vx += SPEED_LIMIT * 0.66 * lunge_dir.x; // +15.0376 pd/s
vy += SPEED_LIMIT * 0.66 * lunge_dir.y;
// Each tick while lunge_timer > 0:
let u = (lunge_timer / LUNGE_DURATION).clamp(0.0, 1.0);
let force = LUNGE_FORCE * (u * u * u); // Easing.CubicIn
vx += lunge_dir.x * force * dt;
vy += lunge_dir.y * force * dt;
lunge_timer -= dt;
```
- **Hitbox:** Forward semicircle `MeleeCollider` (`range = 1.916 pd`, `arc = 174.6°`, LOS-checked against `obstacleLayer`).
- **Dual-slash with Extra Boomerang:** `attacksLeft = HasDiscs` (`Player.cs:1216`) — holding 2 boomerangs allows 2 rapid slashes before the `0.66s` attack cooldown!
- **Parry (`Actor.OnMeleeColliderTriggered` lines 1850-1895 & `Projectile.OnTriggerEnter2D` lines 585-626):**
  - Enemy boomerang: bounces away and calls `StartFreeform(speedBoost = 2000f)` -> velocity slams to `speedLimit` (`25.63` or `38.45 pd/s`), parrier's `attackCooldownTimer` resets to `0.15s`, `0.25s` hitstop (and if enemy disc was fully charged `aimPower >= 1`, parrier gets knocked back with `0.8s` stun).
  - Own boomerang: resets into a full-power throw (`aimPower = 1.0`, `StartThrow(reset: true)` -> `38.45 pd/s`)!
  - Melee-vs-Melee clash: both players cancel lunge and bounce back (`0.4s` stun).

---

### 4.2 Boomerang Physics & Feel (`Projectile.cs`, `Disc.cs`, `Player.cs`)

This is the **single biggest behavioral delta** between current `sim.rs` and real *Boomerang Fu*:

#### A. Charge Curve (`Player.Aim`, `Actor.Aim`)
- Holding throw for `< 0.10s` (`aimStartTime`): tap throw (`aimPower = 0.0`).
- Holding throw from `0.10s` to `1.00s` (`aimDuration = 0.90s`):
  ```rust
  let t = ((aim_timer - 0.10) / 0.90).clamp(0.0, 1.0);
  let aim_power = 1.0 - (std::f32::consts::FRAC_PI_2 * t).cos(); // Easing.EaseIn(t)
  ```
- **Pre-Release Flick Curve (`spinAngle`):** While `aimTimer > 0.05s`, `Player.FixedUpdate` keeps a 10-frame (`0.167s`) ring buffer `rotationQueue` of normalized stick direction. On throw release (`Player.cs:1679-1688`):
  ```rust
  spin_angle_deg = clamp(signed_angle_deg(last_input_move, rotation_queue.oldest()), -90.0, 90.0);
  ```

#### B. Outbound Throw (`Movement.Throwing`) → Automatic Return (`Movement.Returning`)!
```rust
const DISC_THROW_FORCE: f32 = 190.0 / 1.7556; // 108.2251 pd/s² (mass = 0.6 -> 180.3752 pd/s² accel!)
const DISC_MASS: f32        = 0.6;
const DISC_DRAG: f32        = 2.8;            // 1/s
const DISC_BOUNCE: f32      = 0.8;            // wall restitution
const DISC_DROP_SPEED: f32  = 10.0 / 1.7556;  // 5.6961 pd/s
const DISC_BASE_LIMIT: f32  = 45.0 / 1.7556;  // 25.6323 pd/s

// On StartThrow() (Disc.cs:869-914):
let speed_limit    = DISC_BASE_LIMIT * (1.0 + 0.5 * aim_power); // 25.63 pd/s (tap) .. 38.45 pd/s (full)
let throw_duration = 0.45 - 0.15 * aim_power;                   // 0.45s (tap) .. 0.30s (full)
let throw_strength = DISC_THROW_FORCE * (1.0 + aim_power);      // 108.23 .. 216.45
// Initial velocity burst + inherit owner velocity:
let init_spd = (throw_strength / DISC_MASS * dt) * 9.0;         // 27.06 .. 54.11 (clamped to speed_limit on Move)
vx = throw_dir.x * init_spd + owner.vx;
vy = throw_dir.y * init_spd + owner.vy;

// Each 60 Hz tick in Movement.Throwing (Projectile.cs:357-367):
if throw_timer < throw_duration {
    throw_timer += dt;
    let ease_in = 1.0 - (std::f32::consts::FRAC_PI_2 * (throw_timer / throw_duration).min(1.0)).cos();
    let f = throw_strength * (1.0 - ease_in);
    vx += throw_dir.x * (f / DISC_MASS) * dt;
    vy += throw_dir.y * (f / DISC_MASS) * dt;
} else {
    // EndThrow() (Disc.cs:916-940):
    if explosive {
        start_freeform(); // Explosive discs DO NOT return!
    } else {
        // NORMAL BOOMERANG AUTOMATICALLY RETURNS TO OWNER!
        can_collide_with_owner = true;
        state = Returning;
        return_timer = 0.0;
    }
}

// Each 60 Hz tick in MoveProjectile() (ALL states):
vx *= (1.0 - DISC_DRAG * dt).clamp(0.0, 1.0); // ~0.9533 per tick
vy *= (1.0 - DISC_DRAG * dt).clamp(0.0, 1.0);
clamp_magnitude(&mut vx, &mut vy, speed_limit);
```
**Look at the authentic boomerang apex/hover feel this creates naturally:**
- During `0.00s..0.45s` (`Throwing`), outbound thrust eases down to `0` (`1 - EaseIn(t)`), reaching `~11.6 pd` (`20.4 wu`) outbound.
- At `t = 0.45s` (`EndThrow`), it switches to `Returning`, where return thrust ramps UP from `0 → DISC_THROW_FORCE` via `EaseIn(return_timer / throw_duration)` (`Disc.CalculateReturn`, lines 1014-1030):
  ```rust
  let return_dir = normalize(owner_pos - disc_pos);
  let f = if return_timer < throw_duration {
      return_timer += dt;
      DISC_THROW_FORCE * (1.0 - (std::f32::consts::FRAC_PI_2 * (return_timer / throw_duration)).cos())
  } else {
      DISC_THROW_FORCE
  };
  vx += return_dir.x * (f / DISC_MASS) * dt;
  vy += return_dir.y * (f / DISC_MASS) * dt;
  ```
- Because outbound forward velocity decelerates against growing return thrust, the boomerang **briefly stalls/hovers at its apex** and then **whips smoothly back into the owner's hand** — the signature *Boomerang Fu* feel!

#### C. Curve Spin (`Disc.ApplySpin`, lines 981-1005)
If `spin_angle_deg != 0` and the disc has not bounced yet (`is_spinning == true`):
```rust
spin_timer += dt;
let switch_t = throw_duration * 1.2;
let mag_force = DISC_THROW_FORCE * (spin_angle_deg.abs() / 90.0);
let cur_speed = hypot(vx, vy);
// Perpendicular to throw_dir (outbound) or return_dir (returning):
let perp = if spin_timer <= switch_t {
    rotate_deg(throw_dir, -spin_angle_deg.signum() * 90.0)
} else {
    rotate_deg(return_dir, spin_angle_deg.signum() * 90.0)
};
let ramp = if spin_timer < switch_t {
    let u = spin_timer / switch_t - 1.0;
    1.0 + u * u * u // Easing.CubicOut
} else { 1.0 };
vx += perp.x * (mag_force * ramp / DISC_MASS) * dt;
vy += perp.y * (mag_force * ramp / DISC_MASS) * dt;
clamp_magnitude(&mut vx, &mut vy, cur_speed); // preserves speed magnitude (pure curve!)
```
*(Optional aim-assist: `Disc.ApplyHoming()` adds subtle homing within `7.0 wu = 3.99 pd` and `dot > 0.75` during `Throwing`; for competitive AI parity, keeping `ApplyHoming` disabled or opt-in is recommended.)*

#### D. Wall Ricochet, `Movement.Free`, and Floor Drop (`Projectile.Bounce`, `Disc.Bounce`, `Disc.FixedUpdate`)
- **No `max_wall_bounces` limit!** Every wall impact reflects velocity with `bounciness = 0.8` (`velocity = reflect(v, n) * 0.8`), disables `is_spinning`, and enables `can_collide_with_owner = true`.
- **If bouncing while `Throwing`:** `throw_dir = normalize(velocity)` and `throw_timer = max(0, throw_timer - 0.01)` so it keeps curving/driving along its bank-shot vector!
- **If bouncing while `Returning`** (with `dot(return_dir, pre_bounce_dir) > 0.01`): transitions to **`Movement.Free`** (does NOT magically ghost through walls!).
- **In `Movement.Free`:** `free_strength` starts at `vel * 0.8` and decays via `free_strength = lerp(free_strength, 0, 20 * dt)`, plus `drag = 2.8`. Once `speed < 10.0 wu/s (5.6961 pd/s)`, it transitions to **`Movement.Dropped`** (non-lethal collectible on the ground).

#### E. Telekinetic Recall Pull (`Player.Aim` lines 1829-1847 & `Disc.CalculateRetrieve` lines 1032-1042)
- Holding `throw_hold` while unarmed (or `aim_timer == 0` with thrown discs out) charges `retrieve_charge` at `dt / 4.0` up to `1.4` (`retrieveChargeDuration = 4.0s`) while `retrieveSpeed = 0` (feet planted).
- Every tick while `retrieve_charge > 0`, ALL owned non-squished discs (including `Dropped` discs!) receive pull force toward owner:
  ```rust
  let u = (retrieve_charge - 1.0);
  let quart_out = 1.0 - u * u * u * u;
  let factor = (quart_out - 0.2).clamp(0.0, 1.0);
  let dir = normalize(owner_pos - disc_pos);
  vx += dir.x * (DISC_THROW_FORCE * factor / DISC_MASS) * dt;
  vy += dir.y * (DISC_THROW_FORCE * factor / DISC_MASS) * dt;
  ```
- **Relift from ground (`Disc.cs:638-642`):** When a `Dropped` disc is pulled past `22.5 wu/s` (`12.816 pd/s`) with `retrieve_charge > 0.1`, it snaps back into `Movement.Returning` and becomes **lethal again**!
- **Wall collisions stay ACTIVE during `Returning` and `Retrieve`!** Recalling discs bounce/slide along walls rather than flying over them!

#### F. Catching & Self-Safety (`Projectile.cs:119,193`, `Player.cs:2481-2542`)
- `can_collide_with_owner` starts `false` and flips `true` as soon as `dist(disc, owner) > 4.5 wu (2.563 pd)` OR on first wall bounce OR on `StartReturn()`.
- Own boomerang NEVER kills owner (`Actor.cs:1632`); when `can_collide_with_owner == true` and `dist <= pickup_radius (1.2392 pd)`, owner catches it cleanly (`attackCooldownTimer` briefly set to `0.05-0.10s`).
- If owner dies, thrown discs switch to `Movement.Free` → `Dropped` and become public after `1.0s` (`Disc.BecomePublic`).

#### G. Boomerang Orbit → Free Shield & Orbital Throw (`Disc.cs:53-57,405-435,1084-1097`, `Player.cs:1772-1799,3054-3065`, `Disc.prefab:494`)
- **Fields:** `Disc.orbitTimer` (private, `0f`), `Disc.orbitDuration = 1f` (private hardcoded, no prefab override), `Disc.orbitIsCharged` (`Disc.prefab:494` default `0`). Reset to `0f` / `false` on `Init()` (`Disc.cs:230`), `StartThrow()` (`Disc.cs:873`), and whenever the proximity/returning precondition breaks (`Disc.cs:433-434`).
- **2-Stage Proximity Timer (`Disc.Update()`, `Disc.cs:405-435`) — NO angle/revolution counter:**
  ```rust
  const ORBIT_CHARGE_RADIUS: f32     = 10.0 / 1.7556; // 5.6961 pd
  const ORBIT_SHIELD_RADIUS: f32     = 5.0 / 1.7556;  // 2.8480 pd
  const ORBIT_DURATION_S: f32        = 1.0;           // Disc.orbitDuration
  const ORBIT_SHIELD_DURATION_S: f32 = 2.0;           // orbitDuration * 2.0
  const ORBITER_LAUNCH_SPEED: f32    = 60.0 / 1.7556; // 34.1764 pd/s

  if disc.state == Returning && owner.alive && dist(owner, disc) < ORBIT_CHARGE_RADIUS {
      // Stage 1: accumulate 0..1.0s within 5.6961 pd -> supercharge disc
      if disc.orbit_timer < ORBIT_DURATION_S && !disc.orbit_is_charged {
          disc.orbit_timer += dt;
      }
      if disc.orbit_timer > ORBIT_DURATION_S && !disc.orbit_is_charged {
          disc.orbit_is_charged = true;
          disc.aim_power = 1.0; // brightens trail alpha (-0.3) and charges orbital throw
      }
      // Stage 2: accumulate 1.0..2.0s while within tighter 2.8480 pd -> free Shield!
      if disc.orbit_is_charged && dist(owner, disc) < ORBIT_SHIELD_RADIUS {
          disc.orbit_timer += dt;
          if disc.orbit_timer > ORBIT_SHIELD_DURATION_S && !owner.is_shielded {
              owner.start_shield(); // Player.cs:3054-3065 — direct call!
          }
      }
  } else {
      disc.orbit_is_charged = false;
      disc.orbit_timer = 0.0;
  }
  ```
- **Free Shield Stacking Nuance (`Player.StartShield()`, `Player.cs:3054-3065`):**
  - Sets `activePowerup |= PowerupType.Shield; shieldHitsLeft = 1; IsShielded = true;` (absorbs 1 lethal hit with the standard `0.85s` post-break i-frames; does not consume the orbiting disc or reset `orbitTimer`).
  - Because `Disc.cs:427` invokes `StartShield()` **directly** (bypassing `Player.StartPowerup()`), it does **NOT** push onto `powerupHistory` and does **NOT** evict any of the player's 3 stacked power-ups.
- **Orbital Throw (`Player.ThrowDisc()` L1649 → `Player.TriggerDisc()` L1772-1799 → `Disc.TriggerOrbiter()` L1084-1097):**
  - Pressing Throw (even while unarmed!) when any owned thrown disc has `orbitIsCharged == true` slings it tangentially along its current velocity vector:
    - `canHome = true`, `orbitIsCharged = false`, `spinAngle = 0f`, `throwDirection = velocity.normalized`, `aimPower = 1f`, `speedLimit = 60f` (`34.1764 pd/s`), `velocity *= 2f` (clamped to `speedLimit`), calls `StartThrow(reset: true)` (`throwDuration = 0.45 - 1.0 * 0.15 = 0.30s`), emits `VFXRico` burst and `SlowMoEffect(0.1f)`.

---

### 4.3 Power-Ups, Hazards & Destructibles Delta

| Feature | Current `sim_core/src/sim.rs` | Real *Boomerang Fu* (`Assembly-CSharp.dll` + Prefabs) |
|---|---|---|
| **Explosive Boomerang** | Detonates instantly on wall/player impact or recall; `blast_radius = 2.8`, `kills_owner = false`, instant boomerang slot return | Throws a non-returning `Grenade` with **`1.33s` countdown fuse** (`Grenade.prefab`). Cannot be recalled or picked up. Explodes into a **wall-occluded** expanding blast (`radiusFinal = 12.0 wu = 6.835 pd` via `Explosion.prefab` `radiusCurve` over `0.8s`, lethal for first `0.7s`). **Kills owner too** unless dashing/invuln/shielded. Owner's boomerang respawns after **`1.75s`**. |
| **Shield** | `0.45s` post-break i-frames, no knockback | **`0.85s` post-break i-frames** (`Player.cs:2466`) + directional knockback & stun (`0.2s–0.75s` depending on attack). Blocks explosions (`0.6s` stun pushback), melee, and projectiles; does NOT block water. |
| **Caffeinated** (`MoveFaster`) | `1.35×` move, `0.65×` dash CD, `0.7×` slash CD, `1.4×` charge, `1.1×` dash speed | **`1.4×` move force**, **`1.25×` dash force** (starts at `dashTimer = 0.2*dur` so shorter/snappier burst), **`0.6×` dash CD (`0.33s`)**, **`0.66×` slash CD**, **`1.0×` charge speed**. |
| **Dash Through Walls** | `1.15×` speed, `1.25×` duration, post-dash forward ray eject | **`1.0×` speed & base duration**, dynamically extends `dashTimer = 0.4 * dashDuration` whenever still overlapping an interior wall at dash end (`Player.cs:1433-1441`). |
| **Power-up Books** | Up to 4 books on map, `7.0s` interval | **`maxSpawnedPowerups = 1`** on map at once (`LevelManager.cs:107`), spawns every **`3.2s`** (initial **`2.112s`**) with `1.709 pd` wall/hazard clearance, `1.497 pd` pickup radius. |
| **Breakable Props** | Crates break on `slash`, `boomerang`, `dash`, `explosion` | `DestructableObstacle` breaks on **`slash`** and fast **`boomerang` (`vel > 15 wu/s = 8.54 pd/s`)** — NOT normal dash (`Actor.cs:1147: !(component is DestructableObstacle)`) and NOT explosion (`Explosion.prefab` `killLayers` excludes `Obstacle`). |
| **Water / Cliff Fall Grace** | Instant death on entering water while not dashing | `Actor.FixedUpdate` checks 9-point footprint (`HazardContactPoints > 8`, i.e., fully over hazard); triggers `StartFall()` with **`0.33s` `fallAffordance`** (player can dash back onto land to save themselves once!) before dying at `fallDuration = 0.66s`. |
| **Explosion `radiusCurve`** | Instant circle | `Explosion.prefab` keyframes: `(t=0.0, v=0.0)`, `(t=0.257, v=0.699)`, `(t=1.0, v=1.0)` over `explosionDuration = 0.8s` (`fadeDuration = 0.1s`), occluded by `obstacleLayer` raycasts. |
