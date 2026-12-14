# Sim-parity handoff (2026-12-14)

Goal: make sim_core match the real game. Commit and push to main (pull before every push; see CLAUDE.md). Don't train bots.

## State
- Verify every change with: pytest -q tests; python recorder/validate/sim_core_parity.py (plus recordings/scripted_physics/*.jsonl); python recorder/validate/trace_parity.py --check (it must print OK).
- Recent fixes (2026-12-14, grounded in decompiled Assembly-CSharp):
  - Melee kills & Box2D trigger pass (`09bb98b`): snapshot start-of-step slash/disarm states (parry/shield/clash sets `meleeTimer = 0f` without aborting other same-step `OnTriggerEnter2D` callbacks; advance `slash_phase_timer` after all slots); victim->`MeleeCollider` transform LOS raycast (`DamageCollider.cs:29`, `Actor.cs:1674`, `Player.cs:2435`); Box2D `+0.01 wu` polygon skin radius on melee damage; latched `justBecomeVulernable` cleared only on `OnDamageColliderStay` (`Actor.cs:1772-1776`, `Player.cs:3167`) + preserve invulnerability through step 2b on expiry tick; `Actor.cs:1635-1640` front-parry `owner.DeflectColliderImmediately(meleeCollider)`.
  - Player clash (`5dc5311`): `step_melee_clashes` via 9-vertex `MeleeCollider`-vs-`MeleeCollider` SAT polygon overlap, LOS to other `MeleeCollider`, per-player `Dot((self - other_mc).norm, other.up) >= -0.25` bounce (`Actor.cs:1895-1939`, `Player.cs:2289-2319`), run after DamageCollider/ShieldCollider passes (`DeflectCollider` delays 1 FixedUpdate), plus `Player.cs:2392` front-attack shield rejection.
  - Disc clash (`425abef`): `Boomerang.is_mini` (`Disc.isMiniDisc`, `Projectile.cs:264`, `Disc.cs:1181`) skips projectile-projectile clashes.
  - Parry (`51cb796`): skip rear lethal-disc parries inside `DamageCollider` range (`Actor.cs:1635`, `1781`, `Projectile.cs:562`); enter-only `Player.slash_disc_touch_mask` (`MeleeCollider.OnTriggerEnter2D(Disc)`); `queriesStartInColliders = false` on `step_boomerangs` 5b2 sweep.
  - Audit attribution (`7c1ff89`): in `recorder/validate/sim_core_parity.py`, attribute real slash kills vs disc kills by actual collider contact (`_melee_gap <= 1.0075` vs disc trigger `<= 1.71`), classify Free-disc parries vs knocks by polygon contact (`<= 0.7225`) + `knocked_free` (`Actor.cs:1857`) instead of a 500 wu/s speed cut, and handle armed attackers also flagged `is_disarming`.
  - Switches & post-parry `IsAttacking` (`832e703`): add `convex_polygons_within` (`0.02 wu` combined Box2D polygon skin `2 * b2_polygonRadius`) in `geom.rs`/`sim.rs` for `MeleeCollider`-vs-`Switch` `BoxCollider2D` (fixes `r36 t153`, `r50 t629`); pass pre-integration `velocityStored` into `check_disc_switch_trigger` before step `5c` overwrites `b.vs_x/y` (`Switch.cs:176`, fixes `r77 t538`); seed `slashing` and tick-`a` slashers from `Actor.IsAttacking` without requiring `melee_timer > 0` (`Actor.cs:534, 1861, 2429-2437`, fixes `r15 t338` switch_slash and `r7 t475` dropped-disc knock).
  - Out-of-bounds countdown & dynamic bounds (`95c48df`): add `Player.oob_duration` (3.0s normal, 3.75s while shrinking per `Player.cs:1535-1542`) and `SimWorld.live_bounds` (`LevelManager.cs:619` strict-interior test); match `Player.cs:1553-1582` `if/else` countdown (181 ticks for 3.0s, 226 ticks for 3.75s); expose `debug_set_bounds` & `oob_duration` in `lib.rs` and seed them at window start in `trace_parity.py` (accounting for ~0.5 `InterpolatedTransform.cs:87` lerp on the crossing tick).
  - Sudden death shrinking `live_bounds` (`a972fef`): replaced `SimWorld::step_sudden_death` circular `zone_radius` instant-kill with `LevelManager.cs:49-53, 151-174, 746-792` shrinking `live_bounds` (`shrinkRate = 7.0 wu/s`, `minDimensions = 10x10 wu`, fitted 2-segment cubic `shrinkCurve` with `<5e-6` error across `LevelEnclosed` & `LevelRooms`), stopping when `<2` alive (`GameManager.cs:737-745`), running before `step_out_of_bounds` with `oob_duration = 3.75s`.
  - Disc lethal radius & armed-slash chaining (`8b8edfb`): derived `DISC_LETHAL_R_WU = 0.50 + 0.9975 - 2.75 * 0.005 = 1.48375 wu` from `Projectile.cs:37,249-268` (`CircleCastNonAlloc`) + Box2D `b2TimeOfImpact` circle-vs-circle slop (separates 17/18 cases in `1.46..1.4975 wu`); fixed `trace_parity.py` `action_for` to also set `atk = 1.0` on `pb.is_attacking and not pa.is_attacking` (armed slash chained while `is_lunging == True`, fixing `r38_LevelMaze t789`).
  - Moving-wall squish & `falls_saved` seeding (`9b666b0`): implemented `Actor.CheckForSquishing` `DeathType.squished` (`Actor.cs:1043-1135`: track overlapping `WallPhase::Moving` walls, recurse unconditionally up to `depth > 5`, kill with `"squished"` at `depth > 3`); added `estimate_falls_saved` in `trace_parity.py` (`Actor.cs:639, 2188-2191, 2938-2950`, resetting only on `StopDash`, fixing `r11_LevelRooms t664 s2`).
  - Melee-clash player deflect seeding & Box2D LIFO trigger order (`b139349`): exposed `deflected_player_frames` in `lib.rs` and rebuilt 10-frame post-clash `Actor.deflectedColliders` (`Actor.cs:1624, 1895-1950`) in `sim_core_parity.py` (fixes `r26_LevelMaze t273`); iterated `step_player_slash_active` in descending slot order `(0..NUM_PLAYERS).rev()` matching Box2D `b2ContactManager::AddPair` LIFO contact-list order (fixes `r37_LevelMaze t435` and `r1_LevelRooms t206` both one-step and free-run; trades 1 simultaneous bot tie-breaker `r6_LevelMaze t490`).
  - Rejected experiments (do not re-try without new data):
    - Swept-segment disc kill (`seg_dist <= 1.48375` with `start_dist > 1.48375`): 0 TP / 6 FP across 308 recordings (5/6 teleportals).
    - `throw_from_update` stepping bot throws early for point-blank `PlayerAI` Update-timed throws: dropped free-run deaths `160 -> 151` (`-9`), but regressed `disc_existence_mismatch_per_window` (`1.86 -> 1.985`, `1.97` even with `>1.1 wu` guard) due to spawn-tick bounce/catch interaction before `adopt_bot_throws`.
  - Current one-step audit (all 308 recordings):
    - `slash_kill`: both **401** / real_only **1** / sim_only **1** (was 400 / 2 / 2; remaining real_only: `r12 t287` 9e-6 wu JSON rounding at `1.007509` vs `1.007500`; remaining sim_only: `r6 t490` simultaneous disarm-vs-slash Box2D proxy-pair tie-breaker).
    - `player_clash`: both **24** / real_only **0** / sim_only **0** (100% match).
    - `parry`: both **65** / real_only **0** / sim_only **0** (100% match).
    - `knock`: both **9** / real_only **0** / sim_only **0** (100% match).
    - `disc_clash`: both **28** / real_only **0** / sim_only **1** (remaining 1: `r4 t176` Unity `Disc.FixedUpdate` execution-order tie-breaker).
    - `switch_slash`: both **71** / real_only **0** / sim_only **0** (100% match).
    - `switch_disc`: both **68** / real_only **0** / sim_only **0** (100% match).
  - Free-run `trace_parity --deaths --max 100000` (4,500 windows across all 308 recordings):
    - `alive_mismatch_per_window`: **0.036 -> 0.034** (was 0.045 before OOB fix).
    - Total one-sided deaths: **160** (`103 real`, `57 sim`) -> **154** (`96 real`, `58 sim`) (was 203 before OOB fix).
    - Low-drift (`<0.3 wu`) one-sided deaths: **76** (`52 real`, `24 sim`) -> **69** (`45 real`, `24 sim`) (`LevelEnclosed` 30, `LevelRooms` 29, `LevelMaze` 10).
- Known unmodellable error: `RotateSnapTo -> InterpolatedTransform.ForgetPreviousTransforms()` interpolation loss (see VALIDATION.md; causes the ~0.04-0.06 wu first-tick lunge offset behind 1-tick slash_kill misses) and unlogged Unity `InterpolationFactor` (causes 1-tick OOB edge spreads). Don't fit them.

## Open items
1. Maze moving walls & switches: **done (2026-12-14)**. `switch_slash` 71/0/0 and `switch_disc` 68/0/0 across all 308 recordings (`832e703`).
2. Parry / clash / knock / sudden death / squish: **done (2026-12-14)**. One-step audit is now 666/669 across all 7 categories (only 3 unmodellable tie-breaker/rounding ticks: `r12 t287` 9e-6 wu rounding, `r6 t490` Box2D proxy-pair order, `r4 t176` `Disc.FixedUpdate` execution order).
3. Remaining free-run `<0.3 wu` one-sided deaths (**69** across 4,500 windows) — mostly blocked on unlogged Unity/BfuBridge state:
   - First-tick lunge offset (~0.04-0.06 wu, `RotateSnapTo` interpolation loss) and OOB 1-tick edge spreads (6 unique cases): require logging `InterpolationController.InterpolationFactor` (or `Time.time - Time.fixedTime`) and `Player.outOfBoundsTimer` per tick in BfuBridge.
   - Fire-cell / burn deaths (e.g. `r9_LevelRooms t774`): require logging active `FireCell` positions/timers and per-player `isOnFire`/`burnTimer` in BfuBridge.
   - Point-blank `PlayerAI` Update-timed throws (~6 cases: `r4 t2237`, `r7 t1036`, `r10 t409`, `r1 t836`, `r6 t264`, `r1 t420`): `PlayerAI` spawns discs in `Update()` so they move ~1.5 wu on the first tick, whereas `BfuBridge` spawns in `FixedUpdate` (0.75 wu); requires logging exact throw spawn tick/phase or moving bot-throw adoption without perturbing `disc_existence_mismatch`.
   - `LevelRooms` water-edge 1-tick crossings (`0.07-0.23 wu` drift near hazard border) and ~85 high-drift (`>=0.3 wu`) downstream cascade deaths.
4. Real-game close-ups for the animation session: done (2026-12-13). 12 clips in captures/real2_*.mp4 (gitignored, on the PC), indexed with event times in captures/real_index.md: 4 dashes, 1 armed slash that becomes a slash kill, 3 clashes, 3 disc kills (front/right/behind), 1 water fall. Missing: disc kills from the left and behind-right, and a second water fall. Re-run `director.py real2` (game in the foreground) if they're needed.

## Running on the Windows PC itself
- Bridge: BfuBridge mod on 127.0.0.1:17777. The game must be the foreground window, or its loop stalls.
- The "Sign in required" popup: click only "Not now" (UIAutomation script C:\Users\Public\claude_front.ps1). Never sign in.
- Mac-only paths in old notes (/private/tmp/...) don't exist here.
