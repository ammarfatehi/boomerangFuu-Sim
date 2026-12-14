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
  - Current one-step audit (all 308 recordings):
    - `slash_kill`: both **400** / real_only **2** / sim_only **2** (was 395 / 2 / 7; remaining 2 real_only: `r12 t287` 9e-6 wu JSON rounding at `1.007509` vs `1.007500` & `r37 t435` simultaneous disarm-vs-slash Box2D contact order; remaining 2 sim_only: `r26 t273` unseeded 2-tick-old deflect & `r1 t206` simultaneous disarm-vs-slash).
    - `player_clash`: both **24** / real_only **0** / sim_only **0** (100% match).
    - `parry`: both **65** / real_only **0** / sim_only **0** (was 63 / 1 / 2; 100% match).
    - `knock`: both **9** / real_only **0** / sim_only **0** (was 8 / 2 / 0; 100% match).
    - `disc_clash`: both **28** / real_only **0** / sim_only **1** (was 27 / 0 / 2; remaining 1: `r4 t176` Unity `Disc.FixedUpdate` execution-order tie-breaker).
    - `switch_slash`: both **71** / real_only **0** / sim_only **0** (was 68 / 3 / 0; 100% match).
    - `switch_disc`: both **68** / real_only **0** / sim_only **0** (was 67 / 1 / 0; 100% match).
  - Free-run `trace_parity --deaths --max 100000` (4,500 windows across all 308 recordings):
    - `alive_mismatch_per_window`: **0.045 -> 0.036** (-20%).
    - Total one-sided deaths: **203** (`147 real`, `56 sim`) -> **160** (`103 real`, `57 sim`) (-43 net; 48 fixed).
    - Low-drift (`<0.3 wu`) one-sided deaths: **114** (`91 real`, `23 sim`) -> **76** (`52 real`, `24 sim`) (-38 net).
    - Remaining 76 low-drift cases: `real:disc_Throwing` 13 (11 uniq, mostly 1-tick timing), `real:other` 12 (9 uniq: fire/explosive/moving-wall squish/unlogged), `real:slash_kill` 9 (7 uniq) + `sim:slash_kill` 8 (7 uniq, mostly 1-tick timing from ~0.04-0.06 wu first-tick lunge offset), `sim:other` 8 (7 uniq), `out_of_bounds_1tick_edge` 11 (8 real + 3 sim from sub-frame `InterpolationFactor != 0.5`), `real:disc_Returning` 6 (6 uniq), `falling_hazard` 4 (3 real, 1 sim), `sim:disc_*` 4, `real:disc_Free` 1.
- Known unmodellable error: RotateSnapTo interpolation loss (see VALIDATION.md). Don't fit it.

## Open items
1. Maze moving walls & switches: **done (2026-12-14)**. `switch_slash` 71/0/0 and `switch_disc` 68/0/0 across all 308 recordings (`832e703`).
2. Parry / clash / knock: **done (2026-12-14)**. `player_clash` 24/0/0, `parry` 65/0/0, `knock` 9/0/0, `disc_clash` 28/0/1 (`r4 t176` execution-order tie-breaker), `slash_kill` 400/2/2.
3. Free-run one-sided deaths (`trace_parity --deaths`): down to **160** across 4,500 windows (`76` with `<0.3 wu` drift) after fixing OOB countdown + shrunk bounds (`95c48df`). Next leads among remaining `<0.3 wu` deaths:
   - `real:disc_Throwing` (13) & `real:disc_Returning` (6): mostly 1-tick timing / small disc drift (`~0.06-0.3 wu`).
   - `real:slash_kill` (9) & `sim:slash_kill` (8): several are 1-tick early/late kills caused by a `0.04-0.06 wu` attacker position offset on the first lunge tick (exact velocity match, `Update()`-timed lunge start).
   - `real:other` (12) & `sim:other` (8): fire/explosive powerups, moving-wall squish, and `LevelRooms` hazard edges.
   - `out_of_bounds_1tick_edge` (11): 1-tick boundary-crossing spread from sub-frame `InterpolationFactor` (plus 2 shrinking-boundary cases where the window continues past a newly-fixed earlier death).
   - Also note: `SimWorld::step_sudden_death` still uses a circular `zone_radius` instant-kill rather than shrinking `live_bounds` to `10x10` at `7 wu/s` (`LevelManager.cs:746-792`); only window-start `debug_set_bounds` is wired so far.
4. Real-game close-ups for the animation session: done (2026-12-13). 12 clips in captures/real2_*.mp4 (gitignored, on the PC), indexed with event times in captures/real_index.md: 4 dashes, 1 armed slash that becomes a slash kill, 3 clashes, 3 disc kills (front/right/behind), 1 water fall. Missing: disc kills from the left and behind-right, and a second water fall. Re-run `director.py real2` (game in the foreground) if they're needed.

## Running on the Windows PC itself
- Bridge: BfuBridge mod on 127.0.0.1:17777. The game must be the foreground window, or its loop stalls.
- The "Sign in required" popup: click only "Not now" (UIAutomation script C:\Users\Public\claude_front.ps1). Never sign in.
- Mac-only paths in old notes (/private/tmp/...) don't exist here.
