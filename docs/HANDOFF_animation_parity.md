# Handoff: viewer animation parity with the real game (2026-12-13)

Goal: make every viewer animation and effect match the real Boomerang Fu, checked against
60 fps real-game clips recorded through BfuBridge (`recorder/scenarios/director.py`).

## Done (all on main)
| Item | Real-game reference | Where |
|---|---|---|
| Aim pose (arm overhead, side lean) | real_aim_charge_1s_throw | anim/combat.ts `AIM_ROLL`, arms |
| Slash crescent (0.17 s, x1.35) | real_slash_armed | renderer3d.ts slash block |
| Dash lean x0.67 + smear trail | real_dash | anim/movement.ts `DASH_PITCH_GAIN`, anim/vfx.ts |
| Clash stun tilt x2.2, upright by 0.4 s + light rays | real_stun_parry_clash | anim/combat.ts `STUN_TILT_GAIN`, anim/vfx.ts |
| Water fall arm flapping | real_fall_into_water | anim/deaths.ts `applyFallPose` |
| Sliced kill: top half flies 1.8 away from killer, 30-chunk burst, corpse stays until round end | real_disc_kill_sliced, real_disc_landing_close | anim/deaths.ts, renderer3d.ts kill case |
| No spawn pop at round start | real_spawn_round_start | anim/movement.ts |
| Round-end circle wipe, then banner | real_victory_pose | renderer3d.ts `updateIris`, style.css |
| Dropped disc: white flash, then grey, no ground ring | real_disc_landing_close | renderer3d.ts disc block |

Checks: `cd viewer && npx tsc --noEmit && npx tsx src/anim/combat.check.ts && npx tsx src/anim/movement.check.ts && npx tsx src/anim/vfx.check.ts && npx tsx scripts/check-deaths.ts`

## Measured against claude_real2 (2026-12-13)
Body-axis PCA on the largest bright-orange blob (an erosion cuts off the same-orange arms; counting
them is what made the eye-judged dash look near-horizontal), converted for the 52 deg camera
(tan pitch = cos52 * tan screen). Event video_s in claude_real2.log lead the footage by ~0.35 s.
- Dash: sideways dashes 0 and 2 peak at 21-27 deg, cross zero at ~0.17 s, back-swing -12 deg at
  ~0.22 s: the clip's timing at 0.53x / 0.81x -> `DASH_PITCH_GAIN` 0.67. Dashes 1 and 3 go along the
  view axis, so they can't be measured this way.
- Clash stun: clashes 0 and 2 tilt 30-35 deg by ~0.1 s, hold to ~0.25 s and are upright by ~0.4 s
  -> `STUN_TILT_GAIN` 2.2 plus a tilt envelope (`STUN_TILT_HOLD`/`OFF`). Clash 1 recoils toward
  the camera (foreshortened, ~18 deg).
- Sliced kill: the top half lands 1.7 / 1.35 / 3.1 body widths away (front / right / behind),
  settling by ~0.4 s -> knockback 1.8 wu and the 0.4 s ease kept.
- Slash: slash_0's crescent is gone by ~0.17 s (the PFX lifetime) -> 0.17 s, down from 0.25 s.
  Its chord is ~2.9 carrot widths. The x1.35 scale isn't checked yet: it needs a sim capture
  measured the same way. slash_1 fell on the round-end scoreboard.
Script: `scripts/anim_measure/body_axis.py video t0 dur x y w h [erode]`. Re-run it on new real2 clips when they arrive.

## Boomerang (disc) look, from the installed game's files (2026-12-13)
Read with UnityPy + ilspycmd from D:\SteamLibrary\steamapps\common\Boomerang Fu (reference only,
nothing shipped). Code: `viewer/src/discLook.ts`, `anim/props.ts` (disc section), renderer3d `syncBoomerangs`.
- Mesh: 36-point trace of the `Boomerang` mesh silhouette as Disc.prefab places it (scale 4,
  offset (0.25, 0.25) wu), so it wheels round its elbow; lens section 0.2 wu thick; TCP2 two-tone
  toon shading. `DISC_VIEW_SCALE` 1.2 keeps the real disc/body ratio on the viewer's bigger characters.
- Colour: CharacterPlayer._discColor per character (`DISC_COLOR`; differs from the body colour for
  about 10 characters). Owner dies -> 1 s later, once dropped, grey #a8a8a8 + DiscSpawn burst (Disc.BecomePublic).
- Spin: DiscSpin 1 rev / 0.25 s x SpinSpeed (1.5 x (1 + aimPower) in flight, 0.75 v/limit once dropped),
  clockwise from above. aimPower is read from the launch speed.
- Heights: flying 0.65 wu above grounded; DiscGrounded drop + two bounces by 0.4 s; DiscVanish ease-in.
- Effects: pfx_DiscSpin blurred ring (additive, disc colour, alpha 0.1 + 0.5 aimPower), DiscTrail
  soft puffs (alpha ~2%, ~7% full charge), RetrievePFX ring + glow while the owner retrieves,
  VFXRico sparks on wall bounces (12 x easeIn(v/90), v >= 20 wu/s).
- Held: one disc per held boomerang beside each hand, flat, at 2.86/4 of the thrown size.
- Not done: the 33% see-through silhouette behind walls (_OccludedColor), floating on water
  (DiscFloating bob + splash ring), powerup discs (explosive / golden / multi keep the old visuals).

## Still open
- Slash crescent size vs the real ~2.9 body widths (needs a viewer capture).
- Left and behind-right kills, water falls: being recorded by the real2sim session.
- Small green puffs around a corpse about 1 s after death: not reproduced (cause unknown).
- Powerups (book, shield, explosion kill) are out of scope by user request.

## Local-only data (gitignored, NOT in the repo)
- `captures/*.mp4` (real and sim clips, ~250 MB) and `recordings/*.jsonl` (~600 MB) live on the
  laptop in ~/src/bfu-bots. Copy them over if needed; the real clips can also be re-recorded on
  the PC with director.py.

## Method used for comparisons
Grab frames with OpenCV at the event times in `captures/real_index.md`, crop around the fighter,
tile 10-20 frames per strip, and compare with the same action recorded in the viewer
(MediaRecorder on the canvas at http://127.0.0.1:8766, `scripts/playtest_server.py --port 8766`).
