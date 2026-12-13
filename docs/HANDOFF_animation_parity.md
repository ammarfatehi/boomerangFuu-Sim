# Handoff: viewer animation parity with the real game (2026-12-13)

Goal: make every viewer animation and effect match the real Boomerang Fu, checked against
60 fps real-game clips recorded through BfuBridge (`recorder/scenarios/director.py`).

## Done (all on main)
| Item | Real-game reference | Where |
|---|---|---|
| Aim pose (arm overhead, side lean) | real_aim_charge_1s_throw | anim/combat.ts `AIM_ROLL`, arms |
| Slash crescent (0.25 s, x1.35) | real_slash_armed | renderer3d.ts slash block |
| Dash lean x2 + smear trail | real_dash | anim/movement.ts `DASH_PITCH_GAIN`, anim/vfx.ts |
| Clash stun tilt x3 + light rays | real_stun_parry_clash | anim/combat.ts `STUN_TILT_GAIN`, anim/vfx.ts |
| Water fall arm flapping | real_fall_into_water | anim/deaths.ts `applyFallPose` |
| Sliced kill: top half flies 1.8 away from killer, 30-chunk burst, corpse stays until round end | real_disc_kill_sliced, real_disc_landing_close | anim/deaths.ts, renderer3d.ts kill case |
| No spawn pop at round start | real_spawn_round_start | anim/movement.ts |
| Round-end circle wipe, then banner | real_victory_pose | renderer3d.ts `updateIris`, style.css |
| Dropped disc: white flash, then grey, no ground ring | real_disc_landing_close | renderer3d.ts disc block |

Checks: `cd viewer && npx tsc --noEmit && npx tsx src/anim/combat.check.ts && npx tsx src/anim/movement.check.ts && npx tsx src/anim/vfx.check.ts && npx tsx scripts/check-deaths.ts`

## Still open
- The gains above (stun x3, dash x2, knockback 1.8, slash x1.35) were judged by eye from one or two clips.
  Requested from the recorder session: several close-ups each of dashes, clash stuns, sliced kills
  (side and behind hits), water falls and armed slashes, saved as `captures/real2_<name>_<n>.mp4`.
  Partly recorded on the desktop PC (raw, not yet cropped): 4 dashes, 2 armed slashes, 3 clash
  attempts, 3 sliced kills (front, right, behind) in `C:\Users\Public\claude_real2`, event times in
  `claude_real2.log`. Still missing: left and behind-right kills, water falls. Recording continues
  via `director.py real2` (see recorder/validate/HANDOFF.md item 4). Measure them and replace the gains.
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
