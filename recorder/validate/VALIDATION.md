# Real-to-sim validation loop

Goal: given the same inputs, the sim must produce the same trace as the real game. Every
sim change is checked against real recordings; every mismatch becomes a fix (real2sim).

## The loop

1. **Capture real traces.** Run matches in the real game with the BfuBridge recorder mod
   (`mod/`, deployed on the Windows PC). Each round becomes `recordings/*.jsonl`: per tick,
   every player's input (`inp`: `mx`, `my`, `th` throw held, `tr` throw released, `d` dash,
   `a` attack) and full state, plus every disc.
   - *Organic*: bot-vs-bot rounds (broad coverage, mostly tap throws, few charged throws).
   - *Scripted* (to add): a fixed input script played into the game (e.g. stand still and
     throw at 0 / 0.3 / 0.6 / 1.0 s charge in four directions; dash into walls; slash a
     flying disc). Use these to pin down one mechanic at a time. The scripts live in
     `recorder/scenarios/` so the same file drives the real game and the sim.
2. **Replay in the sim and compare.**
   - `trace_parity.py`: whole-trace. At each window start, load the real state (all players
     and discs), free-run the sim on the recorded inputs only, compare every player and disc
     tick by tick. Reports error growth (`@10/@30/@60/@90` ticks), disc and alive mismatches,
     and the worst windows to look at first.
   - `freerun.py --kind dash|slash|walk|pull`: one actor, one move, short window.
   - `sim_core_parity.py`: one tick at a time, real state reloaded every tick. Use it to find
     *which* force or rule is wrong once a trace check shows *that* something is.
3. **Fix the sim** (`sim_core/`), with the game's code or data as the reference (see
   `data/EXTRACTION_NOTES.md`), and add a test when the case is small.
4. **Re-run, then ratchet the baseline.** `trace_parity.py --check` fails if any metric
   is worse than `trace_parity_baseline.json` (5% slack). When a fix improves things,
   commit the new numbers with `--save-baseline` in the same commit as the fix.

```bash
python recorder/validate/trace_parity.py                    # all recordings, report
python recorder/validate/trace_parity.py --check            # gate: no regression vs baseline
python recorder/validate/trace_parity.py --save-baseline    # after a verified improvement
python recorder/validate/trace_parity.py --json out.json    # full error curves + worst windows
```

## Harness notes

- Window starts use the same per-player loader as the single-tick check
  (`sim_core_parity.load_player` + `recording_context`): in-progress pushback, stun, lunge lock,
  invulnerability, disarm and dash-start state are rebuilt from the recording. Older recordings
  don't log `aim_move_lag`; it is rebuilt from the last throw/aim release.
- The game's built-in bots aim throws with `RotateSnapTo` and throw from `Update` with their own
  throwDirection; their disc also gets one physics step on the spawn tick. That launch is part of
  the bot's input, so the harness copies a bot's freshly thrown disc from the recording
  (`adopt_bot_throws`) and sets the sim's debug-only `snap_aim`. Bridge-driven throws (what a
  trained policy makes) are not adopted: the sim matches those on its own (spawn within ~0.1 wu).
- Baseline (`trace_parity_baseline.json`) was saved 2026-12-12 from the 39 bot-match recordings
  `recordings/round_20261212_21*.jsonl` (LevelEnclosed, LevelRooms, LevelMaze).

## Known gaps (to close)

- Discs with no player owner aren't loaded or compared (the sim has no API for them yet).
- Dash and slash presses are applied on the tick the real game started them (the game runs
  them in `Update`, so their exact tick depends on frame rate).
- Only bot rounds are recorded so far: almost no charged throws, no standing-still throws.
  Add scripted scenarios for these.
- The baseline is tied to the recordings present when it was saved; re-save it after adding
  new recordings (in a separate commit from any sim change).
- The viewer's animations are checked separately, against the game's AnimationClips
  (`captures/anim_audit/`).

### 2026-12-12: kill timing and window skip
- Windows that start before the round's disc grant (the first tick any player has a disc) are skipped. Before the grant, nobody can act, so those windows only add noise.
- Melee `windup_s` is now 0.0166 (one tick). Real slash kills land one tick after the lunge starts: in 60 of 66 recorded slash kills, the victim dies the tick after `is_lunging` turns on.
- The disc kill distance is a fitted 1.46 wu (`DISC_LETHAL_R_WU`), not the collider sum of 1.71 wu. Of 822 disc-player samples, 13 are misclassified at 1.46 and 46 at 1.71; at 1.71 the sim killed one tick early. The asset dump confirms the colliders are DamageCollider r=0.75 under a 1.33 player scale and Disc r=0.7125 at scale 1, so the cause of the shorter effective distance is still unknown.
- Alive mismatch per window went from 0.202 to 0.138, and disc_pos@60 p90 from 5.49 to 3.89. player_pos@60 p90 rose from 0.81 to 1.33, mostly because more players are now alive in both runs and get compared.
- The baseline was re-saved from the same 39 `recordings/round_20261212_21*.jsonl` files.
- Unarmed disarm: the attacker-side `Player.OnDisarmColliderTriggered` (interrupt the swing, reset the cooldown, halve velocity) never shows up in real data. Across 10 scripted and 54 recorded disarm swings, the attacker keeps its melee timer, cooldown and full lunge speed. The sim now applies only the victim side, once per target per swing. The baseline was re-saved on the default 48 `recordings/*.jsonl` files.
- `recorder/scenarios/physics_tests.py` drives all 4 slots through the bridge with scripted random throws, wall bounces, moving catches, parry attempts, chases and dashes. Its rounds are stored in `recordings/scripted_physics/`, which is not part of the baseline set.

## Known unmodellable error: RotateSnapTo interpolation loss
When the real game calls `Actor.RotateSnapTo` during a render `Update()` (on Dash, Attack, and many PlayerAI aims), `InterpolatedTransform.ForgetPreviousTransforms` stores the render-interpolated position. The next FixedUpdate therefore starts `(1-alpha)*(pos[t-1]-pos[t-2])` behind, where alpha is the render-frame phase, uniform in [0,1). Velocity is unaffected. This accounts for most dash_start, slash_start and "mid-dash stop" position errors, and for the frame-timing spread in lunge displacement. Don't fit it.
