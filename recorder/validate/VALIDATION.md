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
