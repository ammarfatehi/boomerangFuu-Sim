# Sim-parity handoff (2026-12-13)

Goal: make sim_core match the real game. Commit and push to main (pull before every push; see CLAUDE.md). Don't train bots.

## State
- Verify every change with: pytest -q tests; python recorder/validate/sim_core_parity.py (plus recordings/scripted_physics/*.jsonl); python recorder/validate/trace_parity.py --check (it must print OK).
- Recent fixes: disc-disc clash (Unity CircleCast rules), StopDashOnHazards timing, contact skin, kill timing, disarm, parry sweep delay, moving-wall state loader (apply_moving_walls; NOMW=1 turns it off).
- Known unmodellable error: RotateSnapTo interpolation loss (see VALIDATION.md). Don't fit it.

## Open items
1. Maze moving walls: done (2026-12-13), no new recording needed. The 141 Maze rounds in C:\Users\Allen\bfu-data\recordings already hold about 140 switch flips and 3380 moving-wall ticks. Wall trajectories (PreMoving 0.2 s, ease-out move) match the sim tick for tick, and players near moving walls have 0.02 wu p99 one-step error. Switch triggers were reworked to fit the recorded flip ticks: slash vs the 2x2 switch box (polygon SAT, not a circle), using swing state from tick start (a same-tick shield hit doesn't cancel the flip); disc trigger radius 0.7125+0.01 wu at the tick-start position; enter-only (Boomerang.switch_touch); knocked-loose discs excluded; the near-owner exception removed. sim_core_parity audits switch_slash/switch_disc: 68/71 and 67/68 match, 0 sim-only. Left: 3 one-tick lunge swings (r15 t338, r36 t153, r50 t629) and r77 t538.
2. Parry timing: analysed (2026-12-13, the 03:50-04:00 Enclosed rounds in C:\Users\Allen\bfu-data\recordings). One-step parity is tight, and all deflect events now match (parry, knock, disc_clash: all "both"). Fixed: Dropped-disc knocks are audited as "knock", not "parry", and the owner can't catch a disc on the tick it clashes (5/5 real cases catch the next tick). The grid produced only about 2 real parries in 8 min: the slot-0 slash offsets rarely land, so the run gives little parry-window data. Widen or retime the offsets before re-running if parry timing needs more evidence.
3. Players who die in only one of real/sim: run the deaths analysis on recordings/scripted_physics (a few disc kills at 1.0-1.9 wu that the free-run misses because of earlier drift).
4. Peer request (animation session): real-game close-ups, saved as captures/real2_<name>_<n>.mp4 with event times in captures/real_index.md. Run `director.py real2 <outdir>` on the PC as an interactive scheduled task (gdigrab can't capture over SSH). The 2026-12-13 run got 4 dashes, 2 slashes, 3 clash attempts and 3 disc kills (front, right, behind); the left and behind-right throws missed. Water falls run after that on Rooms. Crop 560x315-ish around the action, the way real_disc_landing_close.mp4 was done.

## Running on the Windows PC itself
- Bridge: BfuBridge mod on 127.0.0.1:17777. The game must be the foreground window, or its loop stalls.
- The "Sign in required" popup: click only "Not now" (UIAutomation script C:\Users\Public\claude_front.ps1). Never sign in.
- Mac-only paths in old notes (/private/tmp/...) don't exist here.
