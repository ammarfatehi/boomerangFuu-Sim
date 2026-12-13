# Sim-parity handoff (2026-12-13)

Goal: make sim_core match the real game. Commit and push to main (pull before every push; see CLAUDE.md). Don't train bots.

## State
- Verify every change with: pytest -q tests; python recorder/validate/sim_core_parity.py (plus recordings/scripted_physics/*.jsonl); python recorder/validate/trace_parity.py --check (it must print OK).
- Recent fixes: disc-disc clash (Unity CircleCast rules), StopDashOnHazards timing, contact skin, kill timing, disarm, parry sweep delay, moving-wall state loader (apply_moving_walls; NOMW=1 turns it off).
- Known unmodellable error: RotateSnapTo interpolation loss (see VALIDATION.md). Don't fit it.

## Open items
1. Maze moving walls: the practice bots rarely hit switches. Add switch-hitting to recorder/scenarios/physics_tests.py, record Maze rounds, then check parity on wall-movement ticks.
2. Parry timing: the parry_grid scenario (physics_tests.py parry_grid <min> LevelEnclosed) ran 8 min; its recordings are on the PC in C:\Users\Allen\bfu-data\recordings (not yet analysed).
3. Players who die in only one of real/sim: run the deaths analysis on recordings/scripted_physics (a few disc kills at 1.0-1.9 wu that the free-run misses because of earlier drift).
4. Peer request (animation session): real-game close-ups, saved as captures/real2_<name>_<n>.mp4 with event times in captures/real_index.md. Run `director.py real2 <outdir>` on the PC as an interactive scheduled task (gdigrab can't capture over SSH). The 2026-12-13 run got 4 dashes, 2 slashes, 3 clash attempts and 3 disc kills (front, right, behind); the left and behind-right throws missed. Water falls run after that on Rooms. Crop 560x315-ish around the action, the way real_disc_landing_close.mp4 was done.

## Running on the Windows PC itself
- Bridge: BfuBridge mod on 127.0.0.1:17777. The game must be the foreground window, or its loop stalls.
- The "Sign in required" popup: click only "Not now" (UIAutomation script C:\Users\Public\claude_front.ps1). Never sign in.
- Mac-only paths in old notes (/private/tmp/...) don't exist here.
