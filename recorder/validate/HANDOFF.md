# Sim-parity handoff (2026-12-13)

Goal: make sim_core match the real game. Commit and push to main (pull before every push; see CLAUDE.md). Don't train bots.

## State
- Verify every change with: pytest -q tests; python recorder/validate/sim_core_parity.py (plus recordings/scripted_physics/*.jsonl); python recorder/validate/trace_parity.py --check (it must print OK).
- Recent fixes: disc-disc clash (Unity CircleCast rules), StopDashOnHazards timing, contact skin, kill timing, disarm, parry sweep delay, moving-wall state loader (apply_moving_walls; NOMW=1 turns it off).
- Known unmodellable error: RotateSnapTo interpolation loss (see VALIDATION.md). Don't fit it.

## Open items
1. Maze moving walls: done (2026-12-13), no new recording needed. The 141 Maze rounds in C:\Users\Allen\bfu-data\recordings already hold about 140 switch flips and 3380 moving-wall ticks. Wall trajectories (PreMoving 0.2 s, ease-out move) match the sim tick for tick, and players near moving walls have 0.02 wu p99 one-step error. Switch triggers were reworked to fit the recorded flip ticks: slash vs the 2x2 switch box (polygon SAT, not a circle), using swing state from tick start (a same-tick shield hit doesn't cancel the flip); disc trigger radius 0.7125+0.01 wu at the tick-start position; enter-only (Boomerang.switch_touch); knocked-loose discs excluded; the near-owner exception removed. sim_core_parity audits switch_slash/switch_disc: 68/71 and 67/68 match, 0 sim-only. Left: 3 one-tick lunge swings (r15 t338, r36 t153, r50 t629) and r77 t538.
2. Parry timing: analysed (2026-12-13, the 03:50-04:00 Enclosed rounds in C:\Users\Allen\bfu-data\recordings). One-step parity is tight, and all deflect events now match (parry, knock, disc_clash: all "both"). Fixed: Dropped-disc knocks are audited as "knock", not "parry", and the owner can't catch a disc on the tick it clashes (5/5 real cases catch the next tick). The grid produced only about 2 real parries in 8 min: the slot-0 slash offsets rarely land, so the run gives little parry-window data. Widen or retime the offsets before re-running if parry timing needs more evidence.
3. Players who die in only one of real/sim: `trace_parity.py --deaths` lists them. Over all 292 PC recordings (4042 windows) there were 249: 200 real-only, 49 sim-only. Most follow drift of 1+ wu, but a cluster had almost no drift (<0.1 wu) with a Throwing disc 1.46-1.71 wu away. In that band 113 of 114 real players die: 18 that tick, 95 the next. Model added: besides the 1.46 wu post-move check, a disc that was Throwing at tick start with its trigger touching the DamageCollider (0.7125+0.9975 = 1.71 wu, tick-start positions) kills that tick. Per death event: 277 exact-tick disc kills vs 254 before, false-kill ticks 18 vs 17. One-sided deaths now 243 (192 real-only, 51 sim-only). Applying the same path to Returning/Free discs added more false kills than hits. Left: most real-only deaths are melee or come after drift; start with the low-drift entries in `--deaths`.
4. Real-game close-ups for the animation session: done (2026-12-13). 12 clips in captures/real2_*.mp4 (gitignored, on the PC), indexed with event times in captures/real_index.md: 4 dashes, 1 armed slash that becomes a slash kill, 3 clashes, 3 disc kills (front/right/behind), 1 water fall. Missing: disc kills from the left and behind-right, and a second water fall. Re-run `director.py real2` (game in the foreground) if they're needed.

## Running on the Windows PC itself
- Bridge: BfuBridge mod on 127.0.0.1:17777. The game must be the foreground window, or its loop stalls.
- The "Sign in required" popup: click only "Not now" (UIAutomation script C:\Users\Public\claude_front.ps1). Never sign in.
- Mac-only paths in old notes (/private/tmp/...) don't exist here.
