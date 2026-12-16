# allen-bot design log

Private to `policy/allen/rl` (see POLICY_PRIVATE.md). Running record of decisions, open questions and parked ideas.
Update this whenever we decide something, even mid-tangent.

## !! COMPETITION CONSTRAINT (found 2026-12-13, training/README.md on main)

Submissions get ONLY the stock 179-float obs via `act(obs) -> action(5)`, must run < 5 ms mean and p95 on CPU (`scripts/validate_agent.py`), and the live Steam bridge (`training/bridge_obs.py`) also produces only the 179. Formats: ONNX, .pt, .npz MLP, or a custom Python class with `act` + optional `reset` (=> stateful, can remember past ticks).
=> Grid, opponent tells, arena ID, my timers etc. (D5, D9, D10, D11 parts, v1 list) are NOT available at tournament time unless the shared obs contract on main changes for everyone.
Derivable inside a stateful custom agent: opponent facing ~ move direction history; charging ~ opponent stops moving (charge_move_speed_multiplier = 0); disc owner by tracking spawn near player; disc on floor / lethal from speed; time left by counting ticks; LSTM memory.
Pending user decision: (1) work within 179 + memory + derived features, or (2) propose richer shared obs on main.
Also: main already has `training/train_ppo.py` (CleanRL PPO + PFSP league, curriculum 2p->4p->6p, Rust event rewards) — shared infra, fair to use. Tournament = 6-player FFA, 60 Hz, 75 s rounds, sudden death from 45 s.

## Decisions

| # | Date | Decision | Why |
|---|---|---|---|
| D1 | 2026-12-13 | Train with **PufferLib** (PPO / PuffeRL). Pin one version; read its own examples, not old tutorials (3.0 removed `pufferlib.make`/`emulate`; 5.0 needs C/CUDA toolchain to train). | Fastest single-machine RL; fits the fast Rust sim. |
| D2 | 2026-12-13 | **No power-ups** assumed. Drop power-up flags, books, shield, explosive from obs. | Competition setting. |
| D3 | 2026-12-13 | **Structured-state "e2e"** inputs, not pixels, not heavy hand-made strategy features. Light cleanup only (relative positions, normalized, one-hot states, fixed slots + exists flag). | Pixels too slow; strategy features cap the bot. |
| D4 | 2026-12-13 | Frame is **egocentric, translated only (not rotated)**: positions relative to me, world "up" stays up. | Move actions are world-frame. |
| D5 | 2026-12-13 | **Map encoding = egocentric grid** (wall / out-of-bounds / hazard etc. around the bot). Rays may stay as a cheap far-sight supplement. | User choice; sees gaps/corners rays miss. |
| D6 | 2026-12-13 | Add **out-of-arena timer** (`oob_timer`, normalized so 1.0 = about to die), plus falling + `fall_timer`, zone in/out + distance to zone edge. | Bot can't otherwise tell how close it is to dying. |
| D7 | 2026-12-13 | Shared sim speed work goes to `main` (session "sim-speedup", branch perf-sim-speedup). Only policy stuff lives on this branch. | Competition rule; sim is shared infra. |

| D8 | 2026-12-13 | **Discs and players are NOT in the grid**: they're entity lists (rel pos + velocity, any distance). Grid = terrain only. | Max disc speed 38 u/s: a ±5 grid gives only 0.13 s warning; a list with velocity sees a throw instantly from anywhere. |
| D9 | 2026-12-13 | Grids: **near 15x15 @ 1 u/cell (±7 u)** = one dash (6.6 u) + slash range (1.9 u); **far 11x11 @ 4 u/cell (±22 u)** = arena layout. Channels: wall, out-of-bounds/pit, hazard, breakable. | Sized for melee/dash decisions; supersedes the 11x11 near-grid proposal. |
| D10 | 2026-12-13 | Each opponent (all 5, not just far ones): direction unit vector + distance, holding disc, aiming/charging + charge level, facing, plus slashing/dashing/cooldowns. | User: far players just need direction + distance + holding/aiming; same list is cheap enough to use for everyone. |

Speed facts (`data/game_constants.json`): walk 8.46 u/s; dash 33 u/s x 0.2 s (6.6 u), cd 0.55 s, invuln 0.2 s; slash range 1.92 u, active 0.2 s, cd 0.66 s, lunge 18.9 u/s; disc tap 25.6 u/s, max charge 38.4 u/s, radius 0.41, pickup radius 1.24; round max 75 s.

| D11 | 2026-12-13 | **Drop the far grid for v1.** Map input = near grid 15x15 + 16-32 rays (far sight) + my position + arena-ID one-hot (if Q1 = known maps) + zone. | Far-grid jobs already covered by rays, position, arena ID, player list, zone. Revisit if new maps appear or bot runs into dead ends. |

| D12 | 2026-12-13 | Trajectory predictor comes **after** baseline (option A, A/B tested). Its danger output is **an extra channel on the same 15x15 near grid** (wall, pit, hazard, breakable, danger). | Same grid = path lines up with walls so the CNN sees bounces. Separate coarser danger map (e.g. 2 u/cell, ±15 u, ~0.4 s warning) only if bot reacts too late; disc list already gives long-range warning. |

| D13 | 2026-12-13 | **No latency**: bot acts every tick, no reaction delay / frame-skip (for now). | Near grid then gives ~0.18 s (max-charge) / 0.27 s (tap) warning = ~9 decisions; enough to walk (0.11 s) or dash (0.03 s, 0.2 s invuln) out. Point-blank throws handled by opponent tells. Recompute if competition adds delay. |
| D14 | 2026-12-13 | **Actions** = sim's 1 stick + 3 buttons (`ParsedAction`: move x/y clamped to unit circle, aim = move direction; throw_hold, dash, slash). Policy outputs **MultiDiscrete**: stick 16 dirs + no-move (17), throw hold/release (2), dash (2), slash (2). | Discrete learns faster/more stably in PPO than continuous+thresholded buttons. Upgrade to 32 dirs or add slow-walk if long throws miss (22.5 deg steps ~3 u error at 15 u). |

| D15 | 2026-12-13 | **Trainer = PufferLib 3.0 in WSL2 Ubuntu-24.04** (user confirmed). Clone at `~/bfu-allen-rl` (pulls from the Windows repo), venv py3.12, torch cu132, rustup. Run: `wsl -d Ubuntu-24.04 -- bash <scratchpad>/wsl_run.sh -m allen_bot.train_puffer ...`. | PufferLib refuses Windows builds. |
| D16 | 2026-12-13 | **Scripted aimbot opponents** `allen_bot/aimbot.py`: vectorized numpy over 179 obs + arena w/h; priorities parry (armed only; unarmed slash = disarm) > dodge-dash > lunge-range melee (4.5 u, slash lunges) > retreat when can't slash > lead-aim intercept shot (0.12 s charge, release when facing . aim > 0.995) > fetch/recall; wall/hazard/zone repulsion; `skill` knob scales reaction prob + aim noise. Results (power-ups off, 3v3 seats): **67% vs chaser, 83% vs spammer, 57% vs aimbot:0.5**. Weak spot: hazard deaths. Eval: `python -m allen_bot.eval_bots --a aimbot --b chaser`. | Strong, cheap, tunable training opponents. |
| D17 | 2026-12-13 | **Dense reward** `allen_bot/reward.py`: sparse (win +1, kill +0.35, death -0.35, parry +0.1, avoidable death -0.15) + **potential-based shaping** gamma*Phi(s')-Phi(s) with Phi = -danger(incoming lethal disc) + armed - hazard proximity - zone distance (sudden death) + aim alignment; Phi := 0 on dead seats; `shaping_scale` annealed 1 -> 0. Checked: per-step mean ~0, ~49% of steps nonzero. | Potential-based shaping speeds learning without changing the optimal policy. Bug caught: zero obs on dead seats read as 'touching hazard' (+0.1/tick) -> masked. |

| D18 | 2026-12-13 | **Play with the stock 179 obs only** (competition contract). Richer-obs ideas parked; LSTM infers hidden state. | See ARCHITECTURE.md §4. |
| D19 | 2026-12-13 | **Action-repeat 2 (30 Hz decisions) + gamma 0.998**; potential shaping applied once per decision. | At 60 Hz/gamma .995 the win reward is discounted to ~0. ARCHITECTURE.md §3. |
| D20 | 2026-12-13 | **Policy net**: shared per-entity encoders (opponents, discs) + masked mean/max pool + nearest-slot embeddings -> MLP 256 -> LSTM 256 -> MultiDiscrete heads. ~0.5M params. | ARCHITECTURE.md §6. |
| D21 | 2026-12-13 | **Match layout**: 3 learner seats + 3 opponents (60% aimbot skill 0.3-1, 20% chaser, 20% spammer). Eval: 1 learner vs 5 (chance 16.7%). | ARCHITECTURE.md §2, §8. |
| D22 | 2026-12-13 | **BC warm start from aimbot** + critic warm-up before PPO. | v1 from scratch learns slowly (0% vs aimbots at 4M). |
| D23 | 2026-12-13 | **Submission = numpy LSTM** `allen_bot/submission.py` (`AllenBot`, action repeat built in), weights via `python -m allen_bot.submission export ckpt.pt weights.npz`. | No torch at play time; <5 ms budget. |
| D24 | 2026-12-14 | **Drop PuffeRL, write our own PPO loop** (keep Rust VecSimCore). | PuffeRL ignores masks (32% dead rows), no LSTM reset, reward clamp; we already have fast envs, which is PufferLib's main value. |
| D25 | 2026-12-14 | **No LSTM: MLP + frame stack** plus engineered history features. | Obs is near-Markov (pos+vel); memory mainly recovers opponent cooldown windows and disc curvature. Simpler PPO and submission. |
| D26 | 2026-12-14 | **Physics preprocessing**: disc trajectory rollout (time to closest approach, miss distance, wall-hit) and **dash trajectory** (a dashing player's path over the next frames is fixed by physics). | Exploit known deterministic physics instead of making the net learn it. |
| D27 | 2026-12-14 | **Prune power-up inputs** in our encoder (self powerups, opp shield, disc explosive, books). | Competition assumes no power-ups. |
| D28 | 2026-12-14 | **Obs v2 rule change on main** (separate session): per-opponent facing/aim, charge level, is_charging (has_boomerang already present), versioned so v1 agents still work. | User: these must be part of the rules. |
| D29 | 2026-12-14 | Reward changes for next run: death -0.5, extra -0.15 for dying unarmed, parry reward fades with shaping, small throw cost, armed potential 0.15; adaptive LR targeting KL ~0.01, 4 epochs, ent 0.001. | Bot trades 1-for-1, throws early and dies unarmed; LR decayed to 18% while KL was already tiny. |
| D30 | 2026-12-14 | **Map data becomes a shared rule** (obs v2 session): full static arena geometry given to agents once per round via an optional hook (`map_info`), plus dynamic map state if available; agents encode it however they like. Lets our disc/dash predictors bounce off real walls. | Rules were silent; quietly bundling the public arena JSONs would be a gray-area edge. |
| D31 | 2026-12-14 | **Obs v2 rule = only what a human sees.** Remove power-up fields and own dash/slash cooldowns; no round clock. Add opp facing, charging + charge level, dashing/slashing flags (1 while active, no timers), stunned/falling, stable ids; discs get acceleration, owner id, dropped flag, stable id; zone center, alive count, map_info. | Fairness: bots get the same info a human player has; hidden internals must be inferred. |
| D32 | 2026-12-14 | **Privileged critic (239 training-only floats, `privileged.py`) + long-lived warm-started critic (`critic.pt` / `--critic-init`).** Critic fuses actor's 770 features with exact 60 Hz timers/cooldowns/stats for all 6 seats, opponent bot types + aimbot skills, opponents' 16-ray clearances, exact round clock, arena geometry metadata, current `shaping_scale` + `Phi(s)`, and per-disc threat to other alive players. Never touched by actor or exported to submissions. | Reduces value variance under obs v2 partial observability without violating tournament rules; warm-starting one critic across runs avoids re-learning `V(s)` from scratch. |

## Planned observation (v1 target) — reviewed 2026-12-13

Legend: KEEP / MAYBE / TOSS / LATER (A/B test after baseline).

- **Me** — KEEP: abs pos, vel, facing cos/sin, holding disc, dash cd, slash cd, charge level, dashing, slashing, stun timer, invuln timer, falling + fall timer, oob timer. MAYBE: wet floor / slide factor. TOSS: lunge state (covered by slashing), raw internals (drag, aim_move_lag...), power-up flags.
- **Opponents x5** (nearest first) — KEEP: direction unit vec + distance, vel, alive/exists, holding disc, charging + charge level, facing, slashing, dashing, dash cd, slash cd, stunned, invulnerable. MAYBE: score/kills. TOSS: shield.
- **Discs x12** (nearest first) — KEEP: rel pos, vel, mine, state one-hot (out/returning/floor/held), can pick up, owner slot, lethal (speed > min_lethal_speed). MAYBE: return timer. TOSS: bounces, spin/visuals, explosive/fuse. LATER: predicted-path numbers.
- **Map** — KEEP: near grid 15x15 (wall, pit, hazard, breakable), rays 16-32, zone radius + center / distance to edge. MAYBE: arena ID one-hot (Q1), switch/moving-wall state. TOSS: far grid (D11). LATER: danger channel (D12).
- **Match** — KEEP: time left, players alive. MAYBE: my last action.
- Size: ~240 floats + 900-cell grid.

## Plan / order of experiments

1. Baseline: PufferLib on stock 179-float obs (`VecSimCore`, built-in bots as opponents).
2. Add opponent tells + disc state + timers (no predictions).
3. Swap map encoding to egocentric grid.
4. Optional: disc trajectory prediction features (time-to-closest-approach, miss distance, wall-hit-first). A/B test vs. without.
5. Self-play with **opponent pool** (frozen past snapshots, PFSP) + fixed scripted bots as eval. Avoid naive self-play (win rate sits at 50% while real skill collapses).

## Open questions

- **Q1**: Competition on known arenas only, or new maps too? (decides arena one-hot)
- **Q2**: Grid size / resolution / channels. **Proposal (2026-12-13, not yet confirmed):** two egocentric grids — near 11x11 @ 1 unit/cell (+-5 units, precise dodging/corners) + far 11x11 @ 4 units/cell (+-22 units, whole arena). ~4 channels (wall, out-of-bounds/pit, hazard, breakable) -> ~970 floats, small CNN. Scale facts: player radius 0.5 (1 unit wide); arenas ~24-50 x 24-43 units (`enclosed` smallest, `clouds` largest).
- **Q3**: Custom obs in Python (from `get_snapshot`, slow) vs. Rust on this branch (fast, must merge main often) vs. ask `main` for a generic raw-state array API.

- (User 2026-12-13: KEEP all MAYBE inputs.)
- **Q4**: Disc trajectory predictor in v1 or later? Design: one Rust predictor (roll each flying disc ~0.5 s with the sim's own disc physics: bounces + return curve) feeding (a) per-disc numbers (time to closest approach, miss distance, wall-hit-first) and (b) near-grid danger channel. **DECIDED 2026-12-13: option A** (baseline first, add predictor later as A/B test) -> see D12.

## Parked ideas (tangents to revisit)

- "Brightness" future-trajectory heatmap of discs: **put it on the NEAR grid as a danger channel** (bright = arrives soon), not the far grid (4 u cells too coarse to dodge a 0.8 u disc; far discs already in the list). Main value: wall-bounce shots the list can't express. Run as an A/B experiment after step 3. Caveat: returning discs steer to owner, so the prediction can lie; needs per-disc rollout in Rust. (Discussed 2026-12-13; far grid stays dropped per D11.)
- Reward shaping early (hits, pickups), annealed off later.
- Small MLP + LSTM policy.

## Facts about the env (as of 2026-12-13)

- Use `VecSimCore.step_into(...)` with preallocated numpy buffers (GIL released) for the PufferLib wrapper: ~500k env-steps/s vs ~180k with `step()` (branch claude/perf-sim-speedup-b97386, pending PR to main).

- Stock obs: 179 floats/player, built in `sim_core/src/sim.rs` `write_observations`. Layout: me 0-14, 5 opponents x7 15-49, 12 discs x7 50-133, 4 books x3 134-145, 16 rays x (wall, hazard) 146-177, zone 178.
- Actions: 5 floats [move x, move y, throw, dash, attack].
- `VecSimCore.step(actions, bot_types)` batches N envs, returns obs/rew/alive/done/trunc/winner/tick_stats/final_obs; built-in bots: random, chaser, spammer.
- ~90 extra per-player/disc fields available via `get_player_state` / `get_boomerang_state` / `get_snapshot` (e.g. `oob_timer`, `stun_timer`, `charging`, `return_timer`, `state`, `owner_id`).

| D33 | 2026-12-15 | Main reworked sudden death (rectangular `live_bounds` + 3.75 s OOB countdown). Obs v2 zone fields -> live rectangle + OOB flags, no timers (obs-v2 session). Fire is power-up only -> ignored. Fine-tuning shipped v2 on the new physics (`runs/ppo_v2_ft1`). | Keep obs matching what a human sees; sim parity changes need a retune. |
| D34 | 2026-12-15 | ft1/final beat shipped v2 (greedy: aimbot 22.0 vs 15.0%, chaser 40.5 vs 36.0%, kills/seat +30-45%; n=200). Obs is now 277: `adapt_obs_277` maps it to the 269 net layout (rect -> zone center/radius, OOB flags dropped) instead of widening the net. Fine-tune 10M on new sim (`runs/ppo_v2_ft2`). | Reuses trained weights with zero arch change; OOB is roughly position-vs-rect. Widen later only if evals show OOB deaths. |
| D35 | 2026-12-15 | ft2 (10M more on 277 sim) = ft1/final within CI (greedy aimbot 22.0 vs 23.5%, chaser 37.5 vs 40.0%). Shipped ft1/final as weights_v2.npz; validator PASS p95 1.34 ms. Plateau -> change training distribution next, not length. | Same setup longer gives no gain since ~16M; need harder/more diverse opponents. |
| D36 | 2026-12-15 | Self-play pool rebuilt for the MLP+features net (`snapshot.py` owns a FeatureExtractor over opponent seats; greedy frozen past selves; recency-weighted, oldest kept as anchor). PPO flags `--snapshot-prob/--snapshot-every/--snapshot-max`. Run ft3: init ft1/final, 40% of opponent seats = past selves, snapshot every 2M, 20M. | Plateau vs fixed bots since ~16M: scripted opponents are exploited; self-play gives a moving, human-like target. Eval stays vs aimbots/chasers so progress is comparable. |
| D37 | 2026-12-15 | ft3 self-play (40% past selves, 20M) did not beat ft1/final vs fixed bots (greedy aimbot 18.0 vs 23.5%, chaser 38.8 vs 40.0%; within CI). Next: ft4 = lr 3e-4, ent 0.003, 20M, no self-play, from ft1/final. | Second lever after "longer" (ft2) failed; tests whether a step-size/exploration change escapes the plateau. If ft4 also flat -> call converged for this arch+reward. |
| D38 | 2026-12-15 | ft4 (lr 3e-4, ent 0.003, 20M) flat/worse vs ft1/final (greedy aimbot 16.5 vs 23.5%, chaser 33.0 vs 40.0%). Three levers (longer, self-play, step size/exploration) gave no gain -> CONVERGED for this arch+reward at ~23% vs aimbots / ~40% vs chasers (1v5, chance = 16.7%). Keep ft1/final shipped. | Further gains need a structural change (reward design, opponent modelling, bigger net, or a sim speedup for far more samples), not tuning. |
| D39 | 2026-12-15 | Profiled env.step (128 envs x 3 seats, CPU): 5.6k dec/s; numpy disc-bounce `circle_cast` = 51% of time, features total 68%, aimbot 11%, Rust sim ~10%. The sim-speedup branch can only win <=10%; deprioritized. Real speed lever: vectorize `circle_cast` (8560 python-level calls per 40 steps) or move rollouts to Rust. | Measure before merging infra. |
| D40 | 2026-12-15 | Multi-arena disc casts: all 79 arenas padded into one wall stack (S<=622 segs, C<=563 circles) so `_batch_circle_cast` does one batched cast instead of a python loop per arena (214 calls/step). Falls back to the loop for K>1200. env.step 5.6k -> 10.8k dec/s (1.9x, CPU profile). Equal to the loop on hit/dist/interactive; normals differ only on exact-tie order. | D39 bottleneck. Submission (single arena) path unchanged. |
| D41 | 2026-12-15 | Score-aligned reward test (ft5): kill 0.333 (=1/3 of win, matches 3xwins+kills), death -0.50 -> -0.15, unarmed_death -0.15 -> -0.05, throw_cost -0.03 -> 0; bad_death, parry, shaping unchanged. New `--reward KEY=VAL` flag. Separate critic file (shared_critic_v2_r2.pt), 20 critic warmup updates. 20M from ft1/final. | Score has no death term; old -0.5 made a 1-for-1 trade net negative (+0.35-0.5) -> passive play. Keep a small death cost since gamma 0.998 (~16 s horizon) undervalues staying alive for the round win. |
| D42 | 2026-12-15 | ft5 (score-aligned reward) final beats ft1/final on tournament score/seat (greedy 3xwin+kills): aimbot 1.98 vs 1.61 (win 25.5 vs 23.5%, k/seat 1.21 vs 0.90), chaser 2.63 vs 2.67 (flat). Total 4.61 vs 4.28. SHIPPED ft5/final; validator PASS p95 1.03 ms. | Kills up ~+0.3/seat vs aimbots, beyond noise; reward lever worked where tuning levers (D38) did not. Next: push further on this reward (more steps / death 0 variant). |
| D43 | 2026-12-15 | ft6 (+20M same reward from ft5/final) no gain: greedy score/seat 4.45 (final) / 4.40 (best) vs ft5 4.61. Keep ft5. Next: ft7 = death 0, unarmed_death 0 (bad_death kept), 20M from ft5/final. | Longer on the same reward plateaus; test whether fully removing the death cost adds kills without losing round wins. |
| D44 | 2026-12-15 | ft7 (death 0, unarmed_death 0, 20M from ft5/final) no gain: greedy score/seat 4.52 (best) / 4.29 (final) vs ft5 4.61. CONVERGED for v2 MLP: 5 levers since ft1 (longer x2, self-play, step size, reward x2) and only the score-aligned reward (ft5) helped. Keep ft5 shipped. | Further gains need structure: bigger/recurrent net, opponent modelling, or far more samples (Rust rollouts). |
| D45 | 2026-12-16 | League v1 (`league_run.py`): per round, main-exploiters EA (score reward) + EB (patient, death -0.5) and from round 2 a league-exploiter LE (vs all past mains), all 1v1 vs frozen opponents, 10M each in parallel; then main 20M in 6p FFA with 50% of opponent seats from the pool (all exploiters + past mains), sampled by PFSP weight max(0.05,(1-p_main_win)^2); eval = league_eval_v2 + duels. 3 rounds overnight from ft5. Round-1 EA = league_expl1 (20M). New flags: `--active-players`, `--pool-ckpts`, `--pool-weights`; `duel_eval.py`. | Allen beat ft5 by baiting a whiff (trace 20261216_004512): ft5 commits dash+slash from out of range because scripted training opponents never punish it; self-play (ft3) shares the flaw. Exploiters supply the missing punishing opponents end-to-end, no hand-coded bot. Sanity: ft5 vs ft5 duel = 50.5%. Early hint: sampled ft5 beat greedy ft5 ~63% in 1v1 (greedy may be predictable). |
| D46 | 2026-12-16 | Anti-idling: `nav.py` = per-arena 1 m walkability grid (floor minus walls with player-radius pad minus lethal hazards) + all-pairs walking distance (numpy relaxation; cache runs/nav_cache.npz, 27 MB; 0.15 ms per 384 lookups). RewardCfg `w_nav` = potential on walking distance to the nearest enemy beyond 5 m (cap 30 m), `idle_pen` = per-decision penalty for moving < 1 m/s while every enemy is > 8 m walking distance. New metric `idle_far` (share of alive decisions idle while far). Baseline: ft5 idle_far = 17.4% in 1v1 (random policy ~30%). League switches to w_nav=0.1, idle_pen=0.0005 from round 2 (round 1 runs on the old reward). | Allen saw bots standing still behind walls when the enemy is far. Cause: straight-line approach shaping rewards pressing into a wall as much as walking around it, and the MLP has no path info. Walking-distance shaping is potential-based (doesn't change the optimal policy), the idle penalty is small (~0.08/episode at ft5's idle rate). Known gaps: moving walls (whisk, four_cogs) not modelled; 1 m grid + 0.5 m pad marks wall-hugging cells blocked (snapped to nearest walkable). |
