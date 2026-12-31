# allen-bot handoff (for agy / any agent) — 2026-12-14

**Out of date, kept for the history. How we work now: `allen_bot/TOOLS.md`; what we know: the end of `allen_bot/DESIGN_LOG.md`.**

Read first: `POLICY_PRIVATE.md`, `AGENTS.md`, `allen_bot/DESIGN_LOG.md` (decisions D1–D31), `allen_bot/ARCHITECTURE.md`
(rationale + iteration log with every result). Branch: `policy/allen/rl` (private; push only here). Never touch other
`policy/*` branches. Shared sim changes go to `main` only.

## State
- Shipped: v3 @ 32M (DAgger init → PuffeRL PPO, LSTM), `allen_bot/weights.npz`, `AllenBot(greedy=True)`, obs v1 (179).
  League eval 1 vs 5: 10.9% vs aimbots, 24.4% vs chasers (chance 16.7%). Tournament runner: #1 vs 5 chasers.
- Obs v2 is on main and merged here: 269 floats, human-visible info only, opt-in via `obs_version = 2`; agents also get
  `map_info` per round and `map_state` per tick. See `training/README.md`.
- Training runs in WSL Ubuntu-24.04 clone `~/bfu-allen-rl` (pull from `/mnt/c/Users/Allen/src/bfu-bots`), venv `.venv`,
  CUDA torch. Run commands via a `.sh` file (LF endings): `wsl -d Ubuntu-24.04 -- bash /mnt/c/.../script.sh`.

## Next task (decided with Allen, in order)
1. **Own PPO loop** replacing PuffeRL (`allen_bot/train_puffer.py` is the reference): CleanRL style, uses
   `allen_bot/env.py` `AllenVecEnv` (switch to obs v2). Must: mask dead rows out of the loss, adaptive LR targeting
   approx-KL ≈ 0.01, update_epochs 4 (critic more epochs than actor), ent 0.001, gamma 0.998, frame_skip 2.
2. **No LSTM: MLP + frame stack** (last 4 decisions) + engineered features.
3. **Physics preprocessing in numpy** (must also run in the submission, <5 ms):
   disc rollout using sim constants and `map_info` walls → time to closest approach, miss distance, wall-hit; dashing
   player path. Test against the real sim.
4. **Prune** nothing extra needed: v2 already has no power-up fields.
5. **Privileged critic** (full sim state, training only) and keep one long-lived critic warm-started across runs.
6. **Reward (D29)**: death −0.5, extra −0.15 for dying unarmed, parry reward fades with shaping, throw cost ~−0.03,
   armed potential 0.15.
7. Warm start: DAgger from `allen_bot/aimbot.py` (see `allen_bot/bc.py`) on the new obs/net, then PPO.
8. Compare vs shipped with `allen_bot/league_eval.py` (big n, 95% CI). Ship only if clearly better; validate with
   `python scripts/validate_agent.py --agent allen_bot/submission.py:AllenBot --with-env`.
Log every result in ARCHITECTURE.md iteration log and decisions in DESIGN_LOG.md; commit + push after each verified step.
