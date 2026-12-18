# allen-bot policy registry

Every policy that converged or shipped: what it is, how to rebuild it, how it scored.
Decisions and reasoning: `DESIGN_LOG.md`. Rationale and the iteration log: `ARCHITECTURE.md`.

**Eval standard** (all numbers below unless noted): `python -m allen_bot.league_eval_v2 --ckpts ... --min-episodes 200`.
- 1 learner seat vs 5 opponents (chance = 16.7%).
- `win %` is greedy, with ± about 6 points (95% CI at n=200).
- `k/seat` is kills per seat.
- Tournament score = 3×wins + kills.
- Always league-eval both `best.pt` and `final.pt`: training-time `best.pt` is picked on small, noisy evals and often loses.

## Current ship: `weights_v2.npz` = `runs/d64/M/ckpt_4M.pt` (2026-12-18, D64; route input + route imitation)

| vs aimbots | vs chasers | Score/seat total | Reach drill | Latency |
|---|---|---|---|---|
| **23.5%** (k/seat 1.26) | **49.5%** (k/seat 2.08) | **5.53** (r5: 5.19) | 64% (r5 52%) | p95 1.96 ms, validator PASS |

n=400 greedy, 6p. Zone deaths/game 0.08 / 0.04 (r5 0.155 / 0.04). 1v1 vs r5 57%. Stuck score 2.3% (r5 0.6%).
Needs `on_round_start(map_info)` (builds + warms the route, 0.1-0.3 s) and `observe_map` (gates/crates).

## Previous ship: `weights_v2.npz` = `runs/league/r5/M/final.pt` (2026-12-16, D49; league round 5, OOB inputs)

| vs aimbots | vs chasers | Score/seat total | Latency |
|---|---|---|---|
| **24.2%** (k/seat 1.29) | **41.1%** (k/seat 1.74) | **4.99** (ft5: 4.12) | p95 1.20 ms, validator PASS |

n=400 greedy. Beats ft5 67% in 1v1 duels. Recipe: league_run rounds 1-5 from ft5 (D45-D48).

## Previous ship: `runs/ppo_v2_ft5/final.pt` (2026-12-15, D42; score-aligned reward)

| vs aimbots | vs chasers | Latency |
|---|---|---|
| **25.5%** (k/seat 1.21) | **36.5%** (k/seat 1.54) | p95 1.03 ms (budget 5 ms), validator PASS |

Score/seat (3×win + kills, greedy): aimbot 1.98 vs 1.61 (ft1), chaser 2.63 vs 2.67. Recipe: ft1/final + 20M with `--reward death=-0.15 unarmed_death=-0.05 throw_cost=0 kill=0.333` (see D41).

**Status: CONVERGED** for this architecture and reward (D38). Three levers gave no gain beyond the CI:
- training longer (ft2)
- self-play (ft3)
- a higher learning rate plus more entropy (ft4)

### Architecture (obs v2)
- **Input:**
  - The sim gives obs v2 at 277 floats.
  - `adapt_obs_277` maps it to the 269 layout: the live-bounds rectangle becomes the zone centre and radius, and the out-of-bounds flags are dropped.
  - `FeatureExtractor` then builds a 770-dim input: an id-aligned 4-frame stack plus engineered features and numpy physics rollouts of disc bounces and dash paths, using `map_info` walls.
- **Actor:** an entity MLP (no LSTM), 279,511 params. Action heads are MultiDiscrete (`ACTION_NVEC`). Decides every 2 ticks (`frame_skip` 2).
- **Critic:**
  - Uses privileged full state (`PrivilegedTracker`) and is used only in training.
  - One long-lived critic, `runs/shared_critic_v2.pt`, carried across runs.
- **Reward:** D29 (sparse win and kill terms plus potential-based shaping, annealed to a floor of 0.1).

### Recipe (WSL `~/bfu-allen-rl`, RTX 3080, about 4k decisions/s)
Settings shared by both PPO stages:
- 128 envs, 3 learner seats, `num_steps` 128
- opponent mix: aimbot / chaser / spammer = 0.6 / 0.2 / 0.2, with aimbot skill 0.3–1.0
- `target_kl` 0.01 (adaptive LR), 4 update epochs plus 2 extra critic epochs, minibatch 4096, clip 0.2
- gamma 0.998, GAE λ 0.95, `--privileged-critic`

1. **DAgger warm start from `aimbot.py`** → `runs/dagger_v2/bc.pt`
   - Settings: decisions 4000, 64 envs, 20 epochs, lr 1e-3, 4 DAgger iterations × 2500 decisions (10 epochs, lr 5e-4), skill 1.0, seed 7.
   - The full settings are in `runs/dagger_v2/args.json`; module `allen_bot.bc`.
   - Result: 8.2% vs aimbots, 25.9% vs chasers (sampled).
2. **PPO 50M** → `runs/ppo_v2_50m/best.pt`
   - `--total 50000000 --init runs/dagger_v2/bc.pt --lr 1.5e-4 --lr-max 1.5e-3 --ent 0.001 --shaping-anneal 0.6 --shaping-floor 0.1 --seed 42`
   - Result: 24.0% / 38.5%. Shipped as v2 on the old physics; it plateaued from about 16M.
3. **Fine-tune on the new sim** (sudden-death rectangle, parry, clash and squish changes) → `runs/ppo_v2_ft1/final.pt`
   - `--total 25000000 --init runs/ppo_v2_50m/best.pt --lr 1.5e-4 --lr-max 3e-3 --ent 0.001 --shaping-anneal 0.0001 --shaping-floor 0.1 --seed 0 --critic-init runs/shared_critic_v2.pt`
   - This was trained on the 269-float sim at commit 255003a; it runs on the 277 sim through the adapter.
4. **Export:** `python -m allen_bot.submission_v2 export runs/ppo_v2_ft1/final.pt allen_bot/weights_v2.npz`
5. **Validate:** `python scripts/validate_agent.py --agent allen_bot.submission_v2:AllenBotV2 --with-env`

Opponent pool for league training: see [OPPONENTS.md](OPPONENTS.md).

## History (newest first)

| Date | Policy | Obs / arch | Change | vs aimbots | vs chasers | Verdict |
|---|---|---|---|---|---|---|
| 12-15 | ppo_v2_ft7/best | v2 MLP | death 0, unarmed_death 0, 20M from ft5 | 26.0% (k 1.05) | 38.5% (k 1.53) | no gain (score/seat 4.52 vs 4.61) |
| 12-15 | ppo_v2_ft6/final | v2 MLP | +20M same reward from ft5 | 22.0% (k 1.28) | 30.5% (k 1.59) | no gain (score/seat 4.45 vs 4.61) |
| 12-15 | **ppo_v2_ft5/final** | v2 MLP | score-aligned reward (D41), 20M from ft1 | **25.5%** (k 1.21) | **36.5%** (k 1.54) | **SHIPPED** (score/seat 4.61 vs 4.28) |
| 12-15 | ppo_v2_ft4/final | v2 MLP | lr 3e-4, ent 0.003, 20M from ft1 | 16.5% | 33.0% | worse |
| 12-15 | ppo_v2_ft3/final | v2 MLP | self-play pool 40%, 20M from ft1 | 18.0% | 38.8% | no gain |
| 12-15 | ppo_v2_ft2/final | v2 MLP | +10M on the 277 sim from ft1 | 22.0% | 37.5% | no gain |
| 12-15 | ppo_v2_ft1/final | v2 MLP | 25M fine-tune on the new physics | 23.5% | 40.0% | shipped, then replaced |
| 12-14 | ppo_v2_50m/best | v2 MLP | 50M PPO from DAgger | 24.0%* / 15.0%† | 38.5%* / 36.0%† | shipped, then replaced |
| 12-14 | dagger_v2/bc | v2 MLP | DAgger from AimBot | 8.2% (sampled) | 25.9% (sampled) | warm start |
| 12-13 | v3 @32M | v1 LSTM (PufferLib) | DAgger + PPO 60M | 10.9% | 24.4% | shipped as v1, now retired |
| 12-13 | v6 | v1 LSTM | fine-tune of v3 with a harder opponent mix | ≈ v3 | ≈ v3 | no gain |

\* old physics. † the same checkpoint re-evaluated on the new physics.

## Next levers (not tuning)
1. Vectorize `physics.circle_cast` (51% of env time, D39); the sim-speedup branch only helps <=10%.
2. Reward redesign aligned with the 3×wins + kills score.
3. A bigger or wider net, or an out-of-bounds-aware input (widen to the native 277 layout).
