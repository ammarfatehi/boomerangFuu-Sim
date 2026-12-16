# Opponent pool (league training targets)

Machine source of truth: `~/bfu-allen-rl/runs/league/state.json` (WSL) — `league_run.py` reads it on resume.
Per-round sampling weights: `runs/league/rN/pfsp.json`. PFSP weight = max(0.05, (1 - main_win)^2), so the
opponents the main loses to most get picked most. Checkpoints live only in WSL `runs/` (gitignored).

Snapshot as of round 3 (main win % = 1v1 greedy duel, r2 main vs that opponent, 200 eps, about ±6.5%):

| Opponent | Kind | Trained against / reward | r2 main wins | PFSP weight |
|---|---|---|---|---|
| `runs/ppo_v2_ft5/final.pt` | main (ship) | self-play, score reward (D41) | 57.0% | 0.18 |
| `runs/league/r1/M/final.pt` | main | league r1, score reward | 49.5% | 0.26 |
| `runs/league/r2/M/final.pt` | main | league r2, + anti-idle (D46) | 48.5% | 0.27 |
| `runs/league_expl1/final.pt` | EA exploiter r1 | ft5, score reward | 27.5% | 0.53 |
| `runs/league/r1/EB/final.pt` | EB exploiter r1 | ft5, patient (death -0.5) | 32.5% | 0.46 |
| `runs/league/r2/EA/final.pt` | EA exploiter r2 | r1 main, score + anti-idle | 37.5% | 0.39 |
| `runs/league/r2/EB/final.pt` | EB exploiter r2 | r1 main, patient + anti-idle | 33.5% | 0.44 |
| `runs/league/r2/LE/final.pt` | league exploiter r2 | all mains (PFSP) | 36.5% | 0.40 |
| `runs/league/r3/EA/final.pt` | EA exploiter r3 | r2 main | 27.0% | 0.53 |
| `runs/league/r3/EB/final.pt` | EB exploiter r3 | r2 main | 31.5% | 0.47 |
| `runs/league/r3/LE/final.pt` | league exploiter r3 | all mains | 28.5% | 0.51 |

Scripted opponents (eval only, not in the pool): `aimbot`, `chaser` (see `league_eval_v2`).

Update this table after each league round (copy from `runs/league/summary.jsonl`).
