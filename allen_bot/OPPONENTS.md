# Opponent pool (league training targets)

Machine source of truth: `~/bfu-allen-rl/runs/league/state.json` (WSL) — `league_run.py` reads it on resume.
Per-round sampling weights: `runs/league/rN/pfsp.json`. PFSP weight = max(0.05, (1 - main_win)^2), so the
opponents the main loses to most get picked most. Checkpoints live only in WSL `runs/` (gitignored).

Snapshot after round 5 (main win % = 1v1 greedy duel, r5 main vs that opponent, 200 eps, about ±7%):

| Opponent | Kind | r5 main wins | PFSP weight |
|---|---|---|---|
| `runs/ppo_v2_ft5/final.pt` | main (old ship) | 67.0% | 0.11 |
| `runs/league/r1/M/final.pt` | main | 55.0% | 0.20 |
| `runs/league/r2/M/final.pt` | main | 59.5% | 0.16 |
| `runs/league/r3/M/final.pt` | main | 50.0% | 0.25 |
| `runs/league/r4/M/final.pt` | main (D47+D48) | 48.0% | 0.27 |
| `runs/d64/M/ckpt_4M.pt` | D64 route net (SHIPPED 2026-12-18) | 57% (1v1 vs r5) | - |
| `runs/league/r5/M/final.pt` | main (shipped D49, replaced by D64) | - | - |
| `runs/league_expl1/final.pt` | EA r1 | 45.0% | 0.30 |
| `runs/league/r1/EB/final.pt` | EB r1 | 48.0% | 0.27 |
| `runs/league/r2/EA/final.pt` | EA r2 | 47.0% | 0.28 |
| `runs/league/r2/EB/final.pt` | EB r2 | 38.5% | 0.38 |
| `runs/league/r2/LE/final.pt` | LE r2 | 48.0% | 0.27 |
| `runs/league/r3/EA/final.pt` | EA r3 | 38.0% | 0.38 |
| `runs/league/r3/EB/final.pt` | EB r3 | 45.0% | 0.30 |
| `runs/league/r3/LE/final.pt` | LE r3 | 38.5% | 0.38 |
| `runs/league/r4/EA/final.pt` | EA r4 | 45.5% | 0.30 |
| `runs/league/r4/EB/final.pt` | EB r4 | 47.5% | 0.28 |
| `runs/league/r4/LE/final.pt` | LE r4 | 38.0% | 0.38 |
| `runs/league/r5/EA/final.pt` | EA r5 | 40.5% | 0.35 |
| `runs/league/r5/EB/final.pt` | EB r5 | 35.5% | 0.42 |
| `runs/league/r5/LE/final.pt` | LE r5 | 45.5% | 0.30 |

Scripted opponents (eval only, not in the pool): `aimbot`, `chaser` (see `league_eval_v2`).

Update this table after each league round (copy from `runs/league/summary.jsonl`).
