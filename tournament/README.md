# Bot tournament

One runner for every format: `python -m tournament --config <cfg.json> --mode <duel|ffa|bracket> --backend <sim|live>`.

## Entering a bot
Add an entry to the tournament config (copy `example_config.json`):
```json
{"name": "allen", "owner": "allen", "spec": "submissions/allen/policy.onnx"}
```
`spec` is anything `training.agents.load_agent` takes: `.onnx`, CPU `.pt`, `.npz`, `file.py[:Class]`,
`module:Class`, or `bot:chaser|spammer|random`. Relative paths resolve against the config file.
Submit a **built artifact** (model or script), never a link to your policy branch (AGENTS.md §4).
Check it first: `python scripts/validate_agent.py <spec>` (or pass `--validate` to the tournament).

## Modes
| mode | format | scoring |
|---|---|---|
| `duel` | 1v1 round robin, every pair `games_per_pair` times; a match is first to `rounds_to_win` | match wins, then round diff, Elo |
| `ffa` | pods of up to 6 (everyone if ≤ 6), `rounds_per_match` rounds per arena | per round: pod size − placement |
| `bracket` | single-elim 1v1, first to `rounds_to_win`; `--seed-from <duel results dir>` seeds it | champion |

Seats rotate every round and the arena rotates through `arenas` per match.

## Backends
- `sim`: Rust sim, fast; saves replays to `<out>/replays/` for `viewer/`.
- `live`: the Steam game through BfuBridge (`127.0.0.1:17777`). Every slot is driven by a tournament bot.
  Start the game with the BfuBridge mod loaded first. Use `live.arenas` in the config to restrict to maps
  with good sim↔game parity. Kill attribution isn't available live; wins/placements are.
- `--backend live --mock-bridge` runs the live code path against a sim-backed fake bridge (no Steam).

## Resume
Results append to `<out>/matches.jsonl` after every match (default out: `replays/tournaments/<name>_<mode>_<backend>`).
Re-run the same command to skip finished matches, e.g. after the game crashes mid-run.
Standings: `<out>/standings.md` and `standings.json`.

## Suggested event
```
python -m tournament --config cfg.json --mode duel --backend sim          # qualifying
python -m tournament --config cfg.json --mode ffa  --backend sim
python -m tournament --config cfg.json --mode bracket --backend live --seed-from replays/tournaments/<name>_duel_sim
python -m tournament --config cfg.json --mode ffa  --backend live          # final FFA in the real game
```
