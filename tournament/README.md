# Bot tournament

One runner for every format: `python -m tournament --config <cfg.json> --mode <duel|ffa|bracket> --backend <sim|live>`.

Participant guide, event format and organiser runbook: **[docs/TOURNAMENT.md](../docs/TOURNAMENT.md)**.

## Entering a bot
Each bot is a folder in `submissions/` (gitignored) with a `bot.json` (`{"name", "owner", "spec"}`, spec relative
to the folder). `python -m tournament.submissions --validate --builtins --out tournament/event_config.json`
finds them all, validates each, flags module-name clashes and writes the config. `spec` is anything
`training.agents.load_agent` takes: `.onnx`, CPU `.pt`, `.npz`, `file.py[:Class]`, `module:Class`, or `bot:chaser|spammer|random`.
Your own private bots live in the bot registry `~/.bfu/bots.json` (`--local`; entries: `id`, `name`, `spec`, optional `path`, `kwargs`), shared by Bot Match, tournaments and `scripts/real_match.py`. Submit a **built artifact**, never a policy branch (AGENTS.md §4).

## Modes
| mode | format | scoring |
|---|---|---|
| `duel` | 1v1 round robin, every pair `games_per_pair` times; a match is first to `rounds_to_win` | match wins, then round diff, Elo |
| `ffa` | pods of up to 6 (everyone if ≤ 6), one match per arena: sim `rounds_per_match` rounds, live first to `score_goal` | sim: a point per kill; live: match wins, then game points (kills) |
| `bracket` | single-elim 1v1, first to `rounds_to_win`; `--seed-from <duel results dir>` seeds it | champion |

Seats rotate every round and the arena rotates through `arenas` per match. The 2026-12-20 event plays
`rooms`, `maze` and `enclosed` only (see RELEASE.md).

## Backends
- `sim`: Rust sim, fast; saves replays to `<out>/replays/` for `viewer/`. Each player starts up to `game.spawn_jitter` arena
  units (default 1.5, 0 = off) from its spawn point, at a random clear spot, so deterministic bots do not replay the same
  rounds (a duel only has 2 spawn pairings). The real game spawns exactly on the points.
- `live`: the Steam game through BfuBridge (`127.0.0.1:17777`), using the same code as the viewer's Bot Match tab.
  Each match is one real game match: the game keeps score (`live.victory`: `kills` = the game's own rule, the default, or `survival` = last one standing)
  to `rounds_to_win` (duel/bracket) or `ffa.score_goal`, runs its own scoreboard/next-map/READY-GO, and its
  scoreboard is the result. Every bot runs in its own process. `live.sudden_death` (s, default 45 = the sim's) and
  `live.round_cap` (s, default 100: the round is skipped, no points) keep rounds short. Restrict maps with `live.arenas`.
  Start the game with the BfuBridge mod first; it may stay in the background.
- `--backend live --mock-bridge` runs the live code path against a sim-backed fake bridge that scores and pauses
  between rounds like the game (no Steam).

## Resume
Results append to `<out>/matches.jsonl` after every match (default out: `replays/tournaments/<name>_<mode>_<backend>`).
Re-run the same command to skip finished matches, e.g. after the game crashes mid-run.
Standings: `<out>/standings.md` and `standings.json`.

## Event
See the run order in [docs/TOURNAMENT.md](../docs/TOURNAMENT.md#organiser-runbook).
