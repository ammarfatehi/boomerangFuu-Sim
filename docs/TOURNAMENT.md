# Boomerang Fu Bot Tournament

Your bot plays everyone else's: 1v1s and free-for-alls, in the simulator and in the real Steam game,
streamed live with the game's own round flow.

## Format

| Stage | Where | Format | Decides |
|---|---|---|---|
| 1. Qualifier | Sim | 1v1 round robin, every pair twice, first to 3 rounds | Bracket seeding (match wins, then round difference, then Elo) |
| 2. Sim FFA | Sim | Everyone (pods of up to 6), 5 rounds per map | Sim FFA title (a point per kill) |
| 3. Bracket | **Real game** | Single elimination 1v1, first to 3 points | Duel champion |
| 4. Grand final | **Real game** | Everyone (up to 6) in one FFA, first to 5 points | Tournament champion |

Scoring follows the real game: **a point per kill** in every FFA (sim and real game), powerups off, homing on.
`live.victory: "survival"` switches the real game to a point for the last one standing instead.
Sudden death starts at 45 s, the same as in the simulator. A round still going at 100 s is skipped with no points.
**Maps: `rooms`, `maze` and `enclosed`** (the game's LevelRooms, LevelMaze and LevelEnclosed), in every stage,
sim and real game. Matches rotate through them in that order. These are the maps the simulator was
validated on against real-game recordings, so train and test on them.

Between stages we run 1000-game sim batches on screen, giving win rates with 95% intervals.

## What to submit

A folder, named after you (lowercase, no spaces), containing your bot and a `bot.json`:

```
yourname/
  bot.json
  yourname_bot/          <- your code, in a package named after you
    __init__.py
    agent.py
    weights.npz
```

```json
{"name": "Your Bot Name", "owner": "yourname", "spec": "yourname_bot/agent.py:MyBot", "character": "carrot"}
```

`character` is what your bot plays as in the viewer when somebody picks it: `avocado`, `coffee`, `bacon`, `donut`, `sushi`,
`eggplant`, `banana`, `milk`, `watermelon`, `ice_cream`, `bread` or `carrot`. Leave it out and it gets a random one. If two
players have the same character, the later ones wear hats.

`spec` is relative to the folder, and can be:
- `policy.onnx` (ONNX Runtime 1.32, CPU)
- `policy.pt` (PyTorch 2.15 CPU, a whole module or TorchScript)
- `weights.npz` (NumPy MLP)
- `file.py:Class` (any Python class with `act`)

A single model file with no `bot.json` also works; it's named after the folder.

**Name your code package after yourself** (`yourname_bot/`). In sim stages every bot shares one Python
process, so two people's `features.py` would collide. The checker rejects clashes, including with
this repo's own folders (`training`, `scripts`, `bfu_sim`, ...).

**Send a built artifact (code + weights), never a branch.** Policy branches stay private (AGENTS.md §4).

### The bot interface

The full, frozen contract is [docs/BOT_INTERFACE.md](BOT_INTERFACE.md); this is the short version.

```python
import numpy as np

class MyBot:
    obs_version = 2          # optional: 1 (179 floats, default) or 2 (277 floats)

    def reset(self):          # optional: start of every round
        ...

    def on_round_start(self, map_info):   # optional: static map (walls, hazards, spawns, zone)
        ...

    def observe_map(self, map_state):     # optional: every tick, before act (zone radius, moving walls)
        ...

    def act(self, obs: np.ndarray) -> np.ndarray:
        # float32 [move_x, move_y, throw_hold, dash, slash], move in [-1, 1], buttons in [0, 1]
        return np.zeros(5, np.float32)
```

The observation layouts and map data are in `training/README.md` §2. Buttons behave as in the game:
- holding `throw_hold` aims, and releasing it throws;
- holding `dash` or `slash` fires again as soon as the cooldown ends.

### Limits
- **Speed:** `act()` must take under 5 ms (mean and p95) on CPU. The real game ticks every 16.7 ms, and
  every bot runs in its own process there.
- **Robustness:** deterministic, no crash and no NaN on the validator's 256 extreme observations.
- **Libraries:** Python 3.12, numpy, onnxruntime, torch (CPU). Ask before using anything else.
- **No network or file writes**, no reading other bots or game memory, and no state shared between bots.

## Check your bot before sending

From a checkout of the **`release/2026-12-20`** branch (`uv sync`, then `maturin develop --release`), first run
the interface checker, which must print `ALL PASS` (see [BOT_INTERFACE.md](BOT_INTERFACE.md)):

```
python scripts/check_bot.py submissions/yourname
```

Then, optionally:

```
python -m tournament.submissions --validate --builtins --out my_test.json
python -m tournament --config my_test.json --mode duel --backend sim
```
The first command loads every bot in `submissions/` the way the event does, with its folder on the import
path. It checks the interface, the 256 extreme observations, determinism and the 5 ms budget, and prints
`ok` or `FAIL` for each bot. The second plays your bot against the built-ins.

Or put your folder in `submissions/`, run `python scripts/playtest_server.py --port 8765`, and open
http://127.0.0.1:8765/?mode=botmatch. Click a player to give it your bot, then:
- **Fight!** plays a match;
- **Run stats** plays 1000 rounds with the same players and maps.

## Party / event day (one command)

Everyone pushes bots to `entries/<yourname>/<botname>/` on the release branch of the event, not on `main`
(see RELEASE.md). Past bots and results are in `docs/tournaments/<date>/`. The
organiser writes a list file with one primary bot per line (`zed/v3`; `zed` if the folder is the bot),
then runs, from the release checkout:

```
python scripts/party_sync.py --list party.txt --extra juker
```

It pulls, rebuilds the sim if the fingerprint does not match, builds the viewer if needed, copies only
the listed bots into `submissions/`, runs `check_bot.py` on each in parallel (pass/fail table), and
starts Bot Match on http://127.0.0.1:8790/?mode=botmatch with only the built-ins, the `--extra`
registry bots and the listed primaries. Your own `~/.bfu/bots.json` is untouched (the server reads
`~/.bfu/party_bots.json`). Someone pushed a fix late? Run the same command again.

### Recap deck (after the tournament)

```
python scripts/party_recap.py --list party.txt            # round-robin in the sim: stats + clips, ~1 min per pair
python scripts/party_recap_deck.py replays/recap/<date>   # writes roasts.template.json the first time
```

Fill `replays/recap/<date>/roasts.json` (shape in `party_recap_deck.py`'s docstring), rebuild the deck, and open
http://127.0.0.1:8790/replays/recap/<date>/index.html while the party server runs (clips play in the 3D viewer).
Keys: right/space next, left back, P pause, F fullscreen. Stop other CPU-heavy jobs first: think times are measured live.

## Organiser runbook

1. Copy each submission folder into `submissions/` (gitignored). Then build and check the config:
   `python -m tournament.submissions --validate --builtins --out tournament/event_config.json`
   It lists `ok` or `FAIL` per bot and every naming problem; fix them before the event.
2. Start Boomerang Fu (with the BfuBridge mod) and `python scripts/playtest_server.py --port 8765`;
   open `http://127.0.0.1:8765/?mode=botmatch` on the stream screen.
3. Run the stages. Each appends results after every match; re-run the same command to resume after a crash.
   ```
   python -m tournament --config tournament/event_config.json --mode duel    --backend sim
   python -m tournament --config tournament/event_config.json --mode ffa     --backend sim
   python -m tournament --config tournament/event_config.json --mode bracket --backend live --seed-from replays/tournaments/event_duel_sim
   python -m tournament --config tournament/event_config.json --mode ffa     --backend live
   ```
   Standings land in `replays/tournaments/<name>_<mode>_<backend>/standings.md`. Real-game kill counts are
   only tracked under `live.victory: "kills"` (the default).
   Real-game matches take about 40 s per round: a first-to-3 duel takes 2–4 min, a first-to-5 FFA about 6–10 min.
4. To show a single match with the full round animation instead, pick the same bots in the menu and
   press **Play in real game**.

Config knobs (`tournament/event_config.json`):
- `arenas`, plus `live.arenas` to limit real-game maps;
- `duel.rounds_to_win`, `ffa.rounds_per_match`, `ffa.score_goal` (real game), `bracket.rounds_to_win`;
- `live.victory` (`kills`, the default and the game's own rule, or `survival`), `live.sudden_death`, `live.round_cap`.
