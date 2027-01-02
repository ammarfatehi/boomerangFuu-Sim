# Release 2026-12-20 — frozen for the competition

`release/2026-12-20` is what every team trains on, tests on and submits against for the 20 December
2026 competition. It freezes three things:

1. **The simulator** (`sim_core`, `data/arenas`, `data/constants`): same physics for everyone.
2. **The bot interface** ([docs/BOT_INTERFACE.md](docs/BOT_INTERFACE.md)): observation layouts v1 (179)
   and v2 (277), the 5-float action, the `reset` / `on_round_start` / `observe_map` / `act` calls and the
   map dict schemas.
3. **The harness** (`tournament/`, the real-game bridge converter `training/bridge_obs.py`): how bots are
   loaded, called and scored.

`main` keeps moving; nothing from `main` lands here automatically.

## Competition maps

`rooms`, `maze` and `enclosed` (LevelRooms, LevelMaze, LevelEnclosed), for every stage in the sim and the
real game. The event config's `arenas` list (from `tournament/example_config.json`) holds exactly these three.
All other arenas in `data/arenas` stay available for training but are not played at the event.

## Using it

```
git fetch origin
git switch release/2026-12-20
uv sync && maturin develop --release
python scripts/check_bot.py submissions/yourname     # must print ALL PASS
```

Train against this branch's simulator. If your model was trained on an older or newer sim, `check_bot.py`
still tells you whether it plays correctly here, but its skill may not carry over.

## What may change on this branch

Only **critical fixes**, each as a reviewed pull request into `release/2026-12-20`:

- a crash, hang or NaN in the simulator or harness;
- a harness bug that loads, calls or scores bots wrong;
- a real-game bridge bug that feeds bots different observations than the sim;
- a sim-vs-real-game physics bug, **only before the freeze date below** and only with the organisers'
  agreement, because it changes how everyone's bots play.

**Exception: your bots.** For the event, push them straight to `entries/<yourname>/<botname>/` on the release
branch (no PR), not to `main`. After the event the entered bots are kept on `main` in
`docs/tournaments/<date>/bots/`. Each bot folder is a normal submission folder (a `bot.json`, or one model or
`.py` file; see [docs/TOURNAMENT.md](docs/TOURNAMENT.md)). Run `python scripts/check_bot.py
entries/<yourname>/<botname>` first; it must print `ALL PASS`. Touch only your own folder, keep files under
100 MB (GitHub's limit), and pull before you push.

Never on this branch: new observation fields, changed scaling or ordering, new actions, new hooks,
retuned constants, new maps, refactors, features. Those go to `main` for the next release.

A fix that changes the interface or the simulator **must** update the pinned values in
`tournament/release_fingerprint.json` in the same PR (regenerate with
`python -m tournament.release --write`) and say so in the PR title (`[sim change]` or
`[interface change]`), so every team knows to re-check their bot. `tests/test_release_freeze.py` fails
on any such change without that update.

**Sim freeze date:** 2026-12-19 end of day. After that, only crash/harness fixes; no physics changes.

## Guards

- `tests/test_release_freeze.py`: interface and simulator fingerprints match the pinned values.
- `scripts/check_bot.py`: every team's bot against the frozen contract, in the sim and through the
  real-game converter. Organisers run it on every submission before the event.
