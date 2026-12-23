# Making the viewer look and sound like the game

The viewer can draw the maps, characters, boomerangs and particle effects with the game's own art, and play its
sound effects. None of that is in this repo and must never be committed or shared: each person exports it once from their **own installed copy** of
Boomerang Fu. Without it the viewer falls back to its simpler hand-made look and is silent. How the game plays is the same either way.

```bash
uv run --no-project scripts/extract/visuals.py      # 37 maps, about half a minute
uv run --no-project scripts/extract/characters.py   # the 12 base characters
uv run --no-project scripts/extract/effects.py      # particle effects and the boomerang
uv run --no-project --with numpy --with soundfile scripts/extract/sounds.py   # 111 sounds and 8 songs, about a minute (Windows only)
uv run --no-project scripts/extract/ui.py           # the game's typeface, wording and pictures for the start, score and win screens
```

- The result goes to `~/.bfu/visuals` (`BFU_VISUALS` overrides it); `--game DIR` if Steam is not in the usual place.
- `scripts/playtest_server.py` and the Vite dev server serve that folder as `/visuals/`. Reload the page after exporting.
- DLC maps and DLC characters are not exported; they keep the hand-made look.
- `viewer/compare.html` (dev server only) renders maps, actions and effects to pictures for comparing with screenshots.

| Exported file | Read by |
|---|---|
| `<map>.json/.dat`, `common.json` | `viewer/src/gameLook.ts` |
| `chars/*` | `viewer/src/gameCharacter.ts` |
| `fx.json` | `viewer/src/gameFx.ts` |
| `sounds/*` | `viewer/src/gameSound.ts` |
| `ui/*` | `viewer/src/roundScreens.ts` |

Not shown yet: the random night version of maps, and the grenade model of explosive boomerangs.

## Sound

- `sounds.py` lets the game's own FMOD library play each sound into a file, so pitch, layers and random takes are the
  game's. The samples are saved as `.dat`: download managers grab anything called `.wav` from the browser.
- `viewer/src/soundCues.ts` decides when something sounds, from the match state alone. `gameSound.ts` plays it, with the
  game's loudness by distance, its left and right, and its limit on how many of one sound play at once.
- `viewer/src/soundMap.json` says what the walls and props of each map are made of. It holds names only and is committed;
  `scripts/extract/sound_map.py` rebuilds it from an installed game.
- A browser stays silent until the first click or key press. The speaker button and volume are at the top right.
- `npx tsx src/gameSound.check.ts` (in `viewer/`) checks placing and triggers against measured values.

`viewer/src/gameMusic.ts` plays the music as the game does: the next of seven shuffled songs for every match, muffled while
paused, faded out by a win, and the menu theme on the win screen. The button beside the speaker turns it off. **After
pulling this, run `sounds.py` once more** to get the songs. Unlike in the game, there is no music while a match is set up.

Not played: night ambience.

## Powerup books

`viewer/src/gameBook.ts` draws the book of `Powerup.prefab` with its own mesh, curves, outline and sparkles from `fx.json`, and
the popup with a power's name, colour and icon comes from `ui/`. **After pulling this, run `effects.py` and `ui.py` once more**;
without that the older, simpler book is shown.

## Start, score and win screens

`viewer/src/roundScreens.ts` draws them for Bot Match and Live Playtest, with the times, sizes and curves described in
[real_game_match_flow.md](real_game_match_flow.md). `matchStats.ts` counts what the awards and the multi-kill alert need
(`npx tsx src/matchStats.check.ts` checks it). The server keeps the points (`bfu_sim/scoring.py`) and waits: a round only
runs once the page says GO, and the next one only comes after the score screen.

**Pause**: Esc, the button at the bottom right, or Start on a controller, from the first player dropping in to the end of the score screen. The
page sends `pause` and `resume`, and the server stops the simulation in between. A controller's Start no longer restarts a
playtest: Restart is in the pause menu, and still on R.

**Starting quickly**: while a match is being set up, the page asks `/api/prepare` for the first map and shows it behind the
Start button, so its textures and shaders are ready, and the server loads the chosen bots in the background.

On purpose not like the game: the bots' names stand next to the rows and in the win circles, the score screen has
no Continue button (it goes on as soon as the points are counted; Esc holds it), Enter skips ahead, and there is no costume or progress bar on the win screen.
