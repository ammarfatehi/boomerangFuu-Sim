# Making the viewer look and sound like the game

The viewer can draw the maps, characters, boomerangs and particle effects with the game's own art, and play its
sound effects. None of that is in this repo and must never be committed or shared: each person exports it once from their **own installed copy** of
Boomerang Fu. Without it the viewer falls back to its simpler hand-made look and is silent. How the game plays is the same either way.

```bash
uv run --no-project scripts/extract/visuals.py      # every map you own (79 with all DLC), about a minute
uv run --no-project scripts/extract/characters.py   # the characters you own (24 with all DLC)
uv run --no-project scripts/extract/hats.py         # their hats
uv run --no-project scripts/extract/effects.py      # particle effects and the boomerang
uv run --no-project --with numpy --with soundfile scripts/extract/sounds.py   # 131 sounds and 8 songs, about a minute (Windows only)
uv run --no-project scripts/extract/ui.py           # the game's typeface, wording and pictures for the start, score and win screens
```

- The result goes to `~/.bfu/visuals` (`BFU_VISUALS` overrides it); `--game DIR` if Steam is not in the usual place.
- `scripts/playtest_server.py` and the Vite dev server serve that folder as `/visuals/`. Reload the page after exporting.
- The scripts ask Steam which DLC you own (so keep it running) and read only that, like the game itself. Maps and
  characters of a pack you do not own keep the hand-made look. After buying one, run them all again.
- `viewer/compare.html` (dev server only) renders maps, actions and effects to pictures for comparing with screenshots.

| Exported file | Read by |
|---|---|
| `<map>.json/.dat`, `common.json` | `viewer/src/gameLook.ts` |
| `chars/*` | `viewer/src/gameCharacter.ts` |
| `fx.json` | `viewer/src/gameFx.ts` |
| `sounds/*` | `viewer/src/gameSound.ts` |
| `ui/*` | `viewer/src/roundScreens.ts` |

Not shown yet: the random night version of maps, and the grenade model of explosive boomerangs.

## Things that move

- Falling floors and trap tiles flash white before they drop (`gameLook.ts`; timing from the simulator).
- Plants and trees lean when a boomerang, blade, dash or blast hits them or someone brushes past (`sway.ts`, the
  game's WobblyObstacle). A gong (Clouds, Island) swings and rings; trams ring their bell at the crossing.
- Sections that turn (Turn Teleportals), rollers, clouds and lids follow the simulator or, when only decoration, the clock.
- A picture that fails to load is asked for again up to five times (`picture.ts`), while the map stays covered.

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

## The menu

`viewer/src/gameMenu.ts` is the first thing on the page: players, maps and rules, over the whole stage. It is laid out and
moves like the game's own lobby, match settings and map selection (`UILobbyPlayer`, `UISliderButton`, `UIMapToggle`,
`UIButtonStyle`). Mouse, keyboard (arrows or WASD, Enter, Esc) and controller all work it. It remembers the last setup in
the browser. `botmatch.ts` acts on it: **Fight!**, **Play in real game**, or **Run stats** (many fast rounds, bots only).

- "Human" is one of the players (tagged Keyboard or Controller; the others are tagged Bot), there is no separate playtest any more; alone you practise, round after round without a score.
  "Practice dummy" stands still. `?mode=playtest` opens the menu with you in it; `?arena=rooms` and `?powerups=1` set those. `?mode=playtest&bot=reg:<id>` (or the bot's name) sets up you against that bot.
- Every bot can have a character of its own: `"character": "carrot"` in `~/.bfu/bots.json` or its `bot.json`. The list of bots shows
  it; a `?` there means a random one. Several players may have the same character: the later ones wear hats (`HATS` in `types.ts`).
- Up to six people play at one screen, each with a device of their own: a press on A joins with another controller, and a click on
  a player chooses the device by hand (one of them can have the keyboard). Whoever plays alone may use the keyboard and any
  controller. When a controller goes, the match pauses. Check it with `npm run check-pads` (made-up controllers).
- **Before pushing a change to the menu or the screens**: build, start `scripts/playtest_server.py`, run
  `npm run check-ui -- http://localhost:8765` in `viewer/`, and look at the pictures it saves. It hovers and presses everything
  at three window sizes and fails on highlights that do not fit, text that is cut off, pages that stop, and keys that do not arrive.
- Nothing may stop the page: a new map is compiled side by side and first used in small steps (`ArenaRenderer3D.warmUp`).
- The bots offered first are the entries named `Name: bot` in `~/.bfu/bots.json`, those in `submissions/`, and Mickbot.
- `ui.py` exports the game's pictures of the maps you own. Without them `mapPicture.ts` draws one from `data/arenas/`. Everyone
  can play the maps of the packs in the sim; **Play in real game** offers those whose picture is there.

## Start, score and win screens

`viewer/src/roundScreens.ts` draws them, with the times, sizes and curves described in
[real_game_match_flow.md](real_game_match_flow.md). `matchStats.ts` counts what the awards and the multi-kill alert need
(`npx tsx src/matchStats.check.ts` checks it). The server keeps the points (`bfu_sim/scoring.py`) and waits: a round only
runs once the page says GO, and the next one only comes after the score screen.

**Pause**: Esc, the button at the bottom right, or Start on a controller, from the first player dropping in to the end of the score screen. The
page sends `pause` and `resume`, and the server stops the simulation in between. Restart and Quit match are there too, and
R restarts a match you play in.

**Fast forward**: the button beside Pause, from the first player dropping in to the end of play; it shows what the next press does, the corner how fast it goes, and
`tape.ts` draws the picture like a tape wound on. The first press runs the rest of the round 2x as fast, the second 4x, the
third plays it out at once and goes to the scores; the next round starts at normal speed. The page sends `speed` and `skip`. How long that takes
is up to the bots, so the picture goes on meanwhile. In a skipped round whoever still plays stands still, and every frame still counts for the awards. Practising alone has no such button.

**Starting quickly**: while the menu is up, the page asks `/api/prepare` for the first map and draws it out of sight
behind the menu, so its textures and shaders are ready, and the server loads the chosen bots in the background.

On purpose not like the game: the bots' names stand next to the rows and in the win circles, the score screen has
no Continue button (it goes on as soon as the points are counted; Esc holds it), Enter skips ahead, and there is no costume or progress bar on the win screen.
