# Making the viewer look and sound like the game

The viewer can draw the maps, characters, boomerangs and particle effects with the game's own art, and play its
sound effects. None of that is in this repo and must never be committed or shared: each person exports it once from their **own installed copy** of
Boomerang Fu. Without it the viewer falls back to its simpler hand-made look and is silent. How the game plays is the same either way.

```bash
uv run --no-project scripts/extract/visuals.py      # 37 maps, about half a minute
uv run --no-project scripts/extract/characters.py   # the 12 base characters
uv run --no-project scripts/extract/effects.py      # particle effects and the boomerang
uv run --no-project --with numpy scripts/extract/sounds.py   # 93 sounds, about 20 seconds (Windows only)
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

Not played: music, round titles and menu sounds, the multi-kill alert, night ambience, and the whoosh and landing of
players appearing (the simulator starts rounds with everyone already standing).
