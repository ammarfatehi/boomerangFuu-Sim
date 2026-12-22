# Making the viewer look like the game

The viewer can draw the maps, characters, boomerangs and particle effects with the game's own art. That art is not in
this repo and must never be committed or shared: each person exports it once from their **own installed copy** of
Boomerang Fu. Without it the viewer falls back to its simpler hand-made look. How the game plays is the same either way.

```bash
uv run --no-project scripts/extract/visuals.py      # 37 maps, about half a minute
uv run --no-project scripts/extract/characters.py   # the 12 base characters
uv run --no-project scripts/extract/effects.py      # particle effects and the boomerang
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

Not shown yet: the random night version of maps, and the grenade model of explosive boomerangs.
