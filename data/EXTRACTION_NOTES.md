# Data Extraction Notes

> **STATUS: PRE-EXTRACTION DEV PLACEHOLDERS**
>
> `data/game_constants.json` and the 3 arenas in `data/arenas/` (`bamboo_courtyard.json`, `stone_temple.json`, `island_bridge.json`) are **pre-extraction development placeholders** calibrated to match *Boomerang Fu* feel in canonical player-diameter units (`1.0 unit = player diameter`, `player_radius = 0.5`).
>
> Once `raw_game_files/Boomerang Fu_Data/` (Steam App ID `965680`) is provided locally, run the Phase 1 extraction pipeline (`scripts/extract/`) to overwrite these files with ground-truth Unity Mono/IL2CPP constants and projected static scene colliders, then re-verify with `uv run python scripts/extract/validate_data.py`.

## Placeholder Calibration Summary

- **Units:** Canonical player-diameter units (`player_radius = 0.5`), fixed 60 Hz (`sim_hz = 60`).
- **Movement & Dash:** Snappy acceleration (`75.0 u/s^2`), max run speed `7.5 u/s`, dash burst `20.0 u/s` for `0.16s` (`0.12s` i-frames, `0.85s` cooldown, crosses water).
- **Melee Slash:** `1.85 u` range, `135°` arc, `0.033s` windup, `0.117s` active, `0.10s` recovery, `0.42s` cooldown, `1.15x` parry deflection speed.
- **Boomerang:** `0.36 u` radius, tap throw `15.5 u/s` to full-charge `26.0 u/s` (`0.75s` charge), `13.0 u/s^2` flight decel, up to 3 wall bounces (`0.85` restitution), mid-flight curve steering, homing recall (`48.0 u/s^2`, `24.0 u/s` max), flies over water.
- **Power-Ups (v1 whitelist, max 3 stacked):** `shield`, `caffeinated`, `extra_boomerang`, `explosive`, `dash_through_walls`.
- **Sudden Death:** Activates at `45.0s`, shrinks at `1.1 u/s` down to `1.5 u` minimum radius, hard cap `75.0s`.

## Placeholder Arenas

1. `bamboo_courtyard.json` — Enclosed `24×18` courtyard with 4 bamboo cover walls, center pillar, 2 koi ponds (`water`), and 6 breakable crates/bushes.
2. `stone_temple.json` — `26×19` temple layout with inner corridor walls, circular pillars, 4 corner pits (`pit`), and 6 breakable urns/crates.
3. `island_bridge.json` — `26×18` twin-island arena with north/south cliffs (`cliff`), central water channels (`water`) separated by bridges, cover walls, and 4 breakable barrels.
