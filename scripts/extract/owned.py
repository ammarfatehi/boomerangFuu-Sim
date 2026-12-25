"""Which of the game's add-ons (DLC) this PC may use. The extract scripts read only those, like the game itself.

Asks Steam, through the copy of its library that comes with the game. Steam must be running; if it can't be asked,
nothing counts as owned and the scripts read the base game alone.

    python scripts/extract/owned.py      # say what is owned
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GAME_APP = 965680
# DownloadableContentID in the game -> (Steam's number, the name in data/catalog/maps.json)
PACKS = {1: (1685690, "Fresh Flavors Pack"), 2: (2851830, "Just Desserts DLC"), 3: (4629160, "Street Food DLC")}


def ask(game: str) -> list[int]:
    os.environ["SteamAppId"] = os.environ["SteamGameId"] = str(GAME_APP)
    lib = ctypes.CDLL(str(next((Path(game) / "Boomerang Fu_Data" / "Plugins").rglob("steam_api64.dll"))))
    lib.SteamAPI_Init.restype = ctypes.c_bool
    if not lib.SteamAPI_Init():
        raise OSError("Steam is not running")
    apps = next(getattr(lib, n) for n in ("SteamAPI_SteamApps_v008", "SteamAPI_SteamApps_v009") if hasattr(lib, n))
    apps.restype = ctypes.c_void_p
    has = lib.SteamAPI_ISteamApps_BIsDlcInstalled
    has.restype, has.argtypes = ctypes.c_bool, [ctypes.c_void_p, ctypes.c_uint32]
    me = apps()
    got = [k for k, (app, _) in PACKS.items() if has(me, app)]
    lib.SteamAPI_Shutdown()
    return got


def owned(game: str) -> set[int]:
    """The DLC numbers that may be read, with 0 for the base game. In a process of its own: Steam shows "playing" while asked."""
    r = subprocess.run([sys.executable, __file__, game], capture_output=True, text=True, timeout=60)
    try:
        return {0, *json.loads(r.stdout.strip().splitlines()[-1])}
    except (ValueError, IndexError):
        print("could not ask Steam which DLC you own (is it running?): reading the base game only", file=sys.stderr)
        return {0}


def owned_arenas(game: str) -> set[str]:
    """Ids of the arenas that may be read."""
    names = {"base", *(PACKS[k][1] for k in owned(game) if k)}
    maps = json.loads((REPO / "data" / "catalog" / "maps.json").read_text(encoding="utf-8"))
    maps = maps["maps"] if isinstance(maps, dict) else maps
    return {m["id"] for m in maps if m["dlc"] in names} | {"tutorial"}


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if len(sys.argv) < 2:
        from visuals import GAMES

        sys.argv.append(next((g for g in GAMES if Path(g).is_dir()), GAMES[0]))
    print(json.dumps(ask(sys.argv[1])))
