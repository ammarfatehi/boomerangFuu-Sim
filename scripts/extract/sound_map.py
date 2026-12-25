"""What each map sounds like -> viewer/src/soundMap.json: what its walls and props are made of, what its props sound
like when they break, and the ambience. No base map has a floor tagged as wood, so those are not looked for. Indices and names only; needs a copy of the game:

    uv run --no-project --with UnityPy --with TypeTreeGeneratorAPI --with numpy scripts/extract/sound_map.py
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from camera import COLLIDERS, outline  # noqa: E402
from visuals import GAMES, MOVERS, REPO, level_files, local_matrix, scripts  # noqa: E402

PD = 1.7556  # world units per player diameter
MATERIALS = ("stone", "wood", "bamboo", "tree", "shrub", "metal", "metal_hollow")  # InteractiveObstacle.ObstacleMaterial
INTERACTIVE = 20027
PATHS = ("MovingObstacleBezier", "MovingObstacleCycling", "MovingObstacleBull")
OBSTACLES = ("InteractiveObstacle", "WobblyObstacle", "AnimatedObstacle", "ExpressiveObstacle", "DestructableObstacle")
WANT = ("Level", "LevelTutorial", *OBSTACLES, *MOVERS)


def middle(s: dict[str, Any]) -> tuple[float, float]:
    if "vertices" in s:
        v = np.array([(p["x"], p["y"]) if isinstance(p, dict) else p for p in s["vertices"]], dtype=float)
        lo, hi = v.min(axis=0), v.max(axis=0)
        return float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2
    return float(s["cx"]), float(s["cy"])


def level(args: tuple[str, int, str]) -> tuple[str, dict[str, Any], str]:
    import UnityPy

    name, index, game = args
    data = Path(game) / "Boomerang Fu_Data"
    arena = json.loads((REPO / "data" / "arenas" / f"{name}.json").read_text(encoding="utf-8"))
    env = UnityPy.load(str(data / f"level{index}"))
    env.path = str(data)
    f = next(f for n, f in env.files.items() if n.endswith(f"level{index}"))
    trs = {i: o.read() for i, o in f.objects.items() if o.type.name in ("Transform", "RectTransform")}
    tr_of = {t.m_GameObject.m_PathID: i for i, t in trs.items()}

    def place(i: int) -> tuple[np.ndarray, bool]:
        m, on = local_matrix(trs[i]), bool(trs[i].m_GameObject.read().m_IsActive)
        on = on and i not in extra and trs[i].m_GameObject.m_PathID not in extra
        up = trs[i].m_Father.m_PathID
        if up in trs:
            above, lit = place(up)
            return above @ m, on and lit
        return m, on

    turn = math.radians(arena.get("box_rot_deg") or 0.0)
    ox, oy = arena.get("box_center_wu") or (0.0, 0.0)

    def to_arena(p: np.ndarray) -> np.ndarray:
        x, y = (p[0] - ox) / PD, (p[1] - oy) / PD
        c, s = math.cos(-turn), math.sin(-turn)
        return np.stack([x * c - y * s, x * s + y * c], axis=-1)

    def nearest(go: int, col: tuple[str, Any], shapes: list[dict[str, Any]]) -> tuple[int, float]:
        p = to_arena((place(tr_of[go])[0] @ outline(col[1], col[0]).T)[:2])
        mid = (p.min(axis=0) + p.max(axis=0)) / 2
        gaps = [math.hypot(mid[0] - x, mid[1] - y) for x, y in map(middle, shapes)]
        k = int(np.argmin(gaps)) if gaps else -1
        return k, gaps[k] if gaps else 9e9

    script = scripts(f, data, WANT)
    # scenery that only hide-and-seek shows
    extra = {p["m_PathID"] for _, fields in script.values() for p in (fields.get("hideAndSeekPropRoots") or [])}
    cols: dict[int, tuple[str, Any]] = {}
    for o in f.objects.values():
        if o.type.name in COLLIDERS:
            c = o.read()
            cols.setdefault(c.m_GameObject.m_PathID, (o.type.name, c))
    out: dict[str, Any] = {"ambient": "", "walls": {}, "wobbly": [], "breaks": {}, "props": {}}
    seen = missed = 0
    for pid, (cls, fields) in script.items():
        if cls in ("Level", "LevelTutorial"):
            out["ambient"] = str(fields.get("ambientSound") or "").removeprefix("event:/")
        if cls in MOVERS and fields.get("movingSoundEventName") and MOVERS[cls] == "floor":
            out["floors"] = str(fields["movingSoundEventName"]).removeprefix("event:/")
        if cls in PATHS and fields.get("movingSoundEventName"):
            out["trams"] = str(fields["movingSoundEventName"]).removeprefix("event:/")
        if cls not in OBSTACLES:
            continue
        go = f.objects[pid].read(check_read=False).m_GameObject.m_PathID
        if go not in cols or not cols[go][1].m_Enabled or not place(tr_of[go])[1]:
            continue
        tag = f.objects[go].read().m_Tag
        if cls == "DestructableObstacle":
            k, gap = nearest(go, cols[go], [p["shape"] for p in arena["breakable_props"]])
            seen, missed = seen + 1, missed + (gap > 0.3)
            if gap <= 0.3 and fields.get("soundEventOnDestroy"):
                if tag == INTERACTIVE and fields["obstacleMaterial"]:
                    out["props"][arena["breakable_props"][k]["id"]] = MATERIALS[fields["obstacleMaterial"]]
                out["breaks"][arena["breakable_props"][k]["id"]] = str(fields["soundEventOnDestroy"]).removeprefix("event:/")
        elif tag == INTERACTIVE:
            k, gap = nearest(go, cols[go], arena["solid_walls"])
            seen, missed = seen + 1, missed + (gap > 0.3)
            if gap <= 0.3 and fields["obstacleMaterial"]:
                out["walls"][str(k)] = MATERIALS[fields["obstacleMaterial"]]
                if cls == "AnimatedObstacle" and fields.get("soundEvent"):
                    out.setdefault("gongs", []).append(k)
                if cls == "WobblyObstacle":  # these also sound when a blade hits them
                    out["wobbly"].append(k)
    kinds = {m: list(out["walls"].values()).count(m) for m in set(out["walls"].values())}
    note = f"{seen} objects, {missed} without a match; {kinds}, props {sorted(set(out['props'].values()))}, breaks {sorted(set(out['breaks'].values()))}, {out['ambient']} {out.get('floors', '')}"
    out["wobbly"] = out["wobbly"] if set(out["wobbly"]) != {int(k) for k in out["walls"]} else "all"
    # most props of a map sound alike
    for k in ("breaks", "props"):
        kinds = set(out[k].values())
        if len(kinds) == 1 and len(out[k]) == len(arena["breakable_props"]):
            out[k] = kinds.pop()
    return name, {k: v for k, v in out.items() if v}, note


def main() -> int:
    from owned import owned_arenas

    game = next((g for g in GAMES if Path(g).is_dir()), GAMES[0])
    index = level_files(Path(game) / "Boomerang Fu_Data")
    jobs, mine = [], owned_arenas(game)
    for p in sorted((REPO / "data" / "arenas").glob("*.json")):
        scene = Path(str(json.loads(p.read_text(encoding="utf-8")).get("source_scene") or "")).stem.lower()
        if scene in index and p.stem in mine:
            jobs.append((p.stem, index[scene], game))
    lines = []
    with ProcessPoolExecutor(8) as ex:
        for name, found, note in ex.map(level, jobs):
            print(name, note)
            lines.append(f'  "{name}": {json.dumps(found)}')
    (REPO / "viewer" / "src" / "soundMap.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
