"""What the game's camera follows besides players and discs, per map -> viewer/src/cameraTargets.json.

Camera3D.AddAllSceneryToCamera: portals, switches, manholes, camera magnets and the moving walls and floors that are
marked for it. Numbers only (Unity world units, ground plane); needs a copy of the game:

    uv run --no-project --with UnityPy --with TypeTreeGeneratorAPI --with numpy scripts/extract/camera.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from visuals import GAMES, MOVERS, REPO, level_files, local_matrix, scripts  # noqa: E402

INFLUENCE = {"Teleportal": 0.75, "Manhole": 0.55, "Switch": 0.75}
WANT = ("Level", "LevelTutorial", "CameraMagnet", *(k for k, v in MOVERS.items() if v in ("wall", "rotator", "floor")))
COLLIDERS = ("BoxCollider2D", "CircleCollider2D", "PolygonCollider2D", "EdgeCollider2D", "CapsuleCollider2D", "CompositeCollider2D")


def outline(c: Any, kind: str) -> np.ndarray:
    """Points of a collider in its object's own axes, circles as their box."""
    ox, oy = c.m_Offset.x, c.m_Offset.y
    if kind in ("BoxCollider2D", "CapsuleCollider2D"):
        x, y = c.m_Size.x / 2, c.m_Size.y / 2
        pts = [(-x, -y), (x, -y), (x, y), (-x, y)]
    elif kind == "CircleCollider2D":
        a = np.linspace(0, 2 * np.pi, 65)
        pts = list(zip(np.cos(a) * c.m_Radius, np.sin(a) * c.m_Radius))
    elif kind == "EdgeCollider2D":
        pts = [(p.x, p.y) for p in c.m_Points]
    elif kind == "PolygonCollider2D":
        pts = [(p.x, p.y) for path in c.m_Points.m_Paths for p in path]
    else:
        pts = [(0, 0)]
    return np.array([(x + ox, y + oy, 0, 1) for x, y in pts], dtype=float)


def level(args: tuple[str, int, str]) -> tuple[str, list[dict[str, Any]]]:
    import UnityPy

    arena, index, game = args
    data = Path(game) / "Boomerang Fu_Data"
    env = UnityPy.load(str(data / f"level{index}"))
    env.path = str(data)
    f = next(f for n, f in env.files.items() if n.endswith(f"level{index}"))
    trs = {i: o.read() for i, o in f.objects.items() if o.type.name in ("Transform", "RectTransform")}
    tr_of = {t.m_GameObject.m_PathID: i for i, t in trs.items()}
    script = scripts(f, data, WANT)
    off = {p["m_PathID"] for _, fields in script.values() for p in (fields.get("hideAndSeekPropRoots") or [])}

    def place(i: int) -> tuple[np.ndarray, bool]:
        t = trs[i]
        go = t.m_GameObject.read()
        on = bool(go.m_IsActive) and i not in off and t.m_GameObject.m_PathID not in off
        up = t.m_Father.m_PathID
        if up in trs:
            m, above = place(up)
            return m @ local_matrix(t), on and above
        return local_matrix(t), on

    cols: dict[int, tuple[str, Any]] = {}
    for o in f.objects.values():
        if o.type.name in COLLIDERS:
            c = o.read()
            cols.setdefault(c.m_GameObject.m_PathID, (o.type.name, c))
    carriers: dict[int, list[str]] = {}
    for pid, (name, _) in script.items():
        if MOVERS.get(name) in ("wall", "floor"):
            carriers.setdefault(f.objects[pid].read(check_read=False).m_GameObject.m_PathID, []).append(name)
    out = []
    for pid, (name, fields) in script.items():
        kind = "still"
        if name in INFLUENCE:
            w = INFLUENCE[name]
        elif name == "CameraMagnet":
            w = fields["cameraMagnetism"]
        elif fields.get("trackWithCamera"):
            # MovingFloor and MovingObstacle and all that derive from them
            kind, w = ("floor", 0.5) if name.startswith("MovingFloor") else ("wall", 0.25)
        else:
            continue
        go = f.objects[pid].read(check_read=False).m_GameObject.m_PathID
        m, on = place(tr_of[go])
        if not on:
            continue
        # what it rides on, if it does not move by itself
        home, up = m, trs[tr_of[go]].m_Father.m_PathID
        while kind == "still" and up in trs:
            for n in carriers.get(trs[up].m_GameObject.m_PathID, ()):
                kind, home = MOVERS[n], place(up)[0]
            up = trs[up].m_Father.m_PathID
        size = [0.0, 0.0]
        if go in cols and cols[go][1].m_Enabled:
            p = (m @ outline(cols[go][1], cols[go][0]).T)[:2]
            size = [float(v) for v in p.max(axis=1) - p.min(axis=1)]
        row = {"kind": kind, "at": [round(float(v), 3) for v in m[:3, 3]], "influence": round(float(w), 4), "size": [round(v, 3) for v in size], "cls": name}
        if home is not m:
            row["rides"] = [round(float(v), 3) for v in home[:2, 3]]
        out.append(row)
    return arena, out


def main() -> int:
    from owned import owned_arenas

    game = next((g for g in GAMES if Path(g).is_dir()), GAMES[0])
    index = level_files(Path(game) / "Boomerang Fu_Data")
    jobs, mine = [], owned_arenas(game)
    for p in sorted((REPO / "data" / "arenas").glob("*.json")):
        scene = Path(str(json.loads(p.read_text(encoding="utf-8")).get("source_scene") or "")).stem.lower()
        if scene in index and p.stem in mine:
            jobs.append((p.stem, index[scene], game))
    with ProcessPoolExecutor(8) as ex:
        found = dict(ex.map(level, jobs))
    lines = []
    for k in sorted(found):
        print(k, {c: sum(t["cls"] == c for t in found[k]) for c in {t["cls"] for t in found[k]}})
        rows = [json.dumps({q: v for q, v in t.items() if q != "cls"}) for t in found[k]]
        if rows:
            lines.append(f'  "{k}": [\n    ' + ",\n    ".join(rows) + "\n  ]")
    (REPO / "viewer" / "src" / "cameraTargets.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
