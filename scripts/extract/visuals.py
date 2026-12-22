# /// script
# requires-python = ">=3.10"
# dependencies = ["UnityPy>=1.22", "TypeTreeGeneratorAPI", "pillow", "numpy"]
# ///
"""Read the look of each map (meshes, colours, textures, lights) out of YOUR installed copy of Boomerang Fu,
so the viewer can draw the maps as the game does.

    uv run scripts/extract/visuals.py [--game DIR] [--out ~/.bfu/visuals] [level ...]

The result is the game's own artwork: it stays on this machine, outside the repo, and must not be
committed or shared. Without it the viewer falls back to its own drawings. Maps from DLC you do not own are
not read: they are listed in the game's level list with the DLC they need, and are skipped here.

One pack per arena:
  <arena>.json  materials, sun, fog, and "groups": triangles that share a material and move together
  <arena>.dat   vertex data, already in the viewer's frame (x right, y up, z towards the camera, in player
                diameters) with the winding flipped for three.js
  tex/*.png     textures, shared between maps
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
GAMES = ["D:/SteamLibrary/steamapps/common/Boomerang Fu", "C:/Program Files (x86)/Steam/steamapps/common/Boomerang Fu"]
D = 1.7556  # world units per player diameter

# Components whose object moves on its own; everything below such an object moves with it.
MOVERS = {
    "MovingObstacle": "wall", "MovingObstacleButter": "wall", "MovingObstacleBezier": "wall", "MovingObstacleCycling": "wall",
    "MovingObstacleRotating": "rotator", "MovingObstacleRollingPin": "wall", "RotatingObstacleController": "rotator",
    "MovingFloor": "floor", "MovingFloorReactive": "floor", "MovingFloorAnimationCurve": "floor", "MovingFloorRollingPin": "floor",
    "FallingFloor": "tile", "DestructableObstacle": "prop", "Debris3D": "chunk", "Switch": "switch", "Teleportal": "portal", "Manhole": "manhole",
}
PROP_FX = {11: "LeafBurst", 15: "CrateSmash", 39: "ChairSmash"}  # PFXType
FLY = ("speed", "speedZ", "gravityMod", "bounciness", "floorThreshold", "speedLimit", "spinSpeedStart", "spinSpeedBounce", "lifetimeDuration", "vanishDuration")
SKIP_GO = re.compile(r"PlayerSpawn|DiscSpawn|SpawnPoint|PowerupSpawn", re.I)


def quat_mat(q: Any) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local_matrix(t: Any) -> np.ndarray:
    m = np.eye(4)
    s, p = t.m_LocalScale, t.m_LocalPosition
    m[:3, :3] = quat_mat(t.m_LocalRotation) * np.array([s.x, s.y, s.z])
    m[:3, 3] = [p.x, p.y, p.z]
    return m


def rgba(c: Any) -> list[float]:
    return [round(float(v), 5) for v in (c.r, c.g, c.b, c.a)]


class Textures:
    def __init__(self, out: Path) -> None:
        self.dir = out / "tex"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seen: dict[int, dict[str, Any] | None] = {}

    def save(self, tex: Any) -> dict[str, Any] | None:
        key = (tex.object_reader.assets_file.name, tex.object_reader.path_id)
        if key in self.seen:
            return self.seen[key]
        info = None
        if tex.object_reader.type.name == "Texture2D":
            img = tex.image.convert("RGBA")
            if max(img.size) > 1024:
                img.thumbnail((1024, 1024))
            safe = re.sub(r"\W+", "_", tex.m_Name)[:40]
            name = f"{safe}_{hashlib.sha1(img.tobytes()).hexdigest()[:10]}.png"
            path = self.dir / name
            if not path.exists():
                img.save(path)
            st = tex.m_TextureSettings
            info = {"file": name, "wrap": [int(getattr(st, "m_WrapU", getattr(st, "m_WrapMode", 0)) or 0),
                                           int(getattr(st, "m_WrapV", getattr(st, "m_WrapMode", 0)) or 0)],
                    "filter": int(st.m_FilterMode)}
        self.seen[key] = info
        return info


def material(m: Any, textures: Textures) -> dict[str, Any]:
    sp = m.m_SavedProperties
    out: dict[str, Any] = {"name": m.m_Name, "shader": "?", "colors": {}, "floats": {}, "tex": {}, "queue": int(m.m_CustomRenderQueue)}
    try:
        out["shader"] = m.m_Shader.read().m_ParsedForm.m_Name
    except Exception:  # noqa: BLE001 - built-in shader outside the data folder
        pass
    out["colors"] = {n: rgba(c) for n, c in sp.m_Colors}
    out["floats"] = {n: round(float(v), 5) for n, v in sp.m_Floats}
    for n, te in sp.m_TexEnvs:
        st = [te.m_Scale.x, te.m_Scale.y, te.m_Offset.x, te.m_Offset.y]
        info = None
        if te.m_Texture.m_PathID:
            try:
                info = textures.save(te.m_Texture.read())
            except Exception as exc:  # noqa: BLE001
                print(f"  texture {n} of {m.m_Name}: {exc}", file=sys.stderr)
        if info or st != [1.0, 1.0, 0.0, 0.0]:
            out["tex"][n] = {**(info or {}), "st": [round(v, 5) for v in st]}
    return out


def mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]] | None:
    from UnityPy.helpers.MeshHelper import MeshHandler

    h = MeshHandler(mesh)
    h.process()
    if not h.m_VertexCount or not h.m_Vertices:
        return None
    n = h.m_VertexCount
    pos = np.asarray(h.m_Vertices, dtype=np.float64).reshape(n, -1)[:, :3]
    nor = np.asarray(h.m_Normals, dtype=np.float64).reshape(n, -1)[:, :3] if h.m_Normals else np.tile([0.0, 0.0, -1.0], (n, 1))
    uv = np.asarray(h.m_UV0, dtype=np.float64).reshape(n, -1)[:, :2] if h.m_UV0 else np.zeros((n, 2))
    col = np.asarray(h.m_Colors, dtype=np.float64).reshape(n, -1) if h.m_Colors else np.ones((n, 4))
    if col.shape[1] == 3:
        col = np.hstack([col, np.ones((n, 1))])
    if col.max(initial=0) > 1.001:
        col = col / 255.0
    subs = [np.asarray(s, dtype=np.int64).reshape(-1, 3) if len(s) else np.zeros((0, 3), np.int64) for s in h.get_triangles()]
    return pos, nor, uv, col, subs


def sprite_arrays(sprite: Any) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]], Any]:
    from UnityPy.helpers.MeshHelper import MeshHandler

    rd = sprite.m_RD
    tex = rd.texture.read()
    h = MeshHandler(rd, sprite.object_reader.version)
    h.process()
    n = h.m_VertexCount
    pos = np.asarray(h.m_Vertices, dtype=np.float64).reshape(n, -1)[:, :3]
    t = rd.uvTransform
    uv = np.stack([(pos[:, 0] * t.x + t.y) / tex.m_Width, (pos[:, 1] * t.z + t.w) / tex.m_Height], 1)
    tris = [np.asarray(s, dtype=np.int64).reshape(-1, 3) for s in h.get_triangles()]
    return (pos, np.tile([0.0, 0.0, -1.0], (n, 1)), uv, np.ones((n, 4)), tris), tex


class Pack:
    """Collects triangles by (mover chain, material, flags)."""

    def __init__(self, arena: dict[str, Any]) -> None:
        cx, cy = arena["box_center_wu"][:2]
        a = -math.radians(float(arena.get("box_rot_deg", 0.0)))
        c, s = math.cos(a) / D, math.sin(a) / D
        # arena x = R(p - centre); viewer = (arena x, height, -arena y); Unity's -z is up
        self.M = np.array([[c, -s, 0.0, -(c * cx - s * cy)], [0.0, 0.0, -1.0 / D, 0.0], [-s, -c, 0.0, s * cx + c * cy], [0, 0, 0, 1.0]])
        self.groups: dict[tuple, dict[str, Any]] = {}

    def add(self, key: tuple, world: np.ndarray, arrays: tuple, tri: np.ndarray, tint: list[float] | None = None) -> None:
        pos, nor, uv, col, _ = arrays
        used, inv = np.unique(tri, return_inverse=True)
        if not len(used):
            return
        m = self.M @ world
        p = pos[used] @ m[:3, :3].T + m[:3, 3]
        nm = np.linalg.pinv(m[:3, :3]).T
        nn = nor[used] @ nm.T
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        c = col[used] * (np.array(tint) if tint is not None else 1.0)
        t = inv.reshape(-1, 3)
        if np.linalg.det(world[:3, :3]) > 0:  # the viewer frame is a mirror image of Unity's
            t = t[:, ::-1]
        g = self.groups.setdefault(key, {"p": [], "n": [], "u": [], "c": [], "i": [], "count": 0})
        g["i"].append(t + g["count"])
        g["count"] += len(used)
        g["p"].append(p)
        g["n"].append(nn)
        g["u"].append(uv[used])
        g["c"].append(c)


def level_files(data: Path) -> dict[str, int]:
    import UnityPy

    env = UnityPy.load(str(data / "globalgamemanagers"))
    for o in env.objects:
        if o.type.name == "BuildSettings":
            t = o.read_typetree()
            out: dict[str, int] = {}
            for i, s in enumerate(t.get("scenes") or t.get("m_Scenes") or []):
                out[Path(s).stem.lower()] = i
            return out
    raise SystemExit("no scene list in globalgamemanagers")


def extract(args: tuple[str, int, str, str, str]) -> str:
    import UnityPy
    from UnityPy.classes import PPtr

    scene, index, game, arena_path, out_dir = args
    data, out = Path(game) / "Boomerang Fu_Data", Path(out_dir)
    arena = json.loads(Path(arena_path).read_text(encoding="utf-8"))
    env = UnityPy.load(str(data / "Resources" / "unity default resources"))
    env.path = str(data)
    env.load_file(str(data / f"level{index}"))
    level_file = next(f for n, f in env.files.items() if n.endswith(f"level{index}"))
    objs = level_file.objects
    script = scripts(level_file, data)

    textures, pack = Textures(out), Pack(arena)
    trs = {i: o.read() for i, o in objs.items() if o.type.name in ("Transform", "RectTransform")}
    gos = {i: o.read() for i, o in objs.items() if o.type.name == "GameObject"}
    tr_of_go = {t.m_GameObject.m_PathID: i for i, t in trs.items()}
    world: dict[int, np.ndarray] = {}
    active: dict[int, bool] = {}
    chain: dict[int, tuple] = {}
    movers: list[dict[str, Any]] = []
    cls_of_go: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    for pid, (name, fields) in script.items():
        go = objs[pid].read(check_read=False).m_GameObject.m_PathID
        cls_of_go.setdefault(go, []).append((name, fields))
    night = {f["lightingRigNight"]["m_PathID"] for _, f in script.values() if isinstance(f.get("lightingRigNight"), dict)}

    def visit(i: int) -> None:
        if i in world:
            return
        t = trs[i]
        parent = t.m_Father.m_PathID
        go_id = t.m_GameObject.m_PathID
        if parent and parent in trs:
            visit(parent)
            world[i] = world[parent] @ local_matrix(t)
            active[i] = active[parent]
            chain[i] = chain[parent]
        else:
            world[i], active[i], chain[i] = local_matrix(t), True, ()
        go = gos[go_id]
        active[i] = active[i] and bool(go.m_IsActive) and go_id not in night
        for name, fields in cls_of_go.get(go_id, []):
            if name in MOVERS and active[i]:
                m, more = pack.M @ world[i], {}
                if name == "Debris3D":  # a piece that is hidden until its crate or pot breaks, turning about its `debris` child
                    child = trs.get((fields.get("debris") or {}).get("m_PathID"))
                    if child is not None and child.m_Father.m_PathID == i:
                        m = m @ local_matrix(child)
                    rb = objs.get((fields.get("rb") or {}).get("m_PathID"))
                    more["fly"] = {**{k: round(fields[k], 4) for k in FLY if k in fields}, "drag": round(getattr(rb.read(), "m_LinearDrag", 0.0), 4) if rb else 0.0}
                elif name == "DestructableObstacle":
                    more["fx"] = PROP_FX.get(fields.get("particleEffect"), "")
                movers.append({"kind": MOVERS[name], "cls": name, "name": go.m_Name, "at": [round(float(v), 5) for v in m[:3, 3]],
                               "axes": [round(float(v), 5) for v in m[:3, :3].T.reshape(-1)], **more})
                chain[i] = (*chain[i], len(movers) - 1)

    for i in trs:
        visit(i)

    mats: list[dict[str, Any]] = []
    mat_ids: dict[Any, int] = {}

    def mat_id(p: Any, extra: Any = None) -> int | None:
        if not p.m_PathID:
            return None
        try:
            m = p.read()
        except Exception:  # noqa: BLE001
            return None
        tex = textures.save(extra) if extra is not None else None
        key = (m.object_reader.assets_file.name, m.object_reader.path_id, tex["file"] if tex else None)
        if key not in mat_ids:
            d = material(m, textures)
            if tex:
                d["tex"]["_MainTex"] = {**tex, "st": [1.0, 1.0, 0.0, 0.0]}
            mat_ids[key] = len(mats)
            mats.append(d)
        return mat_ids[key]

    filters = {}
    cache: dict[Any, Any] = {}
    for o in objs.values():
        if o.type.name == "MeshFilter":
            f = o.read()
            filters[f.m_GameObject.m_PathID] = f.m_Mesh
    # Plant.Start: shadows on, and a random one of the plant's meshes (here fixed by position in the file)
    plants = {}
    for pid, (n, f) in script.items():
        if n == "Plant" and f.get("plantMeshes"):
            ptr = f["plantMeshes"][pid % len(f["plantMeshes"])]
            plants[objs[f["meshFilter"]["m_PathID"]].read().m_GameObject.m_PathID] = PPtr(m_FileID=ptr["m_FileID"], m_PathID=ptr["m_PathID"], assetsfile=level_file)
    pivots: dict[int, dict[str, Any]] = {}
    for o in objs.values():
        kind = o.type.name
        if kind not in ("MeshRenderer", "SkinnedMeshRenderer", "SpriteRenderer"):
            continue
        r = o.read()
        go_id = r.m_GameObject.m_PathID
        ti = tr_of_go.get(go_id)
        if ti is None or not r.m_Enabled or not active[ti] or SKIP_GO.search(gos[go_id].m_Name):
            continue
        name = gos[go_id].m_Name
        flags = (int(r.m_CastShadows) if r.m_CastShadows is not None else 0, int(bool(r.m_ReceiveShadows)), int(r.m_SortingOrder or 0),
                 next(((round(f["scrollSpeed"]["x"], 4), round(f["scrollSpeed"]["y"], 4), int(bool(f.get("randomizeOffset")))) for n, f in cls_of_go.get(go_id, []) if n == "ScrollingUV" and "scrollSpeed" in f), ()))
        # a part of a switch, the lever, is turned by its Animator: keep it as its own piece
        part = name if any(movers[k]["kind"] == "switch" for k in chain[ti]) else ""
        if part and (chain[ti], part) not in pivots:
            m = pack.M @ world[ti]
            q = trs[ti].m_LocalRotation
            pivots[(chain[ti], part)] = {"turn": round(math.degrees(2 * math.atan2(q.y, q.w)), 3), "at": [round(float(v), 5) for v in m[:3, 3]], "axes": [round(float(v), 5) for v in m[:3, :3].T.reshape(-1)]}
        try:
            if kind == "SpriteRenderer":
                if not r.m_Sprite.m_PathID:
                    continue
                arrays, tex = sprite_arrays(r.m_Sprite.read())
                w = world[ti]
                if r.m_FlipX or r.m_FlipY:
                    w = w @ np.diag([-1.0 if r.m_FlipX else 1.0, -1.0 if r.m_FlipY else 1.0, 1.0, 1.0])
                mid = mat_id(r.m_Materials[0], tex)
                if mid is not None:
                    for tri in arrays[4]:
                        pack.add((chain[ti], part, mid, 1, *flags), w, arrays, tri, rgba(r.m_Color))
                continue
            if go_id in plants:
                filters[go_id], flags = plants[go_id], (1, *flags[1:])
            mp = r.m_Mesh if kind == "SkinnedMeshRenderer" else filters.get(go_id)
            if mp is None or not mp.m_PathID:
                continue
            mk = (mp.m_FileID, mp.m_PathID)
            if mk not in cache:
                cache[mk] = mesh_arrays(mp.read())
            arrays = cache[mk]
            if arrays is None:
                continue
            subs, first, w = arrays[4], 0, world[ti]
            sb = getattr(r, "m_StaticBatchInfo", None)
            if sb is not None and sb.subMeshCount:  # merged at build time: its own submeshes, placed already
                root = r.m_StaticBatchRoot.m_PathID
                first, w = sb.firstSubMesh, world[root] if root in world else np.eye(4)
            for k, mptr in enumerate(r.m_Materials):
                mid = mat_id(mptr)
                if mid is not None and subs:
                    pack.add((chain[ti], part, mid, 0, *flags), w, arrays, subs[min(first + k, len(subs) - 1)])
        except Exception as exc:  # noqa: BLE001
            print(f"  {scene}: {kind} {name}: {exc!r}", file=sys.stderr)

    sun, lights = None, []
    for o in objs.values():
        if o.type.name == "Light":
            li = o.read_typetree()
            ti = tr_of_go.get(li["m_GameObject"]["m_PathID"])
            if ti is not None and active[ti] and li["m_Enabled"] and li["m_Type"] == 1 and li["m_Intensity"] > 0 and li["m_CullingMask"]["m_Bits"] & 1:  # lights on layer 0 (Default)
                d = pack.M[:3, :3] @ (world[ti][:3, :3] @ np.array([0.0, 0.0, 1.0]))
                d /= np.linalg.norm(d)
                c, k = li["m_Color"], li["m_Intensity"]
                lights.append({"dir": [round(float(v), 5) for v in d], "color": [round(c[x] * k, 5) for x in "rgb"], "shadow": li["m_Shadows"]["m_Type"]})
                if li["m_Shadows"]["m_Type"] and sun is None:
                    sun = {**lights[-1], "strength": li["m_Shadows"]["m_Strength"]}
    lvl = next((f for n, f in script.values() if n in ("Level", "LevelTutorial") and f), {})
    rs = next((o.read_typetree() for o in objs.values() if o.type.name == "RenderSettings"), {})
    col = lambda c: [round(c[k], 5) for k in "rgb"]  # noqa: E731
    colors = {k: col(v) for k, v in lvl.items() if isinstance(v, dict) and set("rgb") <= set(v)}

    blob = bytearray()
    groups = []
    order = sorted(pack.groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))
    for (ch, part, mid, sprite, cast, recv, sort, scroll), g in order:
        p = np.concatenate(g["p"]).astype("<f4")
        n = np.round(np.concatenate(g["n"]) * 127).astype("i1")
        n = np.hstack([n, np.zeros((len(n), 1), "i1")])
        u = np.concatenate(g["u"]).astype("<f4")
        c = np.round(np.clip(np.concatenate(g["c"]), 0, 1) * 255).astype("u1")
        i = np.concatenate(g["i"]).astype("<u4").reshape(-1)
        entry = {"mat": mid, "chain": list(ch), "part": part, "sprite": sprite, "cast": cast, "recv": recv, "order": sort,
                 "verts": len(p), "tris": len(i) // 3, "at": len(blob), **({"scroll": list(scroll)} if scroll else {})}
        for a in (p, n, u, c, i):
            blob += a.tobytes()
        groups.append(entry)
    to_viewer = [round(float(v), 7) for v in pack.M[:3].reshape(-1)]
    doc = {"version": 1, "scene": scene, "sun": sun, "lights": lights, "level_colors": colors, "fog": {"on": bool(rs.get("m_Fog")), "color": col(rs["m_FogColor"]) if rs else None},
           "cloud": bool(lvl.get("isCloudLevel")), "hide_bounds": bool(lvl.get("hideBounds")), "to_viewer": to_viewer, "materials": mats, "movers": movers,
           "parts": [{"chain": list(k[0]), "part": k[1], **v} for k, v in pivots.items()], "groups": groups}
    name = Path(arena_path).stem
    (out / f"{name}.dat").write_bytes(bytes(blob))
    (out / f"{name}.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return f"{scene} -> {name}: {len(groups)} groups, {sum(g['tris'] for g in groups)} triangles, {len(mats)} materials, {len(blob) / 1e6:.1f} MB"


FIELDS_OF = ("Level", "LevelTutorial", "ScrollingUV", "Switch", "Plant", "Debris3D", "DestructableObstacle")


def scripts(level_file: Any, data: Path, want: tuple[str, ...] = FIELDS_OF) -> dict[int, tuple[str, dict[str, Any]]]:
    """path id of each MonoBehaviour -> (class, fields)."""
    from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator

    names = {}
    for o in level_file.objects.values():
        if o.type.name == "MonoBehaviour":
            try:
                names[o.path_id] = o.read(check_read=False).m_Script.read().m_ClassName
            except Exception:  # noqa: BLE001
                continue
    out: dict[int, tuple[str, dict[str, Any]]] = {}
    gen = TypeTreeGenerator(level_file.unity_version)
    gen.load_local_dll_folder(str(data / "Managed"))
    for pid, name in names.items():
        fields: dict[str, Any] = {}
        if name in want:
            try:
                nodes = gen.get_nodes_up("Assembly-CSharp", name)
                fields = level_file.objects[pid].read_typetree(nodes)
            except Exception as exc:  # noqa: BLE001
                print(f"  fields of {name}: {exc!r}", file=sys.stderr)
        out[pid] = (name, fields)
    return out


def common(game: str, out_dir: str) -> str:
    """What every map shares, from the game's main scene: the dashed line around the play area."""
    import UnityPy

    data, out = Path(game) / "Boomerang Fu_Data", Path(out_dir)
    env = UnityPy.load(str(data / "level1"))
    scene = next(f for n, f in env.files.items() if n.endswith("level1"))
    textures, doc = Textures(out), {}
    for o in scene.objects.values():
        if o.type.name == "LineRenderer":
            r = o.read()
            m = r.m_Materials[0].read()
            if m.m_Name == "LevelBoundaryLine":
                doc["boundary"] = {"mat": material(m, textures), "width": o.read_typetree()["m_Parameters"]["widthMultiplier"]}
    (out / "common.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return "common: " + ", ".join(doc)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("levels", nargs="*", help="arena ids or scene names (default: every map without DLC)")
    ap.add_argument("--game", default=next((g for g in GAMES if Path(g).is_dir()), GAMES[0]))
    ap.add_argument("--out", default=str(Path.home() / ".bfu" / "visuals"))
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    data = Path(a.game) / "Boomerang Fu_Data"
    if not data.is_dir():
        raise SystemExit(f"no game at {a.game}; pass --game")
    index = level_files(data)
    want = {w.lower() for w in a.levels}
    jobs = []
    for f in sorted((REPO / "data" / "arenas").glob("*.json")):
        arena = json.loads(f.read_text(encoding="utf-8"))
        scene = Path(str(arena.get("source_scene") or "")).stem.lower()
        # the base game's scenes come first in the build; DLC scenes start at LevelBigRaft
        if scene not in index or index[scene] >= index.get("levelbigraft", 1 << 30):
            continue
        if want and not want & {f.stem, scene}:
            continue
        jobs.append((scene, index[scene], a.game, str(f), a.out))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(a.jobs, max(1, len(jobs)))) as ex:
        shared = ex.submit(common, a.game, a.out)
        for line in ex.map(extract, jobs):
            print(line, flush=True)
        print(shared.result())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
