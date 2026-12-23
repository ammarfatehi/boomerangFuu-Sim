# /// script
# requires-python = ">=3.10"
# dependencies = ["UnityPy>=1.22", "TypeTreeGeneratorAPI", "pillow", "numpy"]
# ///
"""Export the game's particle effects, so that the web viewer can play the real ones.

    uv run --no-project scripts/extract/effects.py

Reads the player's own copy of the game and writes, next to what visuals.py makes (never into the repo):

  ~/.bfu/visuals/fx.json   {effects: {Splatter: {...}}, maps: {arena: [...]}, materials, meshes}

An effect is a tree of nodes {name, p, q, s, ps?, rend?, children}; numbers that vary are {r: [low, high]},
{c: [64 samples over the lifetime]} or {c, d} (a random point between two curves); colours likewise.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals import GAMES, REPO, Pack, Textures, level_files, local_matrix, material, mesh_arrays  # noqa: E402

N = 32
ACTOR = ("DashTrail", "MeleeRightPFX", "MeleeLeftPFX", "RetrievePFX", "MoveFasterPFX", "IlluminatePFX", "SkullPFX")
DISC = ("GoldenDiscSpawnPFX", "GoldenDiscPFX", "DrillingPFX", "pfx_DiscSpin", "RetrievePFX")


def r4(v: float) -> float:
    return round(float(v), 4)


def bake(curve: dict[str, Any]) -> list[float]:
    """AnimationCurve -> N + 1 samples over 0..1 (cubic Hermite between the keys)."""
    ks = curve["m_Curve"]
    out = []
    for i in range(N + 1):
        t = i / N
        if not ks:
            out.append(1.0)
        elif t <= ks[0]["time"]:
            out.append(ks[0]["value"])
        elif t >= ks[-1]["time"]:
            out.append(ks[-1]["value"])
        else:
            j = next(k for k in range(1, len(ks)) if ks[k]["time"] >= t)
            a, b = ks[j - 1], ks[j]
            dt = b["time"] - a["time"]
            u = (t - a["time"]) / dt
            m0, m1 = a["outSlope"] * dt, b["inSlope"] * dt
            if not (np.isfinite(m0) and np.isfinite(m1)):  # stepped
                out.append(a["value"])
                continue
            out.append((2 * u**3 - 3 * u**2 + 1) * a["value"] + (u**3 - 2 * u**2 + u) * m0 + (-2 * u**3 + 3 * u**2) * b["value"] + (u**3 - u**2) * m1)
    return [r4(v) for v in out]


def num(v: dict[str, Any]) -> Any:
    st, k = v["minMaxState"], v["scalar"]
    if st == 0:
        return r4(k)
    if st == 3:
        return {"r": [r4(v["minScalar"]), r4(k)]}
    hi = [r4(x * k) for x in bake(v["maxCurve"])]
    return {"c": hi, "d": [r4(x * k) for x in bake(v["minCurve"])]} if st == 2 else {"c": hi}


def gradient(g: dict[str, Any]) -> list[list[float]]:
    cs = [(g[f"ctime{i}"] / 65535, [g[f"key{i}"][x] for x in "rgb"]) for i in range(g["m_NumColorKeys"])]
    al = [(g[f"atime{i}"] / 65535, [g[f"key{i}"]["a"]]) for i in range(g["m_NumAlphaKeys"])]

    def at(keys: list, t: float) -> list[float]:
        if t <= keys[0][0]:
            return keys[0][1]
        for (t0, a), (t1, b) in zip(keys, keys[1:]):
            if t <= t1:
                if g.get("m_Mode") == 1:
                    return b
                u = (t - t0) / max(t1 - t0, 1e-6)
                return [x + (y - x) * u for x, y in zip(a, b)]
        return keys[-1][1]

    return [[r4(x) for x in at(cs, i / N) + at(al, i / N)] for i in range(N + 1)]


def colour(v: dict[str, Any]) -> Any:
    st = v["minMaxState"]
    flat = lambda c: [r4(c[x]) for x in "rgba"]  # noqa: E731
    if st == 0:
        return flat(v["maxColor"])
    if st == 2:
        return {"r": [flat(v["minColor"]), flat(v["maxColor"])]}
    if st == 4:
        return {"any": gradient(v["maxGradient"])}
    return {"c": gradient(v["maxGradient"]), **({"d": gradient(v["minGradient"])} if st == 3 else {})}


class Sink:
    """Materials and meshes shared by all effects."""

    def __init__(self, textures: Textures) -> None:
        self.textures = textures
        self.materials: list[dict[str, Any]] = []
        self.meshes: list[dict[str, Any]] = []
        self.seen: dict[Any, int] = {}

    def mat(self, p: Any) -> int:
        if not p.m_PathID:
            return -1
        m = p.read()
        key = ("m", m.object_reader.assets_file.name, m.object_reader.path_id)
        if key not in self.seen:
            self.seen[key] = len(self.materials)
            self.materials.append(material(m, self.textures))
        return self.seen[key]

    def mesh(self, p: Any) -> int:
        if not p.m_PathID:
            return -1
        try:
            m = p.read()
        except Exception:  # noqa: BLE001
            return -1
        key = ("g", m.object_reader.assets_file.name, m.object_reader.path_id)
        if key not in self.seen:
            a = mesh_arrays(m)
            if a is None:
                return -1
            self.seen[key] = len(self.meshes)
            tri = np.concatenate(a[4]).reshape(-1)
            self.meshes.append({"name": m.m_Name, "p": [r4(x) for x in a[0].reshape(-1)], "u": [r4(x) for x in a[2].reshape(-1)],
                                "c": [r4(x) for x in a[3].reshape(-1)], "i": [int(x) for x in tri]})
        return self.seen[key]


def system(o: Any) -> dict[str, Any]:
    t = o.read_typetree()
    i, e = t["InitialModule"], t["EmissionModule"]
    out: dict[str, Any] = {
        "dur": r4(t["lengthInSec"]), "loop": bool(t["looping"]), "prewarm": bool(t["prewarm"]), "rate": r4(t["simulationSpeed"]), "delay": num(t["startDelay"]),
        "world": t["moveWithTransform"] == 1, "scaling": t["scalingMode"], "awake": bool(t["playOnAwake"]), "max": i["maxNumParticles"],
        "life": num(i["startLifetime"]), "speed": num(i["startSpeed"]), "gravity": num(i["gravityModifier"]), "color": colour(i["startColor"]),
        "size": [num(i["startSize"]), num(i["startSizeY"]), num(i["startSizeZ"])] if i["size3D"] else [num(i["startSize"])],
        "rot": [num(i["startRotationX"]), num(i["startRotationY"]), num(i["startRotation"])] if i["rotation3D"] else [num(i["startRotation"])],
    }
    if e["enabled"]:
        out["emit"] = {"rate": num(e["rateOverTime"]), "dist": num(e["rateOverDistance"]), "bursts": [
            {"t": r4(b["time"]), "n": num(b["countCurve"]), "cycles": b["cycleCount"], "gap": r4(b["repeatInterval"]), "p": r4(b.get("probability", 1))} for b in e["m_Bursts"]]}
    s = t["ShapeModule"]
    if s["enabled"]:
        v3 = lambda k: [r4(s[k][x]) for x in "xyz"]  # noqa: E731
        out["shape"] = {"type": s["type"], "angle": r4(s["angle"]), "radius": r4(s["radius"]["value"]), "thick": r4(s["radiusThickness"]), "arc": r4(s["arc"]["value"]),
                        "p": v3("m_Position"), "r": v3("m_Rotation"), "s": v3("m_Scale"), "rand": r4(s["randomDirectionAmount"]), "sphere": r4(s["sphericalDirectionAmount"]),
                        "len": r4(s.get("length", 5))}
    m = t["ColorModule"]
    if m["enabled"]:
        out["colorOver"] = colour(m["gradient"])
    m = t["SizeModule"]
    if m["enabled"]:
        out["sizeOver"] = [num(m["curve"]), num(m["y"]), num(m["z"])] if m["separateAxes"] else [num(m["curve"])]
    m = t["RotationModule"]
    if m["enabled"]:
        out["spin"] = [num(m["x"]), num(m["y"]), num(m["curve"])] if m["separateAxes"] else [num(m["curve"])]
    m = t["VelocityModule"]
    if m["enabled"]:
        out["vel"] = {"v": [num(m[x]) for x in "xyz"], "world": bool(m["inWorldSpace"]), "radial": num(m["radial"]), "orbit": [num(m["orbital" + x]) for x in "XYZ"], "mod": num(m["speedModifier"])}
    m = t["ForceModule"]
    if m["enabled"]:
        out["force"] = {"v": [num(m[x]) for x in "xyz"], "world": bool(m["inWorldSpace"])}
    m = t["ClampVelocityModule"]
    if m["enabled"]:
        out["limit"] = {"v": num(m["magnitude"]), "damp": r4(m["dampen"]), "drag": num(m["drag"])}
    m = t["NoiseModule"]
    if m["enabled"]:
        out["noise"] = {"k": num(m["strength"]), "f": r4(m["frequency"]), "scroll": num(m["scrollSpeed"])}
    m = t["UVModule"]
    if m["enabled"] and m["mode"] == 0:
        out["uv"] = {"x": m["tilesX"], "y": m["tilesY"], "row": m["animationType"] == 1, "rowMode": m["rowMode"], "rowIndex": m["rowIndex"],
                     "frame": num(m["frameOverTime"]), "start": num(m["startFrame"]), "cycles": r4(m["cycles"])}
    return out


def tree(tr: Any, sink: Sink, top: bool = True) -> dict[str, Any] | None:
    go = tr.m_GameObject.read()
    if not go.m_IsActive and not top:
        return None
    p, q, s = tr.m_LocalPosition, tr.m_LocalRotation, tr.m_LocalScale
    n: dict[str, Any] = {"name": go.m_Name, "p": [r4(p.x), r4(p.y), r4(p.z)], "q": [round(float(v), 6) for v in (q.x, q.y, q.z, q.w)], "s": [r4(s.x), r4(s.y), r4(s.z)]}
    for c in go.m_Component:
        o = c.component.deref()
        if o.type.name == "ParticleSystem":
            n["ps"] = system(o)
        elif o.type.name == "ParticleSystemRenderer":
            r, t = o.read(), o.read_typetree()
            if t["m_Enabled"] and r.m_Materials and t["m_RenderMode"] != 5:
                n["rend"] = {"mode": t["m_RenderMode"], "len": r4(t["m_LengthScale"]), "vel": r4(t["m_VelocityScale"]), "align": t["m_RenderAlignment"],
                             "pivot": [r4(t["m_Pivot"][x]) for x in "xyz"], "order": t["m_SortingOrder"], "maxSize": r4(t["m_MaxParticleSize"]),
                             "mat": sink.mat(r.m_Materials[0]), "mesh": sink.mesh(r.m_Mesh) if t["m_RenderMode"] == 4 else -1}
    kids = [k for ch in tr.m_Children if (k := tree(ch.read(), sink, False))]
    if kids:
        n["children"] = kids
    return n if "rend" in n or kids or top else None


def shared(game: str, out: Path) -> tuple[dict[str, Any], Sink, dict[str, Any], dict[str, Any]]:
    """The effects every map uses: ParticleManager's list, and those on the player and disc prefabs."""
    import UnityPy
    from UnityPy.classes import PPtr
    from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator

    data = Path(game) / "Boomerang Fu_Data"
    env = UnityPy.load(str(data / "Resources" / "unity default resources"))
    env.path = str(data)
    env.load_file(str(data / "level1"))
    env.load_file(str(data / "sharedassets1.assets"))
    scene = next(f for n, f in env.files.items() if n.endswith("level1"))
    assets = next(f for n, f in env.files.items() if n.endswith("sharedassets1.assets"))
    gen = TypeTreeGenerator(scene.unity_version)
    gen.load_local_dll_folder(str(data / "Managed"))
    sink, effects = Sink(Textures(out)), {}

    def fields(f: Any, cls: str) -> Any:
        for o in f.objects.values():
            if o.type.name == "MonoBehaviour":
                try:
                    if o.read(check_read=False).m_Script.read().m_ClassName == cls:
                        yield o, o.read_typetree(gen.get_nodes_up("Assembly-CSharp", cls))
                except Exception:  # noqa: BLE001
                    continue

    def root(f: Any, p: dict[str, int]) -> Any:
        return PPtr(m_FileID=p["m_FileID"], m_PathID=p["m_PathID"], assetsfile=f).deref().read(check_read=False).m_GameObject.read().m_Component[0].component.read()

    kinds = enum_names("PFXType")
    for _, t in fields(scene, "ParticleManager"):
        for e in t["particleEffectList"]:
            if e["prefab"]["m_PathID"]:
                off = e["offset"]
                effects[kinds.get(e["type"], str(e["type"]))] = {"offset": [off["x"], off["y"], off["z"]], "all": bool(e["recolorChildren"]), "tint": e["pfxColor"], "root": tree(root(scene, e["prefab"]), sink)}

    def named(tr: Any, want: tuple[str, ...], pre: str) -> None:
        name = tr.m_GameObject.read().m_Name
        if name in want and pre + name not in effects:
            effects[pre + name] = {"offset": [0, 0, 0], "all": False, "tint": 0, "root": tree(tr, sink)}
        for c in tr.m_Children:
            named(c.read(), want, pre)

    for o, t in fields(assets, "Player"):
        named(o.read(check_read=False).m_GameObject.read().m_Component[0].component.read(), ACTOR, "")
        for key, field in (("Footstep", "dustTrailPrefab"), ("Sliding", "slidingPFXPrefab")):
            effects[key] = {"offset": [0, 0, 0], "all": False, "tint": 0, "root": tree(root(assets, t[field]), sink)}
        break
    disc: dict[str, Any] = {}
    for o, t in fields(assets, "Disc"):
        named(o.read(check_read=False).m_GameObject.read().m_Component[0].component.read(), DISC, "Disc_")
        disc = disc_shape(PPtr(m_FileID=t["discRenderer"]["m_FileID"], m_PathID=t["discRenderer"]["m_PathID"], assetsfile=assets).read(), o.read(check_read=False).m_GameObject.m_PathID)
        break
    book: dict[str, Any] = {}
    for o, _t in fields(assets, "Powerup"):
        go = o.read(check_read=False).m_GameObject.read()
        top = go.m_Component[0].component.read()
        parts = {c.read().m_GameObject.read().m_Name: c.read() for c in top.m_Children}
        anim = next(c.component.read() for c in go.m_Component if c.component.deref().type.name == "Animator")
        book = book_shape(top, parts, anim, sink.textures)
        for key, part in (("BookGlow", "BookTransform"), ("BookSparkles", "Sparkles")):
            effects[key] = {"offset": [0, 0, 0], "all": False, "tint": 0, "root": tree(parts[part], sink)}
        break
    for _, t in fields(scene, "GameManager"):
        effects["VFXRico"] = {"offset": [0, 0, 0], "all": False, "tint": 0, "root": tree(root(scene, t["VFXRico"]), sink)}
    return effects, sink, disc, book


def book_shape(top: Any, parts: dict[str, Any], anim: Any, textures: Textures) -> dict[str, Any]:
    """The powerup book of Powerup.prefab: its mesh as it lies in BookTransform, its looks, and the curves of its three clips
    [start time, cubic coefficients a b c d]. Spawn: x y z, scale x y z. Glow: x y z, shadow scale x y z, emission r g b.
    Collect: scale x y z."""
    from characters import streamed

    def looks(tr: Any) -> tuple[Any, Any]:
        comps = [c.component.deref() for c in tr.m_GameObject.read().m_Component]
        return next(c for c in comps if c.type.name == "MeshFilter").read().m_Mesh.read(), next(c for c in comps if c.type.name == "MeshRenderer").read()

    tr = next(c.read() for c in parts["BookTransform"].m_Children)
    mesh, r = looks(tr)
    a, m = mesh_arrays(mesh), local_matrix(tr)
    p = a[0] @ m[:3, :3].T + m[:3, 3]
    n = a[1] @ np.linalg.inv(m[:3, :3])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    print("book:", len(p), "points, size", np.round(np.ptp(p, axis=0), 3))
    clips = {}
    for c in anim.m_Controller.read().m_AnimationClips:
        t = c.read().object_reader.read_typetree()
        clips[t["m_Name"].removeprefix("Powerup").lower()] = {"len": t["m_MuscleClip"]["m_StopTime"], "curves": streamed(t["m_MuscleClip"]["m_Clip"]["data"]["m_StreamedClip"])}
    v = lambda q, ks="xyz": [r4(getattr(q, k)) for k in ks]
    bt, sh = parts["BookTransform"], parts["Shadow"]
    return {"p": [r4(x) for x in p.reshape(-1)], "n": [r4(x) for x in n.reshape(-1)], "u": [r4(x) for x in a[2].reshape(-1)],
            "c": [r4(x) for x in a[3].reshape(-1)], "i": [int(x) for x in np.concatenate(a[4]).reshape(-1)],
            "scale": r4(top.m_LocalScale.x), "at": v(bt.m_LocalPosition), "q": v(bt.m_LocalRotation, "xyzw"), "cast": int(r.m_CastShadows), "recv": bool(r.m_ReceiveShadows),
            "mat": material(r.m_Materials[0].read(), textures), "shadow": {"p": v(sh.m_LocalPosition), "s": r4(sh.m_LocalScale.x), "mat": material(looks(sh)[1].m_Materials[0].read(), textures)},
            "clips": clips}


def disc_shape(r: Any, top: int) -> dict[str, Any]:
    """The thrown disc's mesh, placed as Disc.prefab has it."""
    go = r.m_GameObject.read()
    comps = [c.component.deref() for c in go.m_Component]
    a = mesh_arrays(next(c for c in comps if c.type.name == "MeshFilter").read().m_Mesh.read())
    m, tr = np.eye(4), next(c for c in comps if c.type.name == "Transform").read()
    chain = []
    while tr.m_GameObject.m_PathID != top:
        m = local_matrix(tr) @ m
        chain.append(tr.m_GameObject.read().m_Name)
        tr = tr.m_Father.read()
    p = a[0] @ m[:3, :3].T + m[:3, 3]
    n = a[1] @ np.linalg.inv(m[:3, :3])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    print("disc:", " < ".join(chain), "size", np.round(np.ptp(p, axis=0), 3), "middle", np.round((p.max(0) + p.min(0)) / 2, 3))
    return {"p": [r4(x) for x in p.reshape(-1)], "n": [r4(x) for x in n.reshape(-1)], "u": [r4(x) for x in a[2].reshape(-1)],
            "c": [r4(x) for x in a[3].reshape(-1)], "i": [int(x) for x in np.concatenate(a[4]).reshape(-1)]}


def enum_names(name: str) -> dict[int, str]:
    import re

    src = REPO / "raw_extracted" / "decompiled" / f"{name}.cs"
    if src.exists():
        return {int(v): k for k, v in re.findall(r"(\w+) = (\d+)", src.read_text(encoding="utf-8"))}
    names = ("None DiscSpawn SpawnBurst GroundSlam ShieldPop Debris Splash Splatter OOBBurst FireBurst Disarm LeafBurst WaterBubbles - SteamBurst CrateSmash Sink "
             "SplashMini - CloudPuff CloudPuffMini DiscFloatingOnWater DiscFloatingOnClouds SparkleBurst Teleport Explosion ExplosionDebris ExplosionMini ExplosionFire "
             "ExplosionFreeze ExplosionFreezeMini TeleportExit DiscTrail DecoyPuff TileSplash TileSplashMedium TileSplashLarge RevealHider HitByObstacle ChairSmash "
             "ExplosionInsideObstacle HighFive ExitManhole").split()
    return dict(enumerate(names))


def of_map(args: tuple[str, int, str, str, str]) -> tuple[str, list[dict[str, Any]], list[Any], list[Any]]:
    """Particle systems standing in a map: dust, god rays, clouds, water sparkles, the streaks on moving walls."""
    import UnityPy

    _, index, game, arena_path, out_dir = args
    data = Path(game) / "Boomerang Fu_Data"
    env = UnityPy.load(str(data / "Resources" / "unity default resources"))
    env.path = str(data)
    env.load_file(str(data / f"level{index}"))
    f = next(x for n, x in env.files.items() if n.endswith(f"level{index}"))
    sink, out = Sink(Textures(Path(out_dir))), []
    pack = Pack(json.loads(Path(arena_path).read_text(encoding="utf-8")))
    for o in f.objects.values():
        if o.type.name != "ParticleSystem":
            continue
        tr = o.read().m_GameObject.read().m_Component[0].component.read()
        up, on, world, nested = tr, True, np.eye(4), False
        while True:
            go = up.m_GameObject.read()
            on = on and bool(go.m_IsActive)
            world = local_matrix(up) @ world
            nested = nested or (up is not tr and any(c.component.deref().type.name == "ParticleSystem" for c in go.m_Component))
            if not up.m_Father.m_PathID:
                break
            up = up.m_Father.read()
        if not on or nested:
            continue
        n = tree(tr, sink)
        if n:
            at = pack.M @ world
            n["m"] = [round(float(v), 5) for v in world[:3].reshape(-1)]
            n["at"] = [round(float(v), 3) for v in at[:3, 3]]
            out.append(n)
    return Path(arena_path).stem, out, sink.materials, sink.meshes


def main() -> int:
    from owned import owned_arenas

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game", default=next((g for g in GAMES if Path(g).is_dir()), GAMES[0]))
    ap.add_argument("--out", default=str(Path.home() / ".bfu" / "visuals"))
    a = ap.parse_args()
    data, out = Path(a.game) / "Boomerang Fu_Data", Path(a.out)
    if not data.is_dir():
        raise SystemExit(f"no game at {a.game}; pass --game")
    index = level_files(data)
    jobs, mine = [], owned_arenas(a.game)
    for f in sorted((REPO / "data" / "arenas").glob("*.json")):
        scene = Path(str(json.loads(f.read_text(encoding="utf-8")).get("source_scene") or "")).stem.lower()
        if scene in index and f.stem in mine:
            jobs.append((scene, index[scene], a.game, str(f), a.out))
    with ProcessPoolExecutor(6) as ex:
        maps = ex.map(of_map, jobs)
        effects, sink, disc, book = shared(a.game, out)
        doc: dict[str, Any] = {"version": 1, "effects": effects, "disc": disc, "book": book, "maps": {}, "materials": sink.materials, "meshes": sink.meshes}
        ids: dict[str, int] = {json.dumps(m): i for i, m in enumerate(sink.materials)}
        shapes: dict[str, int] = {json.dumps(m): i for i, m in enumerate(sink.meshes)}
        for name, nodes, mats, meshes in maps:
            def fix(n: dict[str, Any]) -> None:
                if r := n.get("rend"):
                    for key, own, seen, all_ in (("mat", mats, ids, doc["materials"]), ("mesh", meshes, shapes, doc["meshes"])):  # noqa: B023
                        if r[key] >= 0:
                            k = json.dumps(own[r[key]])
                            if k not in seen:
                                seen[k] = len(all_)
                                all_.append(own[r[key]])
                            r[key] = seen[k]
                for c in n.get("children", []):
                    fix(c)

            for n in nodes:
                fix(n)
            doc["maps"][name] = nodes
    (out / "fx.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    print(f"{len(effects)} effects, {sum(map(len, doc['maps'].values()))} in {len(doc['maps'])} maps, {len(doc['materials'])} materials, {(out / 'fx.json').stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
