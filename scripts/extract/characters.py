# /// script
# requires-python = ">=3.10"
# dependencies = ["UnityPy>=1.22", "TypeTreeGeneratorAPI", "pillow", "numpy"]
# ///
"""Read the characters (skeleton, meshes, textures, faces, animations) out of YOUR installed copy of
Boomerang Fu, so the viewer can draw the fighters as the game does.

    uv run scripts/extract/characters.py [--game DIR] [--out ~/.bfu/visuals]

Like visuals.py: the result is the game's own artwork, it stays on this machine and must not be committed or
shared. Characters from DLC you do not own are not read (owned.py). Everything is kept in Unity's own numbers; the viewer mirrors the frame.

  chars/<name>.json  nodes (the prefab's transforms), meshes, materials, clips
  chars/<name>.dat   per mesh: pos f32x3, normal f32x3, uv f32x2, colour u8x4[, bone u8x4, weight f32x4]
                     (each as one block), then u32 indices per submesh, then bind poses f32x16 (row major);
                     per clip track: f32 values, one row per 1/60 s
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from owned import owned  # noqa: E402
from visuals import GAMES, Textures, material, mesh_arrays  # noqa: E402

BASE = {1: "eggplant", 2: "avocado", 4: "banana", 8: "milk", 16: "watermelon", 32: "donut", 64: "coffee",
        128: "paddlepop", 256: "bacon", 512: "bread", 1024: "carrot", 2048: "sushi", 4096: "burger", 8192: "hotsauce"}
DLC = {1: {16384: "ramen", 32768: "pineapple", 65536: "bubbletea", 131072: "chips"},
       2: {262144: "chocolate", 524288: "jelly", 1048576: "grapes", 2097152: "saltandpepper"}, 3: {4194304: "fish", 8388608: "coconut"}}
NAMES = {**BASE, **{k: v for d in DLC.values() for k, v in d.items()}}


def may_read(game: str) -> dict[int, str]:
    """CharacterType -> file name, of those this copy of the game has."""
    return {**BASE, **{k: v for p in owned(game) if p for k, v in DLC[p].items()}}

FPS = 60


def trs(t: Any) -> list[list[float]]:
    p, q, s = t.m_LocalPosition, t.m_LocalRotation, t.m_LocalScale
    return [[p.x, p.y, p.z], [q.x, q.y, q.z, q.w], [s.x, s.y, s.z]]


def streamed(clip: dict[str, Any]) -> list[list[tuple[float, ...]]]:
    """Curves of a StreamedClip: per curve, (start time, cubic coefficients a b c d)."""
    raw = struct.pack(f"<{len(clip['data'])}I", *clip["data"])
    keys: list[list[tuple[float, ...]]] = [[] for _ in range(clip["curveCount"])]
    at = 0
    while at < len(raw):
        t, n = struct.unpack_from("<fi", raw, at)
        at += 8
        for _ in range(n):
            i, a, b, c, d = struct.unpack_from("<iffff", raw, at)
            at += 20
            if abs(t) < 1e6:
                keys[i].append((t, a, b, c, d))
    return keys


def sample_clip(tree: dict[str, Any], paths: dict[int, int]) -> tuple[float, bool, list[tuple[int, int, np.ndarray]]]:
    """(length, loops, [(node, 0 position / 1 rotation / 2 scale, values[frame, 3 or 4])])."""
    mc = tree["m_MuscleClip"]
    start, stop = mc["m_StartTime"], mc["m_StopTime"]
    c = mc["m_Clip"]["data"]
    s, dense, const = c["m_StreamedClip"], c["m_DenseClip"], c["m_ConstantClip"]["data"]
    n = max(1, round((stop - start) * FPS)) + 1
    times = np.minimum(start + np.arange(n) / FPS, stop)
    curves: list[np.ndarray] = []
    for keys in streamed(s):
        if not keys:
            curves.append(np.zeros(n))
            continue
        k = np.array(keys)
        i = np.clip(np.searchsorted(k[:, 0], times + 1e-6, side="right") - 1, 0, len(k) - 1)
        dt = np.maximum(times - k[i, 0], 0)
        curves.append(((k[i, 1] * dt + k[i, 2]) * dt + k[i, 3]) * dt + k[i, 4])
    if dense["m_CurveCount"]:
        d = np.array(dense["m_SampleArray"]).reshape(dense["m_FrameCount"], dense["m_CurveCount"])
        grid = dense["m_BeginTime"] + np.arange(len(d)) / dense["m_SampleRate"]
        curves += [np.interp(times, grid, d[:, j]) for j in range(d.shape[1])]
    curves += [np.full(n, v) for v in const]
    out, at = [], 0
    for b in tree["m_ClipBindingConstant"]["genericBindings"]:
        width = {1: 3, 2: 4, 3: 3, 4: 3}.get(b["attribute"], 1) if b["typeID"] == 4 else 1
        if b["typeID"] == 4 and b["attribute"] in (1, 2, 3) and b["path"] in paths:
            v = np.stack(curves[at:at + width], 1)
            if b["attribute"] == 2:
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
                for f in range(1, len(v)):  # shortest way round between neighbours
                    if np.dot(v[f], v[f - 1]) < 0:
                        v[f] = -v[f]
            out.append((paths[b["path"]], b["attribute"] - 1, v))
        at += width
    return stop - start, bool(mc.get("m_LoopTime")), out


def skin(mesh: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    from UnityPy.helpers.MeshHelper import MeshHandler

    h = MeshHandler(mesh)
    h.process()
    if not h.m_BoneIndices:
        return None
    n = h.m_VertexCount
    idx = np.asarray(h.m_BoneIndices, dtype=np.int64).reshape(n, -1)
    wgt = np.asarray(h.m_BoneWeights, dtype=np.float64).reshape(n, -1) if h.m_BoneWeights else np.ones(idx.shape)
    if wgt.shape[1] == 4:  # compressed meshes: UnityPy gets the last weight wrong (1 - 31 * the others)
        bad = wgt[:, 3] < 0
        wgt[bad, 3] = 1.0 - wgt[bad, :3].sum(axis=1)
    pad = 4 - idx.shape[1]
    if pad > 0:
        idx, wgt = np.hstack([idx, np.zeros((n, pad), np.int64)]), np.hstack([wgt, np.zeros((n, pad))])
    wgt /= np.maximum(wgt.sum(1, keepdims=True), 1e-9)
    binds = np.array([[getattr(b, f"e{r}{c}") for r in range(4) for c in range(4)] for b in mesh.m_BindPose])
    return idx[:, :4], wgt[:, :4], binds


def character(args: tuple[str, str, int]) -> str:
    game, out_dir, pid = args
    import UnityPy
    from UnityPy.classes import PPtr
    from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator

    data, out = Path(game) / "Boomerang Fu_Data", Path(out_dir)
    env = UnityPy.load(str(data / "sharedassets1.assets"))
    f = next(iter(env.files.values()))
    gen = TypeTreeGenerator(f.unity_version)
    gen.load_local_dll_folder(str(data / "Managed"))
    comp = f.objects[pid].read(check_read=False)
    fields = f.objects[pid].read_typetree(gen.get_nodes_up("Assembly-CSharp", comp.m_Script.read().m_ClassName))
    name = NAMES[fields["characterType"]]
    ref = lambda p: PPtr(m_FileID=p["m_FileID"], m_PathID=p["m_PathID"], assetsfile=f)  # noqa: E731

    textures = Textures(out)
    blob = bytearray()
    nodes: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    mats: list[dict[str, Any]] = []
    mat_ids: dict[tuple[int, int], int] = {}
    tf_node: dict[int, int] = {}
    go_node: dict[int, int] = {}
    renderers: list[tuple[int, Any]] = []
    anim_node = -1

    def mat_id(p: Any) -> int:
        fid, path = (p["m_FileID"], p["m_PathID"]) if isinstance(p, dict) else (p.m_FileID, p.m_PathID)
        if not path:
            return -1
        if (fid, path) not in mat_ids:
            mat_ids[(fid, path)] = len(mats)
            mats.append(material((ref(p) if isinstance(p, dict) else p).read(), textures))
        return mat_ids[(fid, path)]

    def visit(tr: Any, parent: int) -> None:
        nonlocal anim_node
        go = tr.m_GameObject.read()
        i = len(nodes)
        tf_node[tr.object_reader.path_id] = i
        go_node[go.object_reader.path_id] = i
        p, q, s = trs(tr)
        nodes.append({"name": go.m_Name, "parent": parent, "p": p, "q": q, "s": s, "on": bool(go.m_IsActive)})
        for c in go.m_Component:
            r = c.component.deref()
            if r.type.name == "Animator" and anim_node < 0:  # later ones belong to the flying slices
                anim_node = i
            if r.type.name in ("SkinnedMeshRenderer", "MeshRenderer"):
                renderers.append((i, r))
        for c in tr.m_Children:
            visit(c.read(), i)

    root = comp.m_GameObject.read()
    visit(root.m_Component[0].component.read(), -1)

    for i, reader in renderers:
        r = reader.read()
        skinned = reader.type.name == "SkinnedMeshRenderer"
        if skinned:
            mesh = r.m_Mesh.read()
        else:
            go = r.m_GameObject.read()
            mf = next((c.component.read() for c in go.m_Component if c.component.deref().type.name == "MeshFilter"), None)
            if mf is None or not mf.m_Mesh.m_PathID:
                continue
            mesh = mf.m_Mesh.read()
        arrays = mesh_arrays(mesh)
        if arrays is None:
            continue
        pos, nor, uv, col, subs = arrays
        e: dict[str, Any] = {"node": i, "name": mesh.m_Name, "verts": len(pos), "at": len(blob), "on": bool(r.m_Enabled),
                             "cast": int(r.m_CastShadows), "recv": bool(r.m_ReceiveShadows), "tris": [len(t) for t in subs],
                             "mats": [mat_id(m) for m in r.m_Materials]}
        for a in (pos.astype("<f4"), nor.astype("<f4"), uv.astype("<f4"), np.round(np.clip(col, 0, 1) * 255).astype("u1")):
            blob.extend(a.tobytes())
        bones = skin(mesh) if skinned and r.m_Bones else None
        if bones:
            idx, wgt, binds = bones
            e["bones"] = [tf_node.get(b.m_PathID, 0) for b in r.m_Bones]
            blob.extend(idx.astype("u1").tobytes() + wgt.astype("<f4").tobytes())
        for t in subs:
            blob.extend(t.astype("<u4").tobytes())
        if bones:
            blob.extend(binds.astype("<f4").tobytes())
        meshes.append(e)

    # Clip bindings are CRC32 of the path below the Animator
    paths: dict[int, int] = {}

    def path_of(i: int, prefix: str) -> None:
        for j, nd in enumerate(nodes):
            if nd["parent"] == i:
                p = f"{prefix}/{nd['name']}" if prefix else nd["name"]
                paths[zlib.crc32(p.encode())] = j
                path_of(j, p)

    path_of(anim_node, "")
    clips = {}
    for pair in ref(fields["animControllerGameplay"]).read().m_Clips:
        original = pair.m_OriginalClip.read()
        clip = pair.m_OverrideClip.read() if pair.m_OverrideClip.m_PathID else original
        ct = clip.object_reader.read_typetree()
        length, loop, tracks = sample_clip(ct, paths)
        steps = [round(e["time"], 4) for e in ct["m_Events"] if e["functionName"] == "Footstep"]
        rows = []
        for node, prop, v in tracks:
            if np.ptp(v, axis=0).max() < 1e-5:
                v = v[:1]
            rows.append([node, prop, len(v), len(blob)])
            blob.extend(v.astype("<f4").tobytes())
        clips[original.m_Name] = {"len": length, "loop": loop, "tracks": rows, **({"steps": steps} if steps else {})}

    # The pieces that fly off when the character is cut (Debris3D)
    slices = []
    for o in f.objects.values():
        if o.type.name != "MonoBehaviour":
            continue
        try:
            b = o.read(check_read=False)
            if b.m_GameObject.m_PathID not in go_node or b.m_Script.read().m_ClassName != "DeathSlice":
                continue
            t = o.read_typetree(gen.get_nodes_up("Assembly-CSharp", "DeathSlice"))
        except Exception:  # noqa: BLE001 - not a component of this prefab
            continue
        rb = ref(t["rb"]).read()
        slices.append({"node": go_node[b.m_GameObject.m_PathID], "debris": tf_node[t["debris"]["m_PathID"]], "drag": getattr(rb, "m_LinearDrag", 0.0),
                       **{k: t[k] for k in ("speed", "speedZ", "gravityMod", "bounciness", "floorThreshold", "spinSpeedStart", "spinSpeedBounce",
                                            "lifetimeDuration", "vanishDuration", "orientUpwards")}})
    by_name = {}
    for o in f.objects.values():
        if o.type.name == "Material" and (n := o.peek_name()) in ("Disc_DIFF", "Disc_Golden", "ShadowCircle"):
            by_name.setdefault(n, o.path_id)
    shared = {n: mat_id({"m_FileID": 0, "m_PathID": pid2}) for n, pid2 in by_name.items()}

    objs = lambda key: [go_node[p["m_PathID"]] for p in fields.get(key) or [] if p["m_PathID"] in go_node]  # noqa: E731
    one = lambda key: tf_node.get((fields.get(key) or {}).get("m_PathID"), go_node.get((fields.get(key) or {}).get("m_PathID"), -1))  # noqa: E731
    rend = {r.path_id: i for i, r in renderers}
    vec = lambda key: [fields[key][k] for k in "xyz"]  # noqa: E731
    rgb = lambda key: [round(fields[key][k], 5) for k in "rgb"]  # noqa: E731
    doc = {
        "version": 1, "name": name, "type": fields["characterType"], "color": rgb("colorDefault"), "disc_color": rgb("_discColor"),
        "offset": vec("characterOffset"), "shadow_offset": vec("shadowOffset"), "shadow_scale": fields.get("shadowScale", 1),
        "faces": {k: fields[k] for k in ("idleFace", "blinkFace", "victoryFace", "spawnFace") if k in fields},
        "animator": anim_node, "hip": one("hipJoint"), "neck": one("neckJoint"), "hat": one("hatJoint"), "face_joint": one("faceJoint"),
        "discs": [one("rightDisc"), one("leftDisc")], "faceplate": rend.get(fields["faceplate"]["m_PathID"], -1),
        "normal": objs("bodyNormal"), "sliced": objs("bodySliced"), "squishable": objs("squishableBits"), "squished": one("bodySquished"),
        "death_slice": next((i for i, n in enumerate(nodes) if n["name"] == "DeathSlice"), -1),
        "body": [rend[p["m_PathID"]] for p in fields.get("colorableBits") or [] if p["m_PathID"] in rend],
        "burnt": mat_id(fields["bodyMatBurnt"]) if fields.get("bodyMatBurnt") else -1,
        "slices": slices, "slice_vectors": [[v["x"], v["y"]] for v in fields.get("sliceVectors") or []], "shared": shared,
        "nodes": nodes, "meshes": meshes, "materials": mats, "clips": clips,
    }
    (out / "chars").mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, separators=(",", ":"))
    text = re.sub(r"-?\d+\.\d{7,}(e-?\d+)?", lambda m: f"{float(m.group()):.6g}", text)
    (out / "chars" / f"{name}.json").write_text(text, encoding="utf-8")
    (out / "chars" / f"{name}.dat").write_bytes(bytes(blob))
    return f"{name}: {len(nodes)} nodes, {len(meshes)} meshes, {sum(sum(m['tris']) for m in meshes)} triangles, {len(clips)} clips, {len(blob) / 1e6:.1f} MB"


def find(game: str) -> list[int]:
    """Path ids of the Character* components."""
    names = may_read(game)
    import UnityPy
    from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator

    data = Path(game) / "Boomerang Fu_Data"
    f = next(iter(UnityPy.load(str(data / "sharedassets1.assets")).files.values()))
    gen = TypeTreeGenerator(f.unity_version)
    gen.load_local_dll_folder(str(data / "Managed"))
    out = []
    for o in f.objects.values():
        if o.type.name != "MonoBehaviour":
            continue
        try:
            cls = o.read(check_read=False).m_Script.read().m_ClassName
            if cls.startswith("Character") and o.read_typetree(gen.get_nodes_up("Assembly-CSharp", cls)).get("characterType") in names:
                out.append(o.path_id)
        except Exception:  # noqa: BLE001 - not a character prefab
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game", default=next((g for g in GAMES if Path(g).is_dir()), GAMES[0]))
    ap.add_argument("--out", default=str(Path.home() / ".bfu" / "visuals"))
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if not (Path(a.game) / "Boomerang Fu_Data").is_dir():
        raise SystemExit(f"no game at {a.game}; pass --game")
    with ProcessPoolExecutor(a.jobs) as ex:
        for line in ex.map(character, [(a.game, a.out, p) for p in find(a.game)]):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
