# /// script
# requires-python = ">=3.10"
# dependencies = ["UnityPy>=1.22", "TypeTreeGeneratorAPI", "pillow", "numpy"]
# ///
"""Read the hats of the base game out of YOUR installed copy of Boomerang Fu: the viewer puts them on players who chose
the same character. Run after characters.py; like there, the result stays on this machine and is never committed.

    uv run scripts/extract/hats.py [--game DIR] [--out ~/.bfu/visuals]

  chars/hats.json  hats: which joint they sit on, who may not wear them, nodes, meshes; materials
  chars/hats.dat   the meshes, as in characters.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from characters import NAMES as CHARACTERS, trs  # noqa: E402
from owned import owned  # noqa: E402
from visuals import GAMES, Textures, material, mesh_arrays  # noqa: E402

# HatType.cs, in order from 1
NAMES = ("crown chef bow bamboo glasses antlers aviators cat_ears halo hard_hat snorkel straw_boater top_hat witch wizard party birds_nest fez "
         "flower fork graduation korean_gat roman_helmet saucepan sombrero viking bike_helmet_blue bike_helmet_pink baseball_cap_green "
         "baseball_cap_blue captain pirate beanie lemon cherry horns bat_wings").split()


def library(data: Path) -> tuple[Any, Any, list[dict[str, Any]]]:
    """GameManager.hatLibrary, the file it is in, and what reads the types of its scripts."""
    import UnityPy
    from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator

    for name in ("level0", "sharedassets0.assets", "resources.assets", "level1", "sharedassets1.assets"):
        if not (data / name).is_file():
            continue
        f = next(iter(UnityPy.load(str(data / name)).files.values()))
        gen = TypeTreeGenerator(f.unity_version)
        gen.load_local_dll_folder(str(data / "Managed"))
        for o in f.objects.values():
            if o.type.name != "MonoBehaviour":
                continue
            try:
                if o.read(check_read=False).m_Script.read().m_ClassName != "GameManager":
                    continue
                return f, gen, o.read_typetree(gen.get_nodes_up("Assembly-CSharp", "GameManager"))["hatLibrary"]
            except Exception:  # noqa: BLE001 - a script that is not there
                continue
    raise SystemExit("no hats found in this copy of the game")


def main() -> int:
    from UnityPy.classes import PPtr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game", default=next((g for g in GAMES if Path(g).is_dir()), GAMES[0]))
    ap.add_argument("--out", default=str(Path.home() / ".bfu" / "visuals"))
    a = ap.parse_args()
    data, out = Path(a.game) / "Boomerang Fu_Data", Path(a.out)
    if not data.is_dir():
        raise SystemExit(f"no game at {a.game}; pass --game")
    f, gen, hats = library(data)
    textures, blob = Textures(out), bytearray()
    mats: list[dict[str, Any]] = []
    mat_ids: dict[tuple[str, int], int] = {}
    made, mine = [], owned(a.game)

    def debris(ref: dict[str, int]) -> dict[str, float] | None:
        """How it flies when its wearer is cut (Debris3D)."""
        if not ref["m_PathID"]:
            return None
        o = PPtr(m_FileID=ref["m_FileID"], m_PathID=ref["m_PathID"], assetsfile=f).deref()
        t = o.read_typetree(gen.get_nodes_up("Assembly-CSharp", o.read(check_read=False).m_Script.read().m_ClassName))
        rb = PPtr(m_FileID=t["rb"]["m_FileID"], m_PathID=t["rb"]["m_PathID"], assetsfile=o.assets_file).read()
        return {"drag": getattr(rb, "m_LinearDrag", 0.0), **{k: t[k] for k in (
            "speed", "speedZ", "gravityMod", "bounciness", "floorThreshold", "spinSpeedStart", "spinSpeedBounce", "lifetimeDuration", "vanishDuration")}}

    for h in hats:
        kind, dlc = h["hatType"], h["dlcID"]
        if not kind or dlc not in mine or not h["hatPrefab"]["m_PathID"]:
            continue
        nodes: list[dict[str, Any]] = []
        meshes: list[dict[str, Any]] = []

        def visit(tr: Any, parent: int) -> None:
            go = tr.m_GameObject.read()
            i = len(nodes)
            p, q, s = trs(tr)
            nodes.append({"name": go.m_Name, "parent": parent, "p": p if parent >= 0 else [0, 0, 0], "q": q, "s": s if parent >= 0 else [1, 1, 1],
                          "on": bool(go.m_IsActive) or parent < 0})  # AddHat puts it at the joint's own origin and size
            parts = {c.component.deref().type.name: c.component for c in go.m_Component}
            if "MeshFilter" in parts and "MeshRenderer" in parts and parts["MeshFilter"].read().m_Mesh.m_PathID:
                r, mesh = parts["MeshRenderer"].read(), parts["MeshFilter"].read().m_Mesh.read()
                arrays = mesh_arrays(mesh)
                if arrays is not None:
                    pos, nor, uv, col, subs = arrays
                    ids = []
                    for m in r.m_Materials:
                        rd = m.deref()
                        key = (rd.assets_file.name, rd.path_id)
                        if key not in mat_ids:
                            mat_ids[key] = len(mats)
                            mats.append(material(m.read(), textures))
                        ids.append(mat_ids[key])
                    meshes.append({"node": i, "name": mesh.m_Name, "verts": len(pos), "at": len(blob), "on": bool(r.m_Enabled),
                                   "cast": int(r.m_CastShadows), "recv": bool(r.m_ReceiveShadows), "tris": [len(t) for t in subs], "mats": ids})
                    for x in (pos.astype("<f4"), nor.astype("<f4"), uv.astype("<f4"), np.round(np.clip(col, 0, 1) * 255).astype("u1")):
                        blob.extend(x.tobytes())
                    for t in subs:
                        blob.extend(t.astype("<u4").tobytes())
            for c in tr.m_Children:
                visit(c.read(), i)

        go = PPtr(m_FileID=h["hatPrefab"]["m_FileID"], m_PathID=h["hatPrefab"]["m_PathID"], assetsfile=f).read()
        visit(go.m_Component[0].component.read(), -1)
        made.append({"id": NAMES[kind - 1], "face": h["hatAttachment"] == 1, "tall": bool(h["isTall"]), "banned": [CHARACTERS[c] for c in h["bannedCharacters"] if c in CHARACTERS],
                     "debris": debris(h["hatDebrisPrefab"]),
                     "nodes": nodes, "meshes": meshes})
        print(f"{NAMES[kind - 1]}: {len(meshes)} meshes, {sum(sum(m['tris']) for m in meshes)} triangles, not for {', '.join(made[-1]['banned']) or 'nobody'}")
    (out / "chars").mkdir(parents=True, exist_ok=True)
    text = json.dumps({"version": 1, "hats": made, "materials": mats}, separators=(",", ":"))
    text = re.sub(r"-?\d+\.\d{7,}(e-?\d+)?", lambda m: f"{float(m.group()):.6g}", text)
    (out / "chars" / "hats.json").write_text(text, encoding="utf-8")
    (out / "chars" / "hats.dat").write_bytes(bytes(blob))
    print(f"{len(made)} hats, {len(blob) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
