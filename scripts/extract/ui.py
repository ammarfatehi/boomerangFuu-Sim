# /// script
# requires-python = ">=3.10"
# dependencies = ["UnityPy>=1.22", "TypeTreeGeneratorAPI", "pillow", "numpy"]
# ///
"""Export what the game's menus and its round start, score and victory screens are drawn with, for the web viewer.

    uv run --no-project scripts/extract/ui.py

Reads the player's own copy of the game and writes, next to what visuals.py makes (never into the repo):

  ~/.bfu/visuals/ui/index.json   {sprites: {name: {file, w, h}}, chars: {bread: {name, portrait, slam}}, text: {...}, font,
                                  powers: {fire_disc: {icon, color, name}}, maps: {rooms: picture}}
  ~/.bfu/visuals/ui/*.png, font.dat (the game's typeface; a neutral name, because download managers snatch font files)
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from characters import may_read  # noqa: E402
from owned import owned  # noqa: E402
from visuals import GAMES  # noqa: E402

# name in the viewer -> name of the sprite in the game
SPRITES = {
    "trophy": "TrophyIcon", "disc": "Disc", "crown": "CrownIcon",
    "skull": "SkullIcon", "circle": "UILobbyPlayerCircleFilled", "ribbon": "Ribbon", "vignette": "UI_Vignette",
    "dashed": "UILobbyPlayerCircleDashed", "corner": "Decorative_CornerPiece", "padlock": "Padlock", "arrow": "UIArrow", "tick": "Tick", "cross": "Cross",
}
# PowerupType -> the sim's name (sim_core/src/powerups.rs), and the key of its name on screen (Powerup.GetPowerupNameString)
POWERS = {
    2: ("caffeinated", "movefaster"), 4: ("dash_through_walls", "dashthroughwalls"), 8: ("reverse_inputs", "reverseinputs"),
    16: ("shield", "shield"), 32: ("explosive", "explosivedisc"), 64: ("multi_disc", "multidisc"), 128: ("teleport_disc", "teleportdisc"),
    256: ("fire_disc", "firedisc"), 512: ("extra_boomerang", "extradisc"), 1024: ("slime_disc", "icedisc"), 2048: ("disguise", "disguise"),
    8192: ("controlled_disc", "controlleddisc"), 16384: ("shrinking_bounds", "shrinkingbounds"), 32768: ("decoy", "decoy"), 65536: ("drill_disc", "drilldisc"),
}
WORDS = re.compile(rb"[a-z][a-z0-9_]{2,60}")


def terms(raw: bytes) -> dict[str, str]:
    """I2.Loc's table: a term is its key, eight bytes, and one string per language, English first."""
    out: dict[str, str] = {}

    def text(at: int) -> tuple[str, int] | None:
        if at + 4 > len(raw):
            return None
        n = struct.unpack_from("<i", raw, at)[0]
        if not 0 <= n < 4000 or at + 4 + n > len(raw):
            return None
        try:
            return raw[at + 4 : at + 4 + n].decode("utf-8"), at + 4 + (n + 3) // 4 * 4
        except UnicodeDecodeError:
            return None

    for m in WORDS.finditer(raw):
        n = len(m.group())
        if m.start() < 4 or struct.unpack_from("<i", raw, m.start() - 4)[0] != n:
            continue
        at = m.start() + (n + 3) // 4 * 4
        if raw[at : at + 4] != b"\0\0\0\0" or at + 8 > len(raw) or not 5 <= struct.unpack_from("<i", raw, at + 4)[0] <= 40:
            continue
        t = text(at + 8)
        if t and t[0]:
            out[m.group().decode()] = t[0]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game", default=next((g for g in GAMES if Path(g).is_dir()), GAMES[0]))
    ap.add_argument("--out", default=str(Path.home() / ".bfu" / "visuals"))
    a = ap.parse_args()
    data, out = Path(a.game) / "Boomerang Fu_Data", Path(a.out) / "ui"
    if not data.is_dir():
        raise SystemExit(f"no game at {a.game}; pass --game")
    out.mkdir(parents=True, exist_ok=True)

    import UnityPy
    from UnityPy.classes import PPtr
    from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator

    env = UnityPy.load(str(data / "sharedassets1.assets"), str(data / "sharedassets0.assets"))
    files = {n.replace("\\", "/").split("/")[-1]: f for n, f in env.files.items()}
    f = files["sharedassets1.assets"]
    gen = TypeTreeGenerator(f.unity_version)
    gen.load_local_dll_folder(str(data / "Managed"))

    def save(sprite: Any, name: str) -> dict[str, Any]:
        img = sprite.image.convert("RGBA")
        r = sprite.m_Rect
        if img.size != (round(r.width), round(r.height)):  # trimmed: put it back where it was
            from PIL import Image

            full = Image.new("RGBA", (round(r.width), round(r.height)))
            o = sprite.m_RD.textureRectOffset
            full.paste(img, (round(o.x), round(r.height - o.y - img.size[1])))
            img = full
        img.save(out / f"{name}.png")
        return {"file": f"{name}.png", "w": img.size[0], "h": img.size[1]}

    sprites, chars, font = {}, {}, False
    names, mine = may_read(str(data.parent)), owned(str(data.parent))
    wanted = {v: k for k, v in SPRITES.items()}
    for g in files.values():
        for o in g.objects.values():
            if o.type.name == "Sprite" and (k := wanted.get(o.peek_name() or "")) and k not in sprites:
                sprites[k] = save(o.read(), k)
            elif o.type.name == "Font" and o.peek_name() == "MikadoBold":
                blob = o.read().m_FontData
                (out / "font.dat").write_bytes(bytes(x & 255 for x in blob) if isinstance(blob, list) else bytes(blob))
                font = True
    raw = next(o.get_raw_data() for o in UnityPy.load(str(data / "resources.assets")).objects
               if o.type.name == "MonoBehaviour" and b"matchaward_noaward" in o.get_raw_data())
    said = terms(raw)
    for o in f.objects.values():
        if o.type.name != "MonoBehaviour":
            continue
        try:
            cls = o.read(check_read=False).m_Script.read().m_ClassName
            if not cls.startswith("Character"):
                continue
            t = o.read_typetree(gen.get_nodes_up("Assembly-CSharp", cls))
            name = names[t["characterType"]]
        except Exception:  # noqa: BLE001 - not one of those
            continue
        p = t["scoresSpriteIdle"]
        portrait = save(PPtr(m_FileID=p["m_FileID"], m_PathID=p["m_PathID"], assetsfile=f).read(), f"portrait_{name}")
        chars[name] = {"portrait": portrait, "slam": round(t["groundSlamDelayOnSpawn"], 4)}
    catalog = json.loads((Path(__file__).resolve().parents[2] / "data" / "catalog" / "maps.json").read_text(encoding="utf-8"))
    ids = {Path(m["rawExtractedScene"]).stem: m["id"] for m in (catalog["maps"] if isinstance(catalog, dict) else catalog) if m.get("rawExtractedScene")}
    maps = {}
    for o in f.objects.values():
        if o.type.name != "MonoBehaviour":
            continue
        try:
            if o.read(check_read=False).m_Script.read().m_ClassName != "LevelAsset":
                continue
        except Exception:  # noqa: BLE001 - a script of some library
            continue
        t = o.read_typetree(gen.get_nodes_up("Assembly-CSharp", "LevelAsset"))
        p = t["mapSprite"]
        if t["requiredDLC"] not in mine or not p["m_PathID"]:
            continue  # the viewer has drawings of its own for those
        name = ids.get(t["m_Name"]) or re.sub(r"(?<=[a-z])(?=[A-Z0-9])", "_", t["m_Name"].removeprefix("Level")).lower()
        maps[name] = save(PPtr(m_FileID=p["m_FileID"], m_PathID=p["m_PathID"], assetsfile=f).read(), f"map_{name}")
    powers = {}
    scene = next(iter(UnityPy.load(str(data / "level1")).files.values()))
    for o in scene.objects.values():
        if o.type.name != "MonoBehaviour" or powers:
            continue
        try:
            if o.read(check_read=False).m_Script.read().m_ClassName != "AlertBar":
                continue
        except Exception:  # noqa: BLE001 - a script of some library
            continue
        for p in o.read_typetree(gen.get_nodes_up("Assembly-CSharp", "AlertBar"))["powerupColors"]:
            name, key = POWERS[p["powerupType"]]
            s = PPtr(m_FileID=p["sprite"]["m_FileID"], m_PathID=p["sprite"]["m_PathID"], assetsfile=scene).read()
            powers[name] = {"icon": save(s, f"power_{name}"), "color": [round(p["color"][k], 4) for k in "rgb"], "name": said[f"powerup_{key}"]}
    if missing := [*(["powers"] if len(powers) != len(POWERS) else []), *([] if maps else ["maps"]), *(set(SPRITES) - set(sprites)), *([] if font else ["font"])]:
        raise SystemExit(f"not found in the game: {', '.join(missing)}")
    keep = re.compile(r"matchaward_|title_|character_|alert_|ui_(bot|p|wins?|draw|continue|rematch|quit|.*(wins|draw|player_).*|paused|resume|quit_match|heading_lobby|join|add_bot|back|fight|custom_maps.*|label_victorycondition|powerups|on|off|none|confirm|dlc_title_[bc]|selectedmaps_.*)$")
    text = {k: v for k, v in sorted(said.items()) if keep.match(k) and len(v) < 60}
    index = {"version": 1, "font": "font.dat", "sprites": sprites, "chars": chars, "text": text, "powers": powers, "maps": maps}
    (out / "index.json").write_text(json.dumps(index, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"{len(sprites)} sprites, {len(chars)} characters, {len(powers)} powers, {len(maps)} maps, {len(text)} texts -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
