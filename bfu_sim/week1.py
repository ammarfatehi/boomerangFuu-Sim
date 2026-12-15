"""Week 1 static geometry shared by the environment and bridge."""

from typing import Any


def build_v3_arena(arena: dict[str, Any]) -> dict[str, Any]:
    """Copy only the geometry on the Week 1 allowlist, preserving index order."""
    def shape(src):
        kind = src["type"]
        if kind == "polygon":
            return {"type": kind, "vertices": [{"x": p["x"], "y": p["y"]} for p in src["vertices"]]}
        fields = {"circle": ("radius",), "obb": ("half_w", "half_h", "angle_rad")}[kind]
        return {key: src[key] for key in ("type", "cx", "cy", *fields)}

    out = {
        "solid_walls": [dict(shape(w), is_oob=w.get("is_oob", False)) for w in arena["solid_walls"]],
        "moving_walls": [{"wall_index": w["wall_index"]} for w in arena.get("moving_walls", [])],
    }
    for key in ("floor_shapes", "wet_floor_shapes"):
        out[key] = [shape(s) for s in arena.get(key, [])]
    for key in ("breakable_props", "lethal_hazards", "switches", "teleportals"):
        out[key] = [{"shape": shape(s["shape"])} for s in arena.get(key, [])]
    for source, dest in zip(arena.get("teleportals", []), out["teleportals"], strict=True):
        for field in ("exit_x", "exit_y", "exit_up_x", "exit_up_y", "exit_thickness"):
            dest[field] = source[field]
    return out
