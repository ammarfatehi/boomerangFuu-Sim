#!/usr/bin/env python3
"""Repeatable extractor & replica generator for ALL 79 Boomerang Fu wiki/Unity arenas.

Reads:
  - data/catalog/maps.json (reconciled Fandom wiki + Unity scene catalog)
  - raw_extracted/rip/ExportedProject/Assets/Scenes/Level*.unity
  - data/arenas/{rooms,temple,crate_yard,pinball,toaster}.json (preserved untouched)

Writes:
  - data/arenas/<id>.json (for all 74 additional arenas; 5 ground-truth arenas untouched)
  - data/arenas_manifest.json (complete 79-arena manifest for viewer & server)

All coordinates are normalized to canonical player-diameter units:
  1.0 unit = D = 1.7556 Unity world units (matching scripts/extract/extract_all.py).
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.extract import extract_all as ea  # noqa: E402

MAPS_CATALOG_PATH = ROOT / "data" / "catalog" / "maps.json"
ARENAS_DIR = ROOT / "data" / "arenas"
MANIFEST_PATH = ROOT / "data" / "arenas_manifest.json"
RIP_ASSETS = ea.RIP_ASSETS
D_WORLD_UNITS = 1.7556

# Preserve the 5 Phase-1 ground-truth arenas untouched on disk
EXISTING_GROUND_TRUTH = ("rooms", "temple", "crate_yard", "pinball", "toaster")
EXISTING_SET = set(EXISTING_GROUND_TRUTH)


# =============================================================================
# ENHANCED VISUAL TAG CLASSIFIER (ALL 9 BIOMES + BASE/JUNGLE/CITY DLC)
# =============================================================================


def classify_visual_tag_extended(hierarchy_path: str, touches_edge: bool, arena_id: str) -> str:
    """Classify a Unity collider's Transform hierarchy path into a clean visual object tag.

    Preserves the `perimeter_` prefix when `touches_edge` is True so `sim_core`
    `is_perimeter` / DashThroughWalls invariants remain strictly upheld.
    """
    p = hierarchy_path.lower()

    # 1. Trees & foliage
    if "cherryblossom" in p or "sakura" in p:
        base = "tree_sakura"
    elif "cypress" in p:
        base = "tree_cypress"
    elif "palm" in p:
        base = "tree_palm"
    elif "birchtree" in p and "red" in p:
        base = "tree_autumn"
    elif "birchtree" in p or "birchtrunk" in p:
        base = "tree_birch"
    elif "tree_fluffy_yellow" in p or "yellowtree" in p:
        base = "tree_yellow"
    elif "tree_fluffy_green" in p or "greentree" in p or "tree_lollipop" in p:
        base = "tree_green"
    elif "bamboo" in p:
        base = "bamboo"
    elif "reed" in p:
        base = "reeds"
    elif "shrub" in p or "bush" in p or "hedge" in p or "fern" in p:
        base = "bush"
    # 2. Breakable / decorative props & street furniture
    elif "wood_crate" in p or "/crates/" in p or "crate" in p:
        base = "crate"
    elif "pottery" in p or "grassvase" in p or "vase" in p or "pot_" in p:
        base = "pot"
    elif "bucket" in p:
        base = "bucket"
    elif "barrel" in p:
        base = "barrel"
    elif "stonelantern" in p or "lantern" in p:
        base = "stone_lantern"
    elif "gong" in p:
        base = "gong"
    elif "giantstatue" in p or "plinth_boomerang" in p or "royaltoasterking" in p or "statue" in p:
        base = "statue"
    elif "flag" in p or "poleforbunting" in p or "banner" in p:
        base = "flag_pole"
    elif "aircon" in p or "ac_unit" in p or "vent" in p:
        base = "aircon"
    elif "cart" in p or "stall" in p or "market" in p:
        base = "market_cart"
    elif "umbrella" in p or "parasol" in p or "awning" in p:
        base = "awning"
    elif "planter" in p or "flowerbox" in p or "gardenbedgrass" in p or "gardenbed" in p:
        base = "garden_bed"
    elif "bench" in p or "table" in p:
        base = "bench"
    # 3. Dynamic / mechanical rest-state markers
    elif "tram" in p or "streetcar" in p:
        base = "streetcar"
    elif "bull" in p:
        base = "bull_statue"
    elif "teleportal" in p or "portal" in p:
        base = "teleportal_pillar"
    elif "manhole" in p:
        base = "manhole"
    elif "whisk" in p:
        base = "whisk"
    elif "washer" in p:
        base = "washer"
    elif "roller" in p or "rollingpin" in p:
        base = "roller"
    elif "butter" in p or "crusher" in p:
        base = "crusher"
    elif "cog" in p or "gear" in p:
        base = "cog"
    elif "switch" in p:
        base = "switch_wall"
    elif "movingobstacle" in p or "moving_obstacle" in p:
        base = "moving_wall"
    # 4. City / Street Food architecture
    elif "parapet" in p or "balcony" in p or "railing" in p:
        base = "parapet"
    elif "rooftop" in p or "chimney" in p or "skylight" in p:
        base = "rooftop_wall"
    elif "city_" in p or "building_" in p or "brick" in p or "chateau" in p or "castle" in p or "aquaduct" in p:
        base = "city_wall"
    elif "woodfence" in p or "fence" in p or "dock" in p or "pier" in p or "bridge" in p:
        base = "wood_fence"
    # 5. Architectural stone walls, pillars, jungle ruins
    elif "royaltempletower" in p or "pillar" in p or "column" in p or "totem" in p:
        base = "stone_pillar"
    elif "jungle_ruin" in p or "ruin" in p or "temple" in p or "shrine" in p:
        base = "stone_wall"
    elif (
        "cracked_stonewall" in p
        or "royaltemplewall" in p
        or "royaltemplegate" in p
        or "royaltempleshade" in p
        or "royaltemplegardenbedpiece" in p
        or "terraincolliders/wall" in p
        or "wallcollider" in p
    ):
        base = "stone_wall"
    # 6. Cliffs, plateaus, pinball bumpers & rock mesas
    elif "cliff_autumn" in p or "mountains_wall" in p or "jungle_cliff" in p:
        base = "cliff_rim" if touches_edge else "rock_mesa"
    elif "mountain_plateau" in p:
        base = "cliff_rim" if touches_edge else ("bumper" if arena_id == "pinball" else "rock_mesa")
    elif "mountain_cliff_03" in p and arena_id == "pinball":
        base = "cliff_rim" if touches_edge else "bumper"
    elif "mountain_cliff" in p or "cliff" in p:
        base = "cliff_rim" if touches_edge else "rock_mesa"
    elif "village_rock" in p or "rock_slab" in p or "customrock" in p or "rock" in p or "boulder" in p:
        base = "rock_mesa"
    else:
        leaf = ea.sanitize_tag(hierarchy_path.split("/")[-1])
        # Map generic Unity collider names to clean visual categories
        if leaf in ("obstacle", "obstaclecollider", "collider", "cube", "box", "wall", "collision", "wall_left", "wall_right", "wall_top", "wall_bottom"):
            if arena_id.startswith("city_") or arena_id in ("manhole_circle", "rooftop_aircon", "rooftop_manholes", "rooftop_water", "wide_canal"):
                base = "city_wall"
            else:
                base = "stone_wall"
        else:
            base = leaf

    return f"perimeter_{base}" if touches_edge else base


# =============================================================================
# HOLE-SPLITTING HAZARD POLYGON EXTRACTION (FIXES ISLAND / ROOFTOP RINGS)
# =============================================================================


def _trace_loops(
    comp: np.ndarray,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    step: float,
) -> list[tuple[list[tuple[int, int]], list[tuple[float, float]]]]:
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    rs, cs = np.where(comp)
    for r, c in zip(rs.tolist(), cs.tolist()):
        u, v = c - 1, r - 1
        if not comp[r - 1, c]:
            adj.setdefault((u, v), []).append((u + 1, v))
        if not comp[r, c + 1]:
            adj.setdefault((u + 1, v), []).append((u + 1, v + 1))
        if not comp[r + 1, c]:
            adj.setdefault((u + 1, v + 1), []).append((u, v + 1))
        if not comp[r, c - 1]:
            adj.setdefault((u, v + 1), []).append((u, v))

    used: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    loops: list[tuple[list[tuple[int, int]], list[tuple[float, float]]]] = []
    for start, nbrs in adj.items():
        for nxt in nbrs:
            if (start, nxt) in used:
                continue
            loop = [start]
            cur, prev = nxt, start
            used.add((prev, cur))
            while cur != start:
                loop.append(cur)
                cands = [n for n in adj.get(cur, []) if (cur, n) not in used]
                if not cands:
                    break
                if len(cands) == 1:
                    chosen = cands[0]
                else:
                    dx, dy = cur[0] - prev[0], cur[1] - prev[1]
                    pref = [(dy, -dx), (dx, dy), (-dy, dx)]
                    chosen = min(
                        cands,
                        key=lambda n: pref.index((n[0] - cur[0], n[1] - cur[1]))
                        if (n[0] - cur[0], n[1] - cur[1]) in pref
                        else 99,
                    )
                used.add((cur, chosen))
                prev, cur = cur, chosen
            wloop = [
                (
                    max(min_x, min(max_x, min_x + u * step)),
                    max(min_y, min(max_y, min_y + v * step)),
                )
                for u, v in loop
            ]
            loops.append((loop, wloop))
    return loops


def _connected_components_mask(padded: np.ndarray, step: float) -> list[np.ndarray]:
    ny, nx = padded.shape[0] - 2, padded.shape[1] - 2
    visited = np.zeros_like(padded, dtype=bool)
    comps: list[np.ndarray] = []
    for r in range(1, ny + 1):
        for c in range(1, nx + 1):
            if padded[r, c] and not visited[r, c]:
                comp = np.zeros_like(padded, dtype=bool)
                q = deque([(r, c)])
                visited[r, c] = True
                comp[r, c] = True
                count = 0
                while q:
                    cr, cc = q.popleft()
                    count += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if padded[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            comp[nr, nc] = True
                            q.append((nr, nc))
                if count * step * step >= 0.4:
                    comps.append(comp)
    return comps


def extract_hazard_polygons_clean(
    bounds: dict[str, float],
    floor_shapes: list[dict[str, Any]],
    hazard_kind: str,
    step: float = 0.12,
) -> list[dict[str, Any]]:
    """Extract simple, hole-free hazard polygons for regions inside bounds NOT covered by any floor collider.

    When water/cliff surrounds an island or rooftop (creating a hollow ring), recursively
    splits the binary component across the hole centroid until every piece is a simple polygon.
    """
    min_x, max_x = bounds["min_x"], bounds["max_x"]
    min_y, max_y = bounds["min_y"], bounds["max_y"]

    xs = np.arange(min_x + step * 0.5, max_x, step)
    ys = np.arange(min_y + step * 0.5, max_y, step)
    gx, gy = np.meshgrid(xs, ys)

    on_floor = np.zeros(gx.shape, dtype=bool)
    for fsh in floor_shapes:
        on_floor |= ea.mask_from_shape_np(gx, gy, fsh)

    hazard = ~on_floor
    if not np.any(hazard):
        return []

    ny, nx = hazard.shape
    padded = np.zeros((ny + 2, nx + 2), dtype=bool)
    padded[1:-1, 1:-1] = hazard

    queue = deque(_connected_components_mask(padded, step))
    simple_loops: list[list[tuple[float, float]]] = []
    guard = 0
    while queue and guard < 240:
        guard += 1
        comp = queue.popleft()
        loops = _trace_loops(comp, min_x, max_x, min_y, max_y, step)
        if not loops:
            continue
        big_loops = [(gl, wl) for gl, wl in loops if abs(ea.poly_area(wl)) >= 0.25]
        if len(big_loops) <= 1:
            outer = max(loops, key=lambda pair: abs(ea.poly_area(pair[1])))[1]
            simple_loops.append(outer)
        else:
            big_loops.sort(key=lambda pair: abs(ea.poly_area(pair[1])), reverse=True)
            hole_gl = big_loops[1][0]
            us = [p[0] for p in hole_gl]
            vs = [p[1] for p in hole_gl]
            du = max(us) - min(us)
            dv = max(vs) - min(vs)
            if du >= dv:
                cut_c = int(round(0.5 * (min(us) + max(us)))) + 1
                m1 = comp.copy()
                m1[:, cut_c:] = False
                m2 = comp.copy()
                m2[:, :cut_c] = False
            else:
                cut_r = int(round(0.5 * (min(vs) + max(vs)))) + 1
                m1 = comp.copy()
                m1[cut_r:, :] = False
                m2 = comp.copy()
                m2[:cut_r, :] = False
            for sub in (m1, m2):
                for sc in _connected_components_mask(sub, step):
                    queue.append(sc)

    hazards_out: list[dict[str, Any]] = []
    for idx, outer in enumerate(simple_loops):
        simp = ea.rdp_closed(outer, eps=step * 1.45)
        if ea.poly_area(simp) < 0:
            simp = list(reversed(simp))
        if len(simp) >= 3 and abs(ea.poly_area(simp)) >= 0.4:
            xs_s = [p[0] for p in simp]
            ys_s = [p[1] for p in simp]
            rect_area = (max(xs_s) - min(xs_s)) * (max(ys_s) - min(ys_s))
            if len(simp) == 4 and abs(abs(ea.poly_area(simp)) - rect_area) / max(rect_area, 1e-6) < 0.02:
                shape_obj: dict[str, Any] = {
                    "type": "obb",
                    "cx": ea.r4(0.5 * (min(xs_s) + max(xs_s))),
                    "cy": ea.r4(0.5 * (min(ys_s) + max(ys_s))),
                    "half_w": ea.r4(0.5 * (max(xs_s) - min(xs_s))),
                    "half_h": ea.r4(0.5 * (max(ys_s) - min(ys_s))),
                    "angle_rad": 0.0,
                    "tag": f"{hazard_kind}_{idx + 1}",
                }
            else:
                shape_obj = {
                    "type": "polygon",
                    "vertices": [{"x": ea.r4(px), "y": ea.r4(py)} for px, py in simp],
                    "tag": f"{hazard_kind}_{idx + 1}",
                }
            hazards_out.append(
                {
                    "kind": hazard_kind,
                    "shape": shape_obj,
                    "kills_player": True,
                    "blocks_boomerang": False,
                }
            )
    return hazards_out


# =============================================================================
# SPAWN SAFETY & MULTI-PATH SCENE EXTRACTOR
# =============================================================================


def _is_spawn_valid(
    px: float,
    py: float,
    bounds: dict[str, float],
    floor_shapes: list[dict[str, Any]],
    solid_walls: list[dict[str, Any]],
    lethal_hazards: list[dict[str, Any]],
    other_spawns: list[dict[str, float]],
    wall_clear: float = 0.54,
    hazard_clear: float = 0.22,
    spawn_sep: float = 1.4,
) -> bool:
    if not (bounds["min_x"] + 0.55 <= px <= bounds["max_x"] - 0.55):
        return False
    if not (bounds["min_y"] + 0.55 <= py <= bounds["max_y"] - 0.55):
        return False
    if floor_shapes and not any(ea.point_in_shape_scalar(px, py, fsh, inflate=0.0) for fsh in floor_shapes):
        return False
    if any(ea.point_in_shape_scalar(px, py, w, inflate=wall_clear) for w in solid_walls):
        return False
    if any(ea.point_in_shape_scalar(px, py, h["shape"], inflate=hazard_clear) for h in lethal_hazards):
        return False
    for osp in other_spawns:
        if math.hypot(px - osp["x"], py - osp["y"]) < spawn_sep:
            return False
    return True


def _nudge_spawn_to_safety(
    orig_x: float,
    orig_y: float,
    bounds: dict[str, float],
    floor_shapes: list[dict[str, Any]],
    solid_walls: list[dict[str, Any]],
    lethal_hazards: list[dict[str, Any]],
    other_spawns: list[dict[str, float]],
) -> tuple[float, float]:
    """Find the closest valid walkable floor position to (orig_x, orig_y)."""
    for wall_clear, haz_clear in ((0.54, 0.22), (0.52, 0.12), (0.505, 0.05)):
        for radius in np.linspace(0.15, 6.0, 40):
            for k in range(24):
                ang = (2.0 * math.pi * k) / 24.0
                cx = orig_x + float(radius) * math.cos(ang)
                cy = orig_y + float(radius) * math.sin(ang)
                if _is_spawn_valid(
                    cx, cy, bounds, floor_shapes, solid_walls, lethal_hazards, other_spawns,
                    wall_clear=wall_clear, hazard_clear=haz_clear,
                ):
                    return (ea.r4(cx), ea.r4(cy))
    # Fallback: grid scan across the whole arena for closest valid point
    gx_vals = np.linspace(bounds["min_x"] + 0.7, bounds["max_x"] - 0.7, 35)
    gy_vals = np.linspace(bounds["min_y"] + 0.7, bounds["max_y"] - 0.7, 35)
    best: tuple[float, float] | None = None
    best_d = 1e9
    for gy in gy_vals:
        for gx in gx_vals:
            fx, fy = float(gx), float(gy)
            if _is_spawn_valid(fx, fy, bounds, floor_shapes, solid_walls, lethal_hazards, other_spawns, 0.51, 0.05):
                d = math.hypot(fx - orig_x, fy - orig_y)
                if d < best_d:
                    best_d = d
                    best = (ea.r4(fx), ea.r4(fy))
    if best is None:
        raise RuntimeError(f"Could not find any safe spawn position near ({orig_x}, {orig_y})")
    return best


def _synthesize_balanced_spawns(
    bounds: dict[str, float],
    floor_shapes: list[dict[str, Any]],
    solid_walls: list[dict[str, Any]],
    lethal_hazards: list[dict[str, Any]],
    breakable_props: list[dict[str, Any]],
    count: int = 6,
) -> list[dict[str, float]]:
    """Sample `count` well-separated walkable floor spawns (used for LevelTutorial)."""
    gx_vals = np.linspace(bounds["min_x"] + 1.2, bounds["max_x"] - 1.2, 31)
    gy_vals = np.linspace(bounds["min_y"] + 1.2, bounds["max_y"] - 1.2, 25)
    cands: list[tuple[float, float]] = []
    for py in gy_vals:
        for px in gx_vals:
            fpx, fpy = float(px), float(py)
            if not _is_spawn_valid(fpx, fpy, bounds, floor_shapes, solid_walls, lethal_hazards, [], 0.65, 0.35):
                continue
            if any(ea.point_in_shape_scalar(fpx, fpy, bp["shape"], inflate=0.65) for bp in breakable_props):
                continue
            cands.append((fpx, fpy))
    if len(cands) < count:
        # Relax slightly
        for py in gy_vals:
            for px in gx_vals:
                fpx, fpy = float(px), float(py)
                if _is_spawn_valid(fpx, fpy, bounds, floor_shapes, solid_walls, lethal_hazards, [], 0.52, 0.15):
                    cands.append((fpx, fpy))
    # Greedy farthest-point starting from outermost-left candidate for symmetric ring spread
    first = min(cands, key=lambda p: (p[0], abs(p[1])))
    chosen = [first]
    while len(chosen) < count:
        best_pt = max(cands, key=lambda c: min(math.hypot(c[0] - ch[0], c[1] - ch[1]) for ch in chosen))
        chosen.append(best_pt)
    return [{"x": ea.r4(x), "y": ea.r4(y)} for x, y in chosen]


def extract_any_unity_arena(
    arena_id: str,
    arena_name: str,
    source_scene: str,
    D: float,
    guid_to_script: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract normalized static/rest-state arena geometry from ANY Boomerang Fu Unity scene."""
    scene_file = RIP_ASSETS / "Scenes" / Path(source_scene).name
    txt = scene_file.read_text(errors="ignore")
    docs = txt.split("--- !u!")

    gos: dict[str, dict[str, Any]] = {}
    tfs: dict[str, dict[str, Any]] = {}
    cols: list[dict[str, Any]] = []
    sc_by_go: dict[str, set[str]] = {}
    lvl: dict[str, Any] = {
        "spawns": [],
        "hide_roots": set(),
        "box_fid": None,
        "is_cloud": False,
        "is_falling": False,
    }

    for d in docs[1:]:
        hdr = d.splitlines()[0]
        parts = hdr.split("&")
        if len(parts) < 2:
            continue
        cid, fid = parts[0].strip(), parts[1].split()[0]
        if cid == "1":
            nm = re.search(r"m_Name:\s*(.*)", d)
            ly = re.search(r"m_Layer:\s*(\d+)", d)
            ac = re.search(r"m_IsActive:\s*(\d+)", d)
            tg = re.search(r"m_TagString:\s*(.*)", d)
            gos[fid] = {
                "name": nm.group(1).strip() if nm else "",
                "layer": int(ly.group(1)) if ly else 0,
                "active": (ac.group(1) == "1") if ac else True,
                "tag": tg.group(1).strip() if tg else "Untagged",
            }
        elif cid == "4":
            pos = re.search(r"m_LocalPosition:\s*\{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^}]+)\}", d)
            rot = re.search(r"m_LocalRotation:\s*\{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^,]+),\s*w:\s*([^}]+)\}", d)
            sc = re.search(r"m_LocalScale:\s*\{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^}]+)\}", d)
            go = re.search(r"m_GameObject:\s*\{fileID:\s*(\d+)\}", d)
            fa = re.search(r"m_Father:\s*\{fileID:\s*(\d+)\}", d)
            if pos and rot and sc and go and fa:
                tfs[fid] = {
                    "go": go.group(1),
                    "father": fa.group(1),
                    "pos": tuple(float(pos.group(i)) for i in (1, 2, 3)),
                    "rot": tuple(float(rot.group(i)) for i in (1, 2, 3, 4)),
                    "scale": tuple(float(sc.group(i)) for i in (1, 2, 3)),
                }
        elif cid == "114":
            gm = re.search(r"m_GameObject:\s*\{fileID:\s*(\d+)\}", d)
            sm = re.search(r"m_Script:\s*\{fileID:\s*\d+,\s*guid:\s*([0-9a-f]+)", d)
            if gm and sm and sm.group(1) in guid_to_script:
                sn = guid_to_script[sm.group(1)]
                sc_by_go.setdefault(gm.group(1), set()).add(sn)
                if sn in ("Level", "LevelTutorial"):
                    bm = re.search(r"box:\s*\{fileID:\s*(\d+)\}", d)
                    if bm:
                        lvl["box_fid"] = bm.group(1)
                    cm = re.search(r"isCloudLevel:\s*(\d+)", d)
                    if cm:
                        lvl["is_cloud"] = cm.group(1) == "1"
                    fm = re.search(r"isFallingApart:\s*(\d+)", d)
                    if fm:
                        lvl["is_falling"] = fm.group(1) == "1"
                    spm = re.search(r"playerSpawnPoints:\n((?:\s+- \{fileID:[^\n]+\n)+)", d)
                    if spm:
                        lvl["spawns"] = re.findall(r"fileID:\s*(\d+)", spm.group(1))
                    hrm = re.search(r"hideAndSeekPropRoots:\n((?:\s+- \{fileID:[^\n]+\n)+)", d)
                    if hrm:
                        lvl["hide_roots"] = set(re.findall(r"fileID:\s*(\d+)", hrm.group(1)))
        elif cid in ("58", "60", "61"):
            gm = re.search(r"m_GameObject:\s*\{fileID:\s*(\d+)\}", d)
            en = re.search(r"m_Enabled:\s*(\d+)", d)
            if not gm or (en and en.group(1) == "0"):
                continue
            off = re.search(r"m_Offset:\s*\{x:\s*([^,]+),\s*y:\s*([^}]+)\}", d)
            offset = (float(off.group(1)), float(off.group(2))) if off else (0.0, 0.0)
            if cid == "58":
                rm = re.search(r"m_Radius:\s*([^\s]+)", d)
                if rm:
                    cols.append({"fid": fid, "cls": cid, "go": gm.group(1), "offset": offset, "r": float(rm.group(1))})
            elif cid == "61":
                sz = re.search(r"m_Size:\s*\{x:\s*([^,]+),\s*y:\s*([^}]+)\}", d)
                if sz:
                    cols.append(
                        {
                            "fid": fid,
                            "cls": cid,
                            "go": gm.group(1),
                            "offset": offset,
                            "sz": (float(sz.group(1)), float(sz.group(2))),
                        }
                    )
            elif cid == "60":
                if "m_Paths:" not in d:
                    continue
                pblock = d.split("m_Paths:")[1]
                # Stop before next sibling YAML property
                pblock = re.split(r"\n\s{2}[a-zA-Z_]+:", pblock, maxsplit=1)[0]
                # Split into individual sub-paths cleanly
                raw_paths = re.split(r"\n\s{4}-\s", "\n" + pblock)
                sub_paths: list[list[tuple[float, float]]] = []
                for rp in raw_paths:
                    pts = [
                        (float(m.group(1)), float(m.group(2)))
                        for m in re.finditer(r"\{x:\s*([^,]+),\s*y:\s*([^}]+)\}", rp)
                    ]
                    if len(pts) >= 3:
                        sub_paths.append(pts)
                for sp_idx, pts in enumerate(sub_paths):
                    cols.append(
                        {
                            "fid": f"{fid}_{sp_idx}" if sp_idx else fid,
                            "cls": cid,
                            "go": gm.group(1),
                            "offset": offset,
                            "pts": pts,
                        }
                    )

    go2tf = {t["go"]: fid for fid, t in tfs.items()}

    def is_active_in_dm(gfid: str) -> bool:
        tid = go2tf.get(gfid)
        while tid and tid != "0" and tid in tfs:
            g = tfs[tid]["go"]
            if g in lvl["hide_roots"] or not gos.get(g, {}).get("active", True):
                return False
            tid = tfs[tid]["father"]
        return True

    def has_script_in_lineage(gfid: str, script_name: str, max_depth: int = 2) -> bool:
        tid = go2tf.get(gfid)
        depth = 0
        while tid and tid != "0" and tid in tfs and depth < max_depth:
            g = tfs[tid]["go"]
            if script_name in sc_by_go.get(g, set()):
                return True
            tid = tfs[tid]["father"]
            depth += 1
        return False

    def world_mat(tid: str) -> tuple[float, float, float, float, float, float]:
        chain = []
        cur = tid
        while cur and cur != "0" and cur in tfs:
            chain.append(tfs[cur])
            cur = tfs[cur]["father"]
        M = np.eye(4, dtype=np.float64)
        for t in reversed(chain):
            R = ea.quat_to_mat3(t["rot"])
            S = np.diag(t["scale"])
            L = np.eye(4, dtype=np.float64)
            L[:3, :3] = R @ S
            L[:3, 3] = t["pos"]
            M = M @ L
        return (
            float(M[0, 0]),
            float(M[0, 1]),
            float(M[0, 3]),
            float(M[1, 0]),
            float(M[1, 1]),
            float(M[1, 3]),
        )

    box_col = next(c for c in cols if c["fid"] == lvl["box_fid"])
    bm = world_mat(go2tf[box_col["go"]])
    b_ox, b_oy = box_col["offset"]
    bcx = bm[0] * b_ox + bm[1] * b_oy + bm[2]
    bcy = bm[3] * b_ox + bm[4] * b_oy + bm[5]
    bsx = math.hypot(bm[0], bm[3])
    bsy = math.hypot(bm[1], bm[4])
    box_ang = math.atan2(bm[3], bm[0])
    box_rot_deg = ea.r4(math.degrees(box_ang))
    if box_rot_deg == -180.0:
        box_rot_deg = 180.0
    box_hw_pd = (box_col["sz"][0] * bsx * 0.5) / D
    box_hh_pd = (box_col["sz"][1] * bsy * 0.5) / D

    cos_inv = math.cos(-box_ang)
    sin_inv = math.sin(-box_ang)

    def to_arena_pt(wx: float, wy: float) -> tuple[float, float]:
        dx, dy = wx - bcx, wy - bcy
        rx = dx * cos_inv - dy * sin_inv
        ry = dx * sin_inv + dy * cos_inv
        return (rx / D, ry / D)

    def wrap_pi(a: float) -> float:
        while a > math.pi:
            a -= 2.0 * math.pi
        while a <= -math.pi:
            a += 2.0 * math.pi
        return a

    def col_to_shape(col: dict[str, Any], tag: str | None = None) -> dict[str, Any] | None:
        m = world_mat(go2tf[col["go"]])
        a, b, tx, cc, dd, ty = m
        ox, oy = col["offset"]
        if col["cls"] == "61":
            sx = math.hypot(a, cc)
            sy = math.hypot(b, dd)
            if sx < 1e-4 or sy < 1e-4:
                return None
            ortho = abs(a * b + cc * dd) <= 1e-4 * sx * sy
            if ortho:
                wcx = a * ox + b * oy + tx
                wcy = cc * ox + dd * oy + ty
                cx, cy = to_arena_pt(wcx, wcy)
                hw = (col["sz"][0] * sx * 0.5) / D
                hh = (col["sz"][1] * sy * 0.5) / D
                if hw < 1e-4 or hh < 1e-4:
                    return None
                ang = wrap_pi(math.atan2(cc, a) - box_ang)
                sh: dict[str, Any] = {
                    "type": "obb",
                    "cx": ea.r4(cx),
                    "cy": ea.r4(cy),
                    "half_w": ea.r4(hw),
                    "half_h": ea.r4(hh),
                    "angle_rad": ea.r4(ang),
                }
            else:
                hw_l = col["sz"][0] * 0.5
                hh_l = col["sz"][1] * 0.5
                local_corners = [
                    (-hw_l + ox, -hh_l + oy),
                    (hw_l + ox, -hh_l + oy),
                    (hw_l + ox, hh_l + oy),
                    (-hw_l + ox, hh_l + oy),
                ]
                wpts = [
                    to_arena_pt(a * px + b * py + tx, cc * px + dd * py + ty)
                    for px, py in local_corners
                ]
                if abs(ea.poly_area(wpts)) < 1e-4:
                    return None
                if ea.poly_area(wpts) < 0:
                    wpts.reverse()
                sh = {"type": "polygon", "vertices": [{"x": ea.r4(px), "y": ea.r4(py)} for px, py in wpts]}
            if tag:
                sh["tag"] = tag
            return sh
        if col["cls"] == "58":
            wcx = a * ox + b * oy + tx
            wcy = cc * ox + dd * oy + ty
            cx, cy = to_arena_pt(wcx, wcy)
            sx = math.hypot(a, cc)
            sy = math.hypot(b, dd)
            rad = (col["r"] * max(sx, sy)) / D
            if rad < 1e-4:
                return None
            sh = {"type": "circle", "cx": ea.r4(cx), "cy": ea.r4(cy), "radius": ea.r4(rad)}
            if tag:
                sh["tag"] = tag
            return sh
        if col["cls"] == "60":
            wpts = [
                to_arena_pt(a * (px + ox) + b * (py + oy) + tx, cc * (px + ox) + dd * (py + oy) + ty)
                for px, py in col["pts"]
            ]
            if len(wpts) < 3 or abs(ea.poly_area(wpts)) < 1e-4:
                return None
            if ea.poly_area(wpts) < 0:
                wpts.reverse()
            sh = {"type": "polygon", "vertices": [{"x": ea.r4(px), "y": ea.r4(py)} for px, py in wpts]}
            if tag:
                sh["tag"] = tag
            return sh
        return None

    bounds = {
        "min_x": ea.r4(-box_hw_pd),
        "max_x": ea.r4(box_hw_pd),
        "min_y": ea.r4(-box_hh_pd),
        "max_y": ea.r4(box_hh_pd),
    }
    bounds_box = (bounds["min_x"], bounds["min_y"], bounds["max_x"], bounds["max_y"])
    keep_box = (bounds["min_x"] - 0.2, bounds["min_y"] - 0.2, bounds["max_x"] + 0.2, bounds["max_y"] + 0.2)

    floor_shapes: list[dict[str, Any]] = []
    wet_floor_shapes: list[dict[str, Any]] = []
    solid_walls: list[dict[str, Any]] = []
    breakable_props: list[dict[str, Any]] = []
    seen_wall_idx: dict[tuple, int] = {}
    prop_idx = 0

    def hierarchy_path(gfid: str) -> str:
        parts: list[str] = []
        tid = go2tf.get(gfid)
        while tid and tid != "0" and tid in tfs:
            g_node = gos.get(tfs[tid]["go"], {})
            parts.append(g_node.get("name", ""))
            tid = tfs[tid]["father"]
        return "/".join(reversed(parts))

    for c in cols:
        if c["fid"] == lvl["box_fid"] or not is_active_in_dm(c["go"]):
            continue
        g = gos[c["go"]]
        ly = g["layer"]
        hpath = hierarchy_path(c["go"])
        is_interactive = g["tag"] == "InteractiveObstacle"
        is_oob = g["tag"] == "OOB"
        if ly in (16, 30):
            # Layer 16 = Floor, Layer 30 = MovingFloor (rest-state platform geometry)
            sh = col_to_shape(c)
            if sh:
                if ly == 30:
                    sh["tag"] = "moving_platform"
                floor_shapes.append(sh)
        elif ly == 26:
            sh = col_to_shape(c)
            if sh:
                wet_floor_shapes.append(sh)
        elif ly == 8:
            if has_script_in_lineage(c["go"], "DestructableObstacle", max_depth=2):
                sh = col_to_shape(c)
                if not sh or not ea.bbox_intersects(ea.shape_bbox(sh), bounds_box):
                    continue
                sh["is_interactive"] = is_interactive
                sh["is_oob"] = is_oob
                prop_idx += 1
                hlow = hpath.lower()
                if "crate" in hlow:
                    kind = "crate"
                elif "pottery" in hlow or "vase" in hlow or "pot_" in hlow:
                    kind = "pot"
                elif "bucket" in hlow:
                    kind = "bucket"
                elif "barrel" in hlow:
                    kind = "barrel"
                elif "cafe_chair" in hlow or "chair" in hlow:
                    kind = "cafe_chair"
                else:
                    kind = re.sub(r"_\d+$", "", ea.sanitize_tag(g["name"])) or "crate"
                sh["tag"] = kind
                breakable_props.append(
                    {
                        "id": f"{arena_id}_prop_{prop_idx:02d}",
                        "kind": kind,
                        "shape": sh,
                        "blocks_movement": True,
                        "blocks_boomerang": True,
                        "breaks_on": ["slash", "boomerang"],
                    }
                )
            else:
                sh = col_to_shape(c)
                if not sh or not ea.bbox_intersects(ea.shape_bbox(sh), keep_box):
                    continue
                bb = ea.shape_bbox(sh)
                touches_edge = (
                    bb[0] <= bounds["min_x"] + 0.15
                    or bb[2] >= bounds["max_x"] - 0.15
                    or bb[1] <= bounds["min_y"] + 0.15
                    or bb[3] >= bounds["max_y"] - 0.15
                )
                sh["tag"] = classify_visual_tag_extended(hpath, touches_edge, arena_id)
                sh["is_interactive"] = is_interactive
                sh["is_oob"] = is_oob
                if sh["type"] == "polygon":
                    verts = sh["vertices"]
                    mcx = sum(v["x"] for v in verts) / len(verts)
                    mcy = sum(v["y"] for v in verts) / len(verts)
                    sig = (
                        "polygon",
                        round(mcx, 2),
                        round(mcy, 2),
                        len(verts),
                        round(verts[0]["x"], 2),
                        round(verts[0]["y"], 2),
                    )
                else:
                    sig = (
                        sh["type"],
                        round(sh.get("cx", 0.0), 2),
                        round(sh.get("cy", 0.0), 2),
                        round(sh.get("half_w", sh.get("radius", 0.0)), 2),
                        round(sh.get("half_h", 0.0), 2),
                        round(sh.get("angle_rad", 0.0), 2),
                    )
                if sig not in seen_wall_idx:
                    seen_wall_idx[sig] = len(solid_walls)
                    solid_walls.append(sh)
                else:
                    existing = solid_walls[seen_wall_idx[sig]]
                    existing["is_interactive"] = bool(existing.get("is_interactive")) or is_interactive
                    existing["is_oob"] = bool(existing.get("is_oob")) or is_oob

    # Extract clean hole-free lethal hazards as complement of Floor colliders inside bounds
    hazard_kind = "cliff" if lvl["is_cloud"] else "water"
    lethal_hazards = extract_hazard_polygons_clean(bounds, floor_shapes, hazard_kind)

    # Extract & verify player spawn points
    raw_spawns: list[tuple[float, float]] = []
    for stid in lvl["spawns"]:
        if stid in tfs:
            m = world_mat(stid)
            sx, sy = to_arena_pt(m[2], m[5])
            raw_spawns.append((ea.r4(sx), ea.r4(sy)))

    nudged_count = 0
    player_spawns: list[dict[str, float]] = []
    if len(raw_spawns) >= 6:
        for sx, sy in raw_spawns:
            if _is_spawn_valid(sx, sy, bounds, floor_shapes, solid_walls, lethal_hazards, player_spawns):
                player_spawns.append({"x": sx, "y": sy})
            else:
                nx, ny = _nudge_spawn_to_safety(
                    sx, sy, bounds, floor_shapes, solid_walls, lethal_hazards, player_spawns
                )
                player_spawns.append({"x": nx, "y": ny})
                nudged_count += 1
    else:
        # e.g. LevelTutorial has 0 playerSpawnPoints -> synthesize 6 balanced spawns on walkable floor
        player_spawns = _synthesize_balanced_spawns(
            bounds, floor_shapes, solid_walls, lethal_hazards, breakable_props, count=6
        )
        nudged_count = len(player_spawns)

    # Deterministically sample 4-8 clean powerup spawn points on walkable floor
    powerup_spawns: list[dict[str, float]] = []
    for clearance_pd, min_sep in ((3.0 / D, 4.0), (1.15, 3.0), (0.75, 2.2), (0.55, 1.5)):
        candidates: list[tuple[float, float]] = []
        gx_vals = np.linspace(bounds["min_x"] + max(0.65, clearance_pd), bounds["max_x"] - max(0.65, clearance_pd), 25)
        gy_vals = np.linspace(bounds["min_y"] + max(0.65, clearance_pd), bounds["max_y"] - max(0.65, clearance_pd), 21)
        for py in gy_vals:
            for px in gx_vals:
                fpx, fpy = float(px), float(py)
                if floor_shapes and not any(ea.point_in_shape_scalar(fpx, fpy, fsh, inflate=0.0) for fsh in floor_shapes):
                    continue
                if any(ea.point_in_shape_scalar(fpx, fpy, w, inflate=clearance_pd) for w in solid_walls):
                    continue
                if any(ea.point_in_shape_scalar(fpx, fpy, h["shape"], inflate=min(clearance_pd, 0.8)) for h in lethal_hazards):
                    continue
                if any(ea.point_in_shape_scalar(fpx, fpy, bp["shape"], inflate=0.9) for bp in breakable_props):
                    continue
                candidates.append((fpx, fpy))
        if candidates:
            first = min(candidates, key=lambda p: p[0] * p[0] + p[1] * p[1])
            chosen = [first]
            while len(chosen) < 8:
                best_pt = None
                best_d = -1.0
                for c in candidates:
                    md = min(math.hypot(c[0] - ch[0], c[1] - ch[1]) for ch in chosen)
                    sp_d = min(math.hypot(c[0] - sp["x"], c[1] - sp["y"]) for sp in player_spawns)
                    score = min(md, sp_d * 1.25)
                    if md >= min_sep and score > best_d:
                        best_d = score
                        best_pt = c
                if best_pt is None:
                    break
                chosen.append(best_pt)
            powerup_spawns = [{"x": ea.r4(x), "y": ea.r4(y)} for x, y in chosen]
            if len(powerup_spawns) >= 3:
                break

    if not powerup_spawns:
        # Ultimate fallback: midpoint of first spawn
        powerup_spawns = [{"x": player_spawns[0]["x"], "y": player_spawns[0]["y"]}]

    arena_doc: dict[str, Any] = {
        "id": arena_id,
        "name": arena_name,
        "source_scene": source_scene,
        "box_center_wu": [ea.r4(bcx), ea.r4(bcy)],
        "box_rot_deg": box_rot_deg,
        "bounds": bounds,
        "solid_walls": solid_walls,
        "breakable_props": breakable_props,
        "lethal_hazards": lethal_hazards,
        "floor_shapes": floor_shapes,
        "wet_floor_shapes": wet_floor_shapes,
        "player_spawns": player_spawns,
        "powerup_spawns": powerup_spawns,
    }
    stats = {
        "size_pd": f"{bounds['max_x'] - bounds['min_x']:.1f}x{bounds['max_y'] - bounds['min_y']:.1f}",
        "walls": len(solid_walls),
        "props": len(breakable_props),
        "floors": len(floor_shapes),
        "wet": len(wet_floor_shapes),
        "hazards": len(lethal_hazards),
        "spawns": len(player_spawns),
        "nudged": nudged_count,
        "pwr": len(powerup_spawns),
    }
    return arena_doc, stats


def _dlc_sort_key(m: dict[str, Any]) -> tuple[int, int, str]:
    aid = m["id"]
    if aid in EXISTING_SET:
        return (0, EXISTING_GROUND_TRUTH.index(aid), aid)
    dlc = (m.get("dlc") or "base").lower()
    if dlc == "base":
        return (1, 0, aid)
    if "dessert" in dlc:
        return (2, 0, aid)
    return (3, 0, aid)


def main() -> int:
    if not MAPS_CATALOG_PATH.exists():
        print(f"ERROR: Missing {MAPS_CATALOG_PATH}", file=sys.stderr)
        return 1

    catalog = json.loads(MAPS_CATALOG_PATH.read_text(encoding="utf-8"))
    maps_list: list[dict[str, Any]] = catalog["maps"]
    guid_to_script = ea.load_script_guid_map(RIP_ASSETS)
    ARENAS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []
    extracted_new = 0
    preserved_existing = 0
    total_nudged = 0

    for m in sorted(maps_list, key=_dlc_sort_key):
        aid = m["id"]
        name = m["name"]
        wiki_name = m.get("wikiName") or name
        viewer_biome = m.get("viewerBiome") or m.get("biome") or "meadow"
        raw_scene_rel = m.get("rawExtractedScene") or ""
        scene_name = Path(raw_scene_rel).name if raw_scene_rel else ""
        source_scene = f"Assets/Scenes/{scene_name}" if scene_name else f"Replica/{aid}"
        out_path = ARENAS_DIR / f"{aid}.json"

        tags: list[str] = []
        dlc_slug = re.sub(r"[^a-z0-9]+", "_", (m.get("dlc") or "base").lower()).strip("_")
        tags.append(dlc_slug)
        if m.get("biome") and m["biome"] not in tags:
            tags.append(m["biome"])
        if m.get("sizeClass"):
            tags.append(m["sizeClass"])
        for h in m.get("hazardsAndMechanics") or []:
            if h not in tags:
                tags.append(h)

        if aid in EXISTING_SET:
            if not out_path.exists():
                raise RuntimeError(f"Expected existing ground-truth arena missing: {out_path}")
            preserved_existing += 1
            source_kind = "extracted"
            print(f"  [KEEP] {aid:24s} (existing ground-truth untouched)")
        else:
            doc, stats = extract_any_unity_arena(aid, name, source_scene, D_WORLD_UNITS, guid_to_script)
            out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            extracted_new += 1
            total_nudged += stats["nudged"]
            source_kind = "extracted" if aid != "tutorial" else "replica"
            print(
                f"  [EXTR] {aid:24s} {stats['size_pd']:>9s} walls={stats['walls']:3d} "
                f"props={stats['props']:2d} haz={stats['hazards']:2d} wet={stats['wet']:2d} "
                f"sp={stats['spawns']} (nudge={stats['nudged']}) pwr={stats['pwr']}"
            )

        manifest_entries.append(
            {
                "id": aid,
                "name": name,
                "file": f"{aid}.json",
                "biome": viewer_biome,
                "wikiName": wiki_name,
                "source": source_kind,
                "description": m.get("layoutDescription") or f"{name} arena.",
                "tags": tags,
            }
        )

    manifest = {
        "version": 1,
        "arenas": manifest_entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nDone! Preserved {preserved_existing} ground-truth + extracted {extracted_new} arenas "
        f"(total={len(manifest_entries)}, nudged_spawns={total_nudged}). "
        f"Manifest written to {MANIFEST_PATH.relative_to(ROOT)}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
