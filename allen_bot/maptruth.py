"""D243 (--map-truth): where the map really ends, for the actor's inputs. What the game's observation says about it is wrong in three places (allen_bot/probes/lies.py):

- A wall ray also stops at the border of the arena, but four of the six maps are open there: one walks out and has 3 s (square: falls). 3% of the moments had
  such a "wall" within 5 units, and outside the border it pointed at the far side. Here a ray goes on until something solid stands there, gates and pots as they are now.
- The water ray looks along squares of half a unit and ends at the border: up to 1.5 units off, the drop around square was missing, and outside the border it was 0 in
  every direction. Here it is the way to the edge of the floor, wherever that is, and 0 for somebody who stands off it.
- "How far to the edge of the zone" was measured to a circle around the arena, 5 to 9 units too far. Here: to the nearest side of the rectangle that kills or counts down.

The map picture gets the same floor (MapGrid of `floor_infos`). Rays are repaired in the raw observation, so everything worked out from them follows.
Training (M rows, casts in Rust) and the match bot (1 row, numpy) run the same class. Maps whose floor moves or falls keep the game's water rays."""
from __future__ import annotations

from typing import Any

import numpy as np

from allen_bot.aimbot import N_RAYS, RAY_DIRS, V2_RAY_OFF
from allen_bot.features import MY_DASH_AT
from allen_bot.livemap import LiveMap
from allen_bot.mapgrid import BEYOND, CRACK, on_floor, through, windows

F32 = np.float32
RAYS = slice(V2_RAY_OFF, V2_RAY_OFF + 2 * N_RAYS)  # in the raw observation (M, 269): wall, water, wall, water ..
EDGE_AT = MY_DASH_AT - 3  # "how far to the edge of the zone" in the features
DIRS = np.asarray(RAY_DIRS, np.float64).astype(F32)
CHANGES = ("moving_floors", "trap_floors", "path_movers", "rotators", "manholes")
SIDE = 1e-3  # units to either side of a floor's edge


def fixed_floor(mi: dict[str, Any]) -> bool:
    """Is there something to fall off, and does the floor stay as it is?"""
    return bool(mi.get("lethal_hazards")) and bool(mi.get("floor_shapes")) and not any(mi.get(k) for k in CHANGES)


def _corners(s: dict[str, Any]) -> np.ndarray:
    if s["type"] == "polygon":
        return np.array([[p["x"], p["y"]] for p in s["vertices"]], float)
    if s["type"] == "circle":
        a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        return np.stack([s["cx"] + s["radius"] * np.cos(a), s["cy"] + s["radius"] * np.sin(a)], -1)
    c, n, a, b = np.cos(s.get("angle_rad", 0.0)), np.sin(s.get("angle_rad", 0.0)), s["half_w"], s["half_h"]
    return np.array([[s["cx"] + u * a * c - v * b * n, s["cy"] + u * a * n + v * b * c] for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float)


def floor_edges(mi: dict[str, Any]) -> np.ndarray:
    """The outline of all floor pieces together, (K, 2, 2) from a to b: every piece of an outline with floor on one side only."""
    if not fixed_floor(mi):
        return np.zeros((0, 2, 2))
    P = [_corners(s) for s in mi["floor_shapes"]]
    a, b = np.concatenate(P), np.concatenate([np.roll(p, -1, 0) for p in P])
    long = np.linalg.norm(b - a, axis=1) > 1e-6
    a, b = a[long], b[long]
    d, size, A, B = b - a, np.linalg.norm(b - a, axis=1), [], []
    for i in range(len(a)):  # cut where it meets another edge, or where another edge begins on it
        den = d[i, 0] * d[:, 1] - d[i, 1] * d[:, 0]
        w = a - a[i]
        off = w[:, 0] * d[i, 1] - w[:, 1] * d[i, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t, u = (w[:, 0] * d[:, 1] - w[:, 1] * d[:, 0]) / den, off / den
        cut = np.concatenate([[0.0, 1.0], t[(np.abs(den) > 1e-12) & (u > -1e-9) & (u < 1 + 1e-9)], (w @ d[i] / size[i] ** 2)[np.abs(off) / size[i] < 1e-6]])
        cut = np.unique(np.clip(cut[np.isfinite(cut)], 0.0, 1.0))
        cut = cut[np.append(True, np.diff(cut) * size[i] > 1e-6)]
        A.append(a[i] + d[i] * cut[:-1, None])
        B.append(a[i] + d[i] * cut[1:, None])
    A, B = np.concatenate(A), np.concatenate(B)
    n = np.stack([A[:, 1] - B[:, 1], B[:, 0] - A[:, 0]], -1) / np.maximum(np.linalg.norm(B - A, axis=1, keepdims=True), 1e-12)
    floor = lambda far: on_floor(mi["floor_shapes"], *((A + B) / 2 + n * far).T)
    left, right = (floor(s * SIDE) for s in (1, -1))
    E = np.stack([A, B], 1)[(left != right) & ~np.where(left, floor(-CRACK), floor(CRACK))]
    # where a crack opens into the water the outline has a hole, a bit wider than the crack where one corner sits back (rooms: .23): join the loose ends
    P = E.reshape(-1, 2)
    gap = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(len(P)) * 9
    loose = np.flatnonzero(gap.min(1) > 1e-4)
    join = [(P[i], P[j]) for i in loose for j in loose if i < j and gap[i, j] < 5 * CRACK]
    return np.concatenate([E, np.array(join).reshape(-1, 2, 2)])


def floor_infos(infos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The same maps with a note for MapGrid: what is not floor is a hazard, also outside the border; its picture is where the map is, and goes on behind a portal (D318)."""
    return [dict(mi, hazard_is_no_floor=fixed_floor(mi), centred=True, beyond=BEYOND) for mi in infos]


class MapTruth:
    def __init__(self, infos: list[dict[str, Any]], M: int, fast: bool = False) -> None:
        self.infos, self.M = infos, int(M)
        self.mid = np.array([mi["center"] for mi in infos], F32)
        self.half = np.array([mi["size"] for mi in infos], F32) * F32(0.5)
        self.diag = np.linalg.norm(np.array([mi["size"] for mi in infos], F32), axis=-1)
        self.wet = np.array([fixed_floor(mi) for mi in infos])
        edge = [dict(solid_walls=[dict(type="polygon", vertices=[dict(x=p[0], y=p[1]) for p in (a, b, (a + b) / 2)]) for a, b in floor_edges(mi)], bounds=mi["bounds"]) for mi in infos]
        bare = [{**mi, "lethal_hazards": []} for mi in infos]  # else a LiveMap draws a fine picture of the floor, which takes seconds and nobody here looks at
        self.walls, self.outer, self.edge = LiveMap(bare, M), LiveMap(bare, M), LiveMap(edge, M)
        # A ray has no width, so it never meets the corners (circles of size 0). One that has come to the border from inside can only meet what reaches over the border, or a gate.
        w, lo, hi = self.walls.tmpl, (self.mid - self.half)[:, None] + 0.05, (self.mid + self.half)[:, None] - 0.05
        line, ball = w.seg_len > 0, w.cir_r > 0
        over = (w.seg_aabb[..., 0::2] < lo).any(-1) | (w.seg_aabb[..., 1::2] > hi).any(-1) | (self.walls.sobj > 0)
        self.outer.only(line & over, ball & ((w.cir_c - w.cir_r[..., None] < lo) | (w.cir_c + w.cir_r[..., None] > hi)).any(-1))
        self.walls.only(line, ball)
        e = self.edge.tmpl.seg_len
        self.edge.only((e > 0) & (np.arange(e.shape[1]) % 3 == 0), np.zeros(self.edge.tmpl.cir_r.shape, bool))  # a piece of the outline is a flat triangle: its long side
        self.still = np.zeros((self.M, self.edge.n_mw, 2), F32), np.zeros((self.M, self.edge.n_pr), F32)
        if fast:
            from allen_bot.fastpath import attach
            attach(self.walls), attach(self.outer), attach(self.edge)
        self.rust = self._rust()
        self.win = [windows(dict(mi, beyond=BEYOND)) for mi in infos]  # D318

    def _rust(self):
        """Speed 33: `rays` in Rust, where the three maps are"""
        from allen_bot.rustcore import core
        maps = [x.fast for x in (self.outer, self.walls, self.edge)]
        if any(f is None or f.sync is None for f in maps) or not hasattr(core(), "AllenTruth"):
            return None

        def piece(s):
            if s["type"] == "polygon":
                return "polygon", [float(p[k]) for p in s["vertices"] for k in "xy"]
            if s["type"] == "circle":
                return "circle", [float(s[k]) for k in ("cx", "cy", "radius")]
            a = s.get("angle_rad", 0.0)
            return "obb", [float(x) for x in (s["cx"], s["cy"], np.cos(a), np.sin(a), s["half_w"], s["half_h"])]
        floors = [[piece(s) for s in mi["floor_shapes"] if s.get("type") in ("polygon", "circle", "obb")] if w else None for mi, w in zip(self.infos, self.wet)]
        return core().AllenTruth([(f.core, f.sync) for f in maps], self.mid, self.half, np.ascontiguousarray(self.diag, F32), floors, DIRS, CRACK, self.still)

    def _far(self, live: LiveMap, rows, x, k, reach) -> np.ndarray:
        """How far from x[rows] in the directions k until something stands there; reach if nothing does."""
        hit, t, *_ = live.cast(rows, x[rows, 0], x[rows, 1], DIRS[k, 0], DIRS[k, 1], reach[rows], 0.0)
        return np.where(hit, t, reach[rows])

    def rays(self, ai: np.ndarray, raw: np.ndarray, mw: np.ndarray, pb: np.ndarray, on: np.ndarray | None = None) -> np.ndarray:
        """Map index (M,), raw obs (M, 269), gate centres (M, W, 2), broken pots (M, P), rows that count (M,) -> their rays (M, 32) as they should be; other rows as they are."""
        return self._beyond(self._rays(ai, raw, mw, pb, on), ai, raw, mw, pb, on)

    def _beyond(self, out, ai, raw, mw, pb, on) -> np.ndarray:
        """D318: a wall ray that goes into a portal goes on where one comes out, as the map picture does. (Maze has no water, and so its water rays stay.)"""
        for a in [a for a in np.unique(ai) if len(self.win[a])]:
            m = np.nonzero((np.asarray(ai) == a) & (raw[:, RAYS].any(1) if on is None else on & raw[:, RAYS].any(1)))[0]
            x, diag = raw[m, :2] * self.half[a] + self.mid[a], self.diag[a]
            for w in self.win[a]:
                into = -(DIRS @ w[2:4])
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = np.where(into > 1e-6, ((x - w[:2]) @ w[2:4])[:, None] / into, np.inf).astype(F32)  # (m, 16) as far as the mouth
                near = np.nonzero((t > 0) & (t <= out[m, 0::2] * diag + 0.05))  # nothing stands before it
                if not near[0].size:
                    continue
                j, k = near; end = x[j] + DIRS[k] * (t[j, k] + F32(1e-3))[:, None]; go = through(w, x[j, 0], x[j, 1], end[:, 0], end[:, 1])
                if not go.any():
                    continue
                j, k, end = j[go], k[go], end[go] + w[5:7]; rest = np.maximum(diag - t[j, k], F32(1e-3))
                hit, far, *_ = self.walls.sync(ai, mw, pb).cast(m[j], end[:, 0], end[:, 1], DIRS[k, 0], DIRS[k, 1], rest, 0.0)
                out[m[j], 2 * k] = np.clip((t[j, k] + np.where(hit, far, rest)) / diag, 0.0, 1.0)
        return out

    def _rays(self, ai, raw, mw, pb, on) -> np.ndarray:
        if self.rust is not None:
            c = np.ascontiguousarray
            return self.rust.rays(c(ai, np.int64), c(raw, F32), RAYS.start, c(mw, F32), c(pb, F32), None if on is None else c(on, bool))
        out = np.array(raw[:, RAYS], F32)
        on = out.any(1) if on is None else on & out.any(1)  # a dead player's row is all zeros
        ai = np.asarray(ai, np.int64)
        x, reach = raw[:, :2] * self.half[ai] + self.mid[ai], self.diag[ai]
        # the way to the border as the game measures it (geom.rs ray_bounds_dist_inv): the nearest of its sides that lies ahead
        gap = np.where(DIRS > 0, 1.0, -1.0).astype(F32)[None] * self.half[ai][:, None] - raw[:, None, :2] * self.half[ai][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(np.abs(DIRS) > 1e-6, gap / DIRS, np.inf)
        border = np.where(t >= 0, t, np.inf).min(-1)  # (M, 16)
        end, inside = on[:, None] & (out[:, 0::2] * reach[:, None] > border - 0.01), (np.abs(raw[:, :2]) <= 1.0).all(-1)
        for live, who in ((self.outer, inside), (self.walls, ~inside)):
            rows, k = np.nonzero(end & who[:, None])
            if rows.size:
                out[rows, 2 * k] = np.clip(self._far(live.sync(ai, mw, pb), rows, x, k, reach) / reach[rows], 0.0, 1.0)
        wet = np.nonzero(on & self.wet[ai])[0]
        if wet.size:
            rows, k = np.repeat(wet, N_RAYS), np.tile(np.arange(N_RAYS), wet.size)
            far = self._far(self.edge.sync(ai, *self.still), rows, x, k, reach)
            dry = np.zeros(self.M, bool)
            for a in np.unique(ai[wet]):
                q = wet[ai[wet] == a]
                dry[q] = on_floor(self.infos[a]["floor_shapes"], x[q, 0], x[q, 1])
            out[rows, 2 * k + 1] = np.where(dry[rows], np.clip(far / reach[rows], 0.0, 1.0), 0.0)
        return out

    def repair(self, ai, raw, mw, pb, on=None) -> np.ndarray:
        """-> a copy of the raw obs with the right rays"""
        out = np.array(raw, F32)
        out[:, RAYS] = self.rays(ai, raw, mw, pb, on)
        return out


def put_edge(feat: np.ndarray, obs: np.ndarray, side: np.ndarray, wh: np.ndarray, on: np.ndarray | None = None) -> np.ndarray:
    """How far to the nearest side of the live rectangle, below 0 outside it, into the features (M, ..), in place. side: features.oob_side_277."""
    half = wh * F32(0.5)
    gap = np.concatenate([obs[:, :2] - side[:, 0:2], side[:, 2:4] - obs[:, :2]], -1) * np.concatenate([half, half], -1)
    d = np.clip(gap.min(-1) * F32(0.05), -1.0, 2.0)
    feat[:, EDGE_AT] = d if on is None else np.where(on, d, feat[:, EDGE_AT])
    return feat
