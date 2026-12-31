"""D263 (Allen: "it pays if there's a wall in between and there's a opening nearby"): how far must I walk until I can hit him?
One table per map, for every place of mine and every place of his (squares of .5, gates at their resting place):
  slash: to the nearest spot with a clear line and within 2.8 units of him        throw: to the nearest spot from which a disc (.25 to each side) flies straight at him, up to 12 units
Walked round walls and hazards by a body of .45. In tenths of a unit, FAR = 12 units or more, or no way at all.
Built once per machine (on its graphics card, under a minute), then read from one file that all workers share."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from allen_bot.nav import _inside_shape

Q, FINE, BODY, REACH, RANGE, HALF, FAR = 0.5, 0.25, 0.45, 2.8, 12.0, 0.25, 120
KINDS = ("slash", "throw")
STEPS = [(i, j, FINE * float(np.hypot(i, j))) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]


def wall_dist(p, a, e):
    w = p[:, None] - a[None]; t = np.clip((w * e).sum(-1) / np.maximum((e ** 2).sum(-1), 1e-9), 0, 1)[..., None]
    return np.sqrt(((w - t * e) ** 2).sum(-1)).min(1)


class Map:
    """The floor of one map in squares of .25: where a body can stand, and the walls."""

    def __init__(self, info, a, e):
        ok = np.abs(a[:, 0]) < 1e5; self.a, self.e = a[ok].astype(np.float32), e[ok].astype(np.float32); wx, wy = info["wh"]; c = self.c = np.asarray(info["center"], np.float32)
        self.x0 = c - np.array([wx, wy], np.float32) / 2; self.n = np.ceil(np.array([wx, wy]) / FINE).astype(int); I, J = np.indices(self.n); self.P = np.stack([self.x0[0] + (I + .5) * FINE, self.x0[1] + (J + .5) * FINE], -1).astype(np.float32); flat = self.P.reshape(-1, 2)
        free = np.concatenate([wall_dist(flat[i:i + 4000], self.a, self.e) for i in range(0, len(flat), 4000)]) >= BODY
        for w in info["solid_walls"]:
            if not w.get("is_oob"): free &= ~_inside_shape(flat[:, 0], flat[:, 1], w)
        for h in info["lethal_hazards"]: free &= ~_inside_shape(flat[:, 0], flat[:, 1], h.get("shape", h), pad=.25)
        self.free = free.reshape(self.n)
        for w in info["solid_walls"]:  # round pillars are not among the segments
            if w.get("type") == "circle" and not w.get("is_oob"): self.free &= ~_inside_shape(self.P[..., 0], self.P[..., 1], w, pad=BODY)
        self.cells = (self.n + 1) // 2  # squares of .5: my place is the walkable fine square nearest to the middle of it
        U, V = np.indices(self.cells); mid = np.stack([self.x0[0] + (U + .5) * Q, self.x0[1] + (V + .5) * Q], -1).reshape(-1, 2); self.mid = mid.astype(np.float32); F = self.P[self.free]; at = np.flatnonzero(self.free.ravel())
        self.snap = np.empty(len(mid), int); self.off = np.empty(len(mid), np.float32)
        for i in range(0, len(mid), 200): d = np.hypot(*(mid[i:i + 200, None] - F[None]).transpose(2, 0, 1)); k = d.argmin(1); self.snap[i:i + 200] = at[k]; self.off[i:i + 200] = d[np.arange(len(k)), k]

    def rows(self, ms, dev):
        """his squares ms -> (2, his, my squares) tenths of a unit; on the graphics card, on the CPU it takes minutes a map"""
        T = lambda x, d=torch.float32: torch.as_tensor(np.ascontiguousarray(x), dtype=d, device=dev); P = T(self.P.reshape(-1, 2)); free = T(self.free.ravel(), torch.bool); a, e = T(self.a), T(self.e); snap = T(self.snap, torch.long)
        q = P[snap[T(ms, torch.long)]]; d = torch.cdist(q, P); near = free[None] & (d <= RANGE); b, c = near.nonzero(as_tuple=True); dn = d[b, c]; p, g = P[c], q[b]; u = (g - p) / dn.clamp_min(1e-6)[:, None]; side = torch.stack([-u[:, 1], u[:, 0]], 1) * HALF

        def shut(p, g):
            out = []
            for i in range(0, len(p), 200_000):
                r = (g[i:i + 200_000] - p[i:i + 200_000])[:, None]; w = a[None] - p[i:i + 200_000][:, None]; den = r[..., 0] * e[:, 1] - r[..., 1] * e[:, 0]; den = torch.where(den.abs() < 1e-9, torch.inf, den)
                t = (w[..., 0] * e[:, 1] - w[..., 1] * e[:, 0]) / den; s = (w[..., 0] * r[..., 1] - w[..., 1] * r[..., 0]) / den; out.append(((t > 0) & (t < 1) & (s >= 0) & (s <= 1) & torch.isfinite(den)).any(1))
            return torch.cat(out) if out else torch.zeros(0, dtype=torch.bool, device=dev)
        mid = shut(p, g); thin = mid | shut(p + side, g + side) | shut(p - side, g - side); out = []; nx, ny = (int(x) for x in self.n); wall = ~free.view(nx, ny)
        for good in (~mid & (dn <= REACH), ~thin):
            D = torch.full((len(ms), nx + 2, ny + 2), torch.inf, device=dev); hit = torch.zeros(len(ms), nx * ny, dtype=torch.bool, device=dev); hit[b[good], c[good]] = True; D[:, 1:-1, 1:-1][hit.view(-1, nx, ny)] = 0
            for _ in range(int(FAR / 10 / FINE) + 1):
                B = D.clone()
                for i, j, w in STEPS: B[:, 1:-1, 1:-1] = torch.minimum(B[:, 1:-1, 1:-1], D[:, 1 + i:1 + i + nx, 1 + j:1 + j + ny] + w)
                B[:, 1:-1, 1:-1][:, wall] = torch.inf; D = B
            out.append((D[:, 1:-1, 1:-1].reshape(len(ms), -1)[:, snap] * 10 + .5).clamp_max(FAR).to(torch.uint8))
        out = torch.stack(out); out[:, T(self.off[ms] > 1.0, torch.bool)] = FAR  # nobody stands there
        return out.cpu().numpy()


def build(info, a, e, dev=None):
    """(2, his squares, my squares)"""
    dev = dev or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"); m = Map(info, a, e); n = np.arange(len(m.mid))
    return np.concatenate([m.rows(n[i:i + 64], dev) for i in range(0, len(n), 64)], 1)


class WallTable:
    def __init__(self, infos, whs, walls):
        """infos: the maps as the env knows them, whs (A, 2), walls: ArenaWalls per map"""
        root = Path(os.environ.get("ALLEN_CACHE") or Path.home() / ".cache/allen_bot"); self.T, x0, n = [], [], []
        for mi, wh, w in zip(infos, whs, walls):
            a, e = np.asarray(w.seg_a), np.asarray(w.seg_dir) * np.asarray(w.seg_len)[:, None]; i = dict(wh=[float(x) for x in wh], center=[float(x) for x in mi["center"]], solid_walls=mi.get("solid_walls") or [], lethal_hazards=mi.get("lethal_hazards") or [])
            h = hashlib.sha1(json.dumps(i, sort_keys=True, default=lambda x: np.asarray(x).tolist()).encode()); h.update(a.tobytes() + e.tobytes() + Path(__file__).read_bytes().replace(b"\r\n", b"\n")); f = root / f"wall_{h.hexdigest()}.npy"
            if not f.exists():
                if os.environ.get("ALLEN_WALL_BUILD") != "1":  # never in a worker: on the CPU it takes many minutes, six at a time
                    raise SystemExit("the table of walls for one of these maps is not there yet: run  ALLEN_WALL_BUILD=1 python -m allen_bot.walltab  once, with the same ALLEN_ARENAS")
                t = build(i, a, e); root.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as g: np.save(g, t)
                os.replace(g.name, f)
            self.T.append(np.load(f, mmap_mode="r")); x0.append(np.asarray(i["center"]) - np.asarray(i["wh"]) / 2); n.append((np.ceil(np.asarray(i["wh"]) / FINE).astype(int) + 1) // 2)
        self.x0, self.n = np.asarray(x0, np.float32), np.asarray(n)

    def walk(self, kind, arena, p, q):
        """from p (n, 2) to a hit on q (n, 2), in units; 12 = that far or farther"""
        arena = np.asarray(arena); n = self.n[arena]; cell = lambda x: (lambda c: c[:, 0] * n[:, 1] + c[:, 1])(np.clip(((x - self.x0[arena]) / Q).astype(int), 0, n - 1)); i, j = cell(p), cell(q); out = np.empty(len(p), np.float32); k = KINDS.index(kind)
        for a in np.unique(arena): m = arena == a; out[m] = self.T[a][k, j[m], i[m]] / 10
        return out


# D263, measured on 67 bots (2.9 million looks) and on Allen's 52 rounds: how much a wall between us counts
WALK = {"slash": (4.0, 6.0), "throw": (4.0, 8.0)}  # full up to a walk of ..., nothing from ... on: there the kills that follow have fallen to a third
HUG = (2.0, 4.0)  # and how far I may be from that wall, along the line to him; he may be anywhere
WINDOW, NEED = 60, 30  # looks (30 a second): of the last 2 s, 1 s behind such a wall is the full pay


def _soft(x, lohi):
    return np.clip((lohi[1] - x) / (lohi[1] - lohi[0]), 0.0, 1.0)


class Sandwich:
    """A wall between the two, with an opening close by: how much of the last 2 s?"""

    def __init__(self, n, infos, whs, walls):
        self.tab = WallTable(infos, whs, walls); m = max(len(w.seg_a) for w in walls); self.a = np.full((len(walls), m, 2), 1e6, np.float32); self.e = np.zeros((len(walls), m, 2), np.float32)
        for i, w in enumerate(walls): k = len(w.seg_a); self.a[i, :k], self.e[i, :k] = w.seg_a, w.seg_dir * w.seg_len[:, None]
        self.ring = np.zeros((n, WINDOW, 3), np.float32); self.i = 0  # slash, throw, any wall (each times how close I am to it)

    def look(self, arena, p, q):
        """(n, 3): how much this moment counts for a slash, for a throw, and with any wall at all"""
        a, e = self.a[arena], self.e[arena]; r = (q - p)[:, None]; w = a - p[:, None]; den = r[..., 0] * e[..., 1] - r[..., 1] * e[..., 0]; den = np.where(np.abs(den) < 1e-9, np.inf, den)
        t = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / den; s = (w[..., 0] * r[..., 1] - w[..., 1] * r[..., 0]) / den; ok = (t > 0) & (t < 1) & (s >= 0) & (s <= 1) & np.isfinite(den); wall = ok.any(1); out = np.zeros((len(p), 3), np.float32)
        if wall.any():
            m = np.flatnonzero(wall); d = np.hypot(*(p[m] - q[m]).T); hug = _soft(np.where(ok[m], t[m], 9.0).min(1) * d, HUG); ar = np.asarray(arena)[m]
            for k, kind in enumerate(KINDS): out[m, k] = hug * _soft(self.tab.walk(kind, ar, p[m], q[m]), WALK[kind])
            out[m, 2] = hug
        return out

    def add(self, x, live):
        self.ring[:, self.i] = x * np.asarray(live)[:, None]; self.i = (self.i + 1) % WINDOW

    def share(self):
        """(n, 3) 0 to 1: the full pay from 1 s of the last 2 on"""
        return np.minimum(self.ring.sum(1) / NEED, 1.0)

    def last(self):
        """was any wall between them at the last look?"""
        return self.ring[:, self.i - 1, 2] > 0

    def reset(self, m):
        self.ring[m] = 0.0


if __name__ == "__main__":
    import time
    from allen_bot.env import AllenVecEnv
    os.environ["ALLEN_WALL_BUILD"] = "1"; t = time.time(); env = AllenVecEnv(num_envs=2, learner_seats=1, active_players=2, seed=1, obs_version=2, frame_skip=2); T = WallTable(env.arena_infos, env.arena_wh, env.arena_walls)
    print("built or read in %.0f s," % (time.time() - t), [x.shape for x in T.T], "%.0f MB" % (sum(x.nbytes for x in T.T) / 1e6))
