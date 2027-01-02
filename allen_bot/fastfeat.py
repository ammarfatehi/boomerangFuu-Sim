"""D85: Rust-backed grid and route inputs for training (`sim_core/src/allen_feat.rs`).

The submission keeps the numpy code in `mapgrid.py` / `zonenav.py`; `test_fastfeat.py` holds the two to the same
outputs. Map setup (rasters, point clouds, walkable grids, crate and gate masks) is still done once in Python and
handed to Rust. Set ALLEN_FAST_FEATS=0 to run the numpy reference instead.
"""
from __future__ import annotations

import os
import weakref

import numpy as np

from allen_bot import portals
from allen_bot.rustcore import core
from allen_bot.zonenav import ZoneNav


def available() -> bool:
    if os.environ.get("ALLEN_FAST_FEATS", "1") == "0":
        return False
    return hasattr(core(), "AllenFeat")


class FastZoneNav(ZoneNav):
    """ZoneNav whose `feats` / `biased_feats` run in Rust (same signatures; used by the env and by Mick seats)."""

    _core = None

    def _call(self, ai, obs277, alive, pb, mw, biased: bool, through: bool):
        return self._core.route(
            np.ascontiguousarray(ai, np.int64), np.ascontiguousarray(obs277, np.float32),
            None if alive is None else np.ascontiguousarray(alive, bool),
            None if pb is None else np.ascontiguousarray(pb, np.float32),
            None if mw is None else np.ascontiguousarray(mw, np.float32), 1, biased, *portal(through))

    def feats(self, ai, obs277, alive=None, pb=None, mw=None, through=False):
        if self._core is None:
            return super().feats(ai, obs277, alive, pb, mw, through)
        f, zd, _ = self._call(ai, obs277, alive, pb, mw, False, through)
        return f, zd

    def biased_feats(self, ai, obs277, alive=None, pb=None, mw=None, through=False):
        if self._core is None:
            return super().biased_feats(ai, obs277, alive, pb, mw, through)
        return self._call(ai, obs277, alive, pb, mw, True, through)


def portal(on=None) -> tuple:
    """The last argument of `AllenFeat.route`, does the way lead through the portals (D318); a build from before that has none"""
    return (portals.OLD if on is None else bool(on),) if hasattr(core().AllenFeat, "add_nav_doors") else ()


def make(mapgrid, zonenav: ZoneNav | None = None):
    """-> `_sim_core.AllenFeat` for this MapGrid (and ZoneNav, if given; a FastZoneNav gets bound to it)."""
    made = core().AllenFeat(
        np.ascontiguousarray(mapgrid.static_flat, np.float32), int(mapgrid.static.shape[2]), int(mapgrid.static.shape[3]),
        np.ascontiguousarray(mapgrid.HW, np.int64), np.ascontiguousarray(mapgrid.origin, np.float32),
        np.ascontiguousarray(mapgrid.bounds, np.float32), np.ascontiguousarray(mapgrid.centers, np.float32),
        np.ascontiguousarray(mapgrid.half, np.float32), np.ascontiguousarray(mapgrid.q_off, np.int64),
        np.ascontiguousarray(mapgrid.r_xy, np.float32).reshape(-1, 2), np.ascontiguousarray(mapgrid.r_kind, np.int64),
        np.ascontiguousarray(mapgrid.r_obj, np.int64))
    for a, w in enumerate(mapgrid.win):  # D318
        if len(w):
            made.set_windows(a, w.tolist())
    if zonenav is not None:
        for a in range(len(zonenav.ok)):
            xy = zonenav.cell_xy[a]
            made.add_nav_arena(
                np.ascontiguousarray(zonenav.ok[a], bool), float(zonenav.org[a][0]), float(zonenav.org[a][1]),
                [float(v) for v in xy[:, 0, 0]], [float(v) for v in xy[0, :, 1]],
                [None if c is None else np.ascontiguousarray(c, bool) for c in zonenav.crates[a]],
                [tuple(g["home"]) for g in zonenav.gates[a]], [list(g["positions"]) for g in zonenav.gates[a]],
                [tuple(s["pt"]) for s in zonenav.switches[a]], [list(s["targets"]) for s in zonenav.switches[a]],
                *([] if zonenav.side[a] is None else [zonenav.side[a].reshape(-1)]))
            if zonenav.doors[a] and portal():
                ny = int(zonenav.shape[a][1]); made.add_nav_doors(a, [(i * ny + j, k * ny + l) for (i, j), (k, l) in zonenav.doors[a]], portals.STEP)
        nav_ref = weakref.ref(zonenav)  # a strong reference would be a cycle Python can't collect (zonenav -> core -> here)
        made.set_gate_cb(lambda a, g, cx, cy: np.ascontiguousarray(ZoneNav._gate_mask(nav_ref(), a, g, (cx, cy)), bool))
        if isinstance(zonenav, FastZoneNav):
            zonenav._core = made
    return made
