"""Rust-backed predictions for training (`sim_core/src/allen_path.rs`): the dash player (dashpath._run), the disc player (inputfix.rollout_steered)
and the wall, portal and water questions of a LiveMap. The match bot keeps the numpy code; `test_fastpath.py` holds the two to the same bits.
ALLEN_FAST_PATH=0 (these) or ALLEN_FAST_FEATS=0 (all Rust inputs) runs the numpy reference in training too."""
from __future__ import annotations

import os

import numpy as np

from allen_bot.rustcore import core

F = np.float32


def available() -> bool:
    if "0" in (os.environ.get("ALLEN_FAST_FEATS", "1"), os.environ.get("ALLEN_FAST_PATH", "1")):
        return False
    return hasattr(core(), "AllenPath")


def look() -> bool:
    """Speed 33 (`sim_core/src/allen_look.rs`): is LiveMap.sync, MapTruth.rays and clocks.settle in Rust wanted?"""
    return os.environ.get("ALLEN_FAST_LOOK") != "0"


class Fast:
    """Belongs to one LiveMap (its `fast`). The map's arrays are changed in place, so Rust sees every sync."""

    def __init__(self, live) -> None:
        _sim_core = core()
        AllenPath = _sim_core.AllenPath
        from allen_bot.dashpath import DM, DT, PATH
        from allen_bot.physics import DISC_HORIZON_TICKS
        st = live.st
        self.core = AllenPath(st.seg_a, st.seg_dir, st.seg_n, st.seg_aabb, st.cir_c, st.seg_len, st.cir_r, st.seg_inter, st.cir_inter, live.ai, live.exact, live.portal,
                              [bool(x) for x in live.has_portal], float(live.thick), [None if f is None else (float(f[0]), float(f[1]), f[2], f[3]) for f in live.floors])
        if hasattr(self.core, "real"):
            self.core.real(live.real)
        if hasattr(self.core, "index") and os.environ.get("ALLEN_WALL_INDEX") != "0":  # Speed 45: who is near a ray is looked up
            gate = lambda obj: (obj > 0) & (obj <= live.n_mw)  # what sync moves about; pots stand where they are or are gone
            self.core.index(live.tmpl.seg_aabb, live.tmpl.cir_c, live.tmpl.cir_r, gate(live.sobj), gate(live.cobj))
        self.falls, self._edge = hasattr(_sim_core, "AllenEdge"), None  # the inputs about falling (pushes.py, edges.py)
        self.sync = None  # Speed 33: LiveMap.sync
        if hasattr(_sim_core, "AllenSync") and look():
            from allen_bot.livemap import FIELDS
            for f in FIELDS: setattr(live.tmpl, f, np.ascontiguousarray(getattr(live.tmpl, f)))
            self.sync = _sim_core.AllenSync(live)
        self.slid = DT * np.concatenate([[0.0], np.cumsum(DM ** np.arange(1, PATH + 1))])
        self.slow = np.array([4.5 * (1.0 - 0.817 ** n) for n in range(DISC_HORIZON_TICKS + 1)], np.float64)

    def cast(self, rows, ox, oy, dx, dy, max_dist, radius):
        return self.core.cast(rows, ox, oy, dx, dy, max_dist, radius)

    def over_hazard(self, rows, p):
        return self.core.over_hazard(rows, p)

    def flights(self, rows, mid, u, lo, hi, border):
        """pushes._flights"""
        c = np.ascontiguousarray
        return core().allen_flights(self.core, c(rows, np.int64), c(mid), c(u), c(lo), c(hi), c(border)).reshape(2, len(rows), -1, 2)

    def reach(self, rows, p, u, steps):
        """dashahead.reach"""
        c = np.ascontiguousarray
        return core().allen_reach(self.core, c(rows, np.int64), c(p), c(u), steps)

    def edge(self, walls):
        if self._edge is None and self.falls:
            from allen_bot import dashahead as D
            from allen_bot.edges import field
            f, turn = field(walls), zip(np.cos(D.TURN).astype(F).tolist(), np.sin(D.TURN).astype(F).tolist())
            self._edge = core().AllenEdge(D.WAY.tolist(), D.FORCE.tolist(), list(turn), (*D.SAFE_AT, 0.5 * sum(D.SAFE_AT)), D.WALK, D.WALK + 1.5 * D.ACTOR_SPEED_LIMIT, D.DM, D.GLIDE,
                                          np.ascontiguousarray(f.o, F), np.ascontiguousarray(f.n, np.int64), np.ascontiguousarray(f.d, F))
        return self._edge

    def edges(self, walls, rows, me, foe, there, lo, hi, border, begun):
        """edges.edge_numbers"""
        c = np.ascontiguousarray
        return self.edge(walls).look(self.core, c(rows, np.int64), c(me), c(foe), c(there), c(lo), c(hi), c(border), c(begun))

    def run(self, pos, vel, face, dashing, timer, here, stunned, push, push_dir, push_t, push_dur, me, brake, rows, keep, last_tick, discs):
        c = np.ascontiguousarray
        return self.core.run(c(pos), c(vel), c(face), c(dashing), c(timer), c(here), c(stunned), c(push), c(push_dir), c(push_t), c(push_dur), c(me),
                             None if brake is None else c(brake), c(rows), keep, last_tick, self.slid, None if discs is None else tuple(c(x) for x in discs))

    def steered(self, pos, vel, acc, phase, age, top, owner, target, rows, recall, H, return_traj):
        c = np.ascontiguousarray
        has, o_pos, o_vel, o_path, o_left = owner
        recall = np.zeros(len(pos), F) if recall is None else recall
        f, traj = self.core.steered(c(pos, F), c(vel, F), c(acc, F), c(phase, np.int8), c(age, F), c(top, F), c(has), c(o_pos, F), c(o_vel, F), c(o_path, F), c(o_left, F),
                                    c(target, F), c(rows, np.int64), c(recall, F), H, self.slow)
        return f, traj if return_traj else None


def attach(live):
    """live: a LiveMap used in training. The numpy code stays its fallback."""
    if live is not None and available():
        live.fast = Fast(live)
    return live


def whole_process() -> None:
    """Every LiveMap made from now on in this process gets the Rust code: for exams, which play the match bot itself (one row at a time, where numpy is slowest).
    The games stay the same to the last bit; a real match never calls this."""
    from allen_bot.livemap import LiveMap
    if available() and not getattr(LiveMap, "_attached", False):
        made = LiveMap.__init__

        def init(self, *a, **k) -> None:
            made(self, *a, **k)
            attach(self)
        LiveMap.__init__, LiveMap._attached = init, True
        from allen_bot import clocks
        clocks.RUST = True


def core_class():
    return core().AllenPath
