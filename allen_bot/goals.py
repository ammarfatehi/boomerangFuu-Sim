"""D177 (Allen): a scorer chooses WHERE to walk, the router leads there, and he is paid for getting closer.
His words: the AUTO ROUTER is the net that chooses the place, the NAVIGATOR leads there and pays (here: scorer, and router + pay).

  scorer   the net's second output: one of GOALS, on every decision, from the same inputs as the moves: so it can change its mind the moment a
           clash or a disc makes the old place a bad one. The current place starts with a head start of KEEP, else its first, random choices
           would change 25 times a second and lead nowhere; what it learns is added to that, so it can overrule it
  router   routes.py (D182): the shortest way through the whole map, over water by a dash, through crates, past gates by their levers
  pay      how much closer to that point he came in a decision, in walks (-1 .. 1). It goes to the moves only (train_ppo): the scorer is
           judged by kills and deaths alone, so it gains nothing by naming easy places
He still dashes, slashes and throws when he wants, and nothing forces him to walk there.
D182: more places: a lever, the area that stays in bounds in sudden death, and three key spots of the map (the doorways most routes go through).
Training and the match bot run this same code."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np

from allen_bot.dashahead import FAR, reach
from allen_bot.features import DISC_FEAT_DIM as W, DISC_SLICE_START as D, OPP_SLICE_START as O
from allen_bot.recall import DASH_FIT, GOAL_W
from allen_bot.routes import JUMP, LEVER as AT_LEVER, Gates, Routes

GOALS = ("enemy", "my disc", "center", "cover", "clear shot", "away", "away left", "away right", "lever", "in bounds", "spot 1", "spot 2", "spot 3")  # left and right as seen looking at the enemy: back at an angle
N_GOALS = len(GOALS)
ENEMY, DISC, CENTER, COVER, SHOT, AWAY, AWAY_L, AWAY_R, LEVER, ZONE, SPOT = range(N_GOALS - 2)
HOLD = 15; KEEP = float(np.log((N_GOALS - 1) * (HOLD - 1)))  # a net that knows nothing keeps a place for HOLD decisions (half a second) on average
TAKE = 0.9 if os.environ.get("ALLEN_LOOSE") == "0" else 0.4  # D314 (Allen: "if we're currently unarmed, it should auto route us to the nearest boomerang on the ground"): "my disc" is the nearest one he may take. 1: his own; .5: knocked out of a hand, nobody's, whoever is there first has it (inputfix.py). 0.9, for comparing: only his own
WALKED = os.environ.get("ALLEN_WALK_PICK") != "0"  # D326 (Allen: "Are we making sure to use the walking distance instead of direct distance?"): nearest = the shortest walk. 0: as the crow flies, as before: round a wall the other disc then became the nearer one, for ever in the worst case
ONE_AWAY = bool(int(os.environ.get("ALLEN_ONE_AWAY", "0")))  # for comparing: only "away", in any direction
assert GOAL_W == 4 * N_GOALS + N_GOALS + 2 + 3 + 2 + N_GOALS * DASH_FIT  # each place: there is one, which way (seen from the line to the enemy, like the moves), how far; the chosen one; there is none yet (or it is gone), how long he has been at it; its way and distance again; dash now (over water), slash now (a crate or a lever)
CHOOSE = 5 * N_GOALS  # where "none yet" is
WALK = 0.25  # units he walks in a decision: more, as in a dash, pays no more
FLAGS = CHOOSE + 5
FIT = FLAGS + 2  # D204 (Allen: "to know if we can dash towards that point or if it would overshoot"): per place, how much further than the place a dash there takes him, in dashes: < 0 short, 0 fits, > 0 too far
ENEMY_FREE, REACH, LOOK = 5.0, 10.0, 3.0  # no pay for closing in on the enemy inside 5; places within 10 of him; the next point is at most 3 away
_tables: dict = {}
FROM_DISK = os.environ.get("ALLEN_KEPT") == "1"  # Speed 14: may the tables be kept on the disk? env.py and the checks say so; the match bot alone works them out and writes nothing


def table(mi: dict, body: bool = False) -> Routes:
    k = mi.get("arena_id")
    if k is None:
        return Routes(mi, body=body)
    if (k, body) not in _tables:
        _tables[k, body] = kept(mi, body) if FROM_DISK else Routes(mi, body=body)
    return _tables[k, body]


def _line(n: int) -> int:
    return -(-n // 64) * 64


def _read(f: Path) -> Routes:
    """All that ask share one copy in memory: the numbers stay in the file (Speed 23)"""
    raw = np.memmap(f, np.uint8, "r"); n = int.from_bytes(raw[:8].tobytes(), "little"); data, at = pickle.loads(raw[8:8 + n].tobytes()); start = _line(8 + n)
    return pickle.loads(data, buffers=[raw[start + i:start + i + size] for i, size in at])


def _write(t: Routes, g) -> None:
    """Into the file g: how long the next part is (8 bytes); the object, and where each of its arrays begins after that part; the arrays"""
    arrays = []; data = pickle.dumps(t, protocol=5, buffer_callback=arrays.append); at, end = [], 0
    for a in arrays: at.append((end, a.raw().nbytes)); end = _line(end + a.raw().nbytes)
    head = pickle.dumps((data, at)); start = _line(8 + len(head)); g.write(len(head).to_bytes(8, "little") + head)
    for a, (i, _) in zip(arrays, at): g.seek(start + i); g.write(a.raw())


def kept(mi: dict, body: bool = False) -> Routes:
    """The table of this map from ~/.cache/allen_bot; the first who asks works it out and puts it there. About a second a map, and every worker, check, test and script made its own.
    The name of the file is all it depends on: the map and the files that work it out (with `body` more of the folder takes part)."""
    from allen_bot import livemap, mapgrid, nav, physics, portals, routes, ways, zonenav
    h = hashlib.sha1(json.dumps(mi, sort_keys=True, default=lambda x: np.asarray(x).tolist()).encode() + np.__version__.encode() + b"file 2" + b"body" * body + b"no portals" * (body and not portals.ON) + b"walk cover" * (body and not routes.COVER))
    for m in (routes, nav) + (ways, livemap, zonenav, mapgrid, physics, portals) * body:
        h.update(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n"))
    f = Path(os.environ.get("ALLEN_CACHE") or Path.home() / ".cache/allen_bot") / f"routes_{h.hexdigest()}.pkl"
    try:
        t = _read(f)
        os.utime(f)
        if body:
            t.body_world(mi)
        return t
    except Exception:  # not there, or not whole
        t = Routes(mi, body=body)
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=f.parent, prefix="routes_", suffix=".tmp", delete=False) as g:
            _write(t, g)
        os.replace(g.name, f)
        for old in f.parent.glob("routes_*"):  # 6 MB each: older code's, unread for three days
            if time.time() - old.stat().st_mtime > 3 * 86400:
                old.unlink()
    except OSError:
        pass
    return t


class Goals:
    def __init__(self, arena_infos: list[dict], M: int, body: bool = False):
        """body: D272, every step he is led is one his body can take from where he stands (routes.py)"""
        self.body, self.t = body, [table(mi, body) for mi in arena_infos]
        self.door = np.array([bool(t.doors) for t in self.t] + [False])[:, None]  # D318; the last row: on no map
        self.box = [np.array([mi["bounds"][k] for k in ("min_x", "min_y", "max_x", "max_y")], np.float32) for mi in arena_infos]
        self.M, self.gates, self.new = M, Gates(M), np.ones(M, bool)
        self.goal, self.held, self.seen = np.full(M, -1), np.zeros(M, np.int64), np.full(M, -1)  # seen: the place the net was shown when it chose its move
        self.me, self.next = np.zeros((M, 2), np.float32), np.zeros((M, N_GOALS, 2), np.float32)  # where he is, the next point on the way to each place
        self.ok, self.dist = np.zeros((M, N_GOALS), bool), np.zeros((M, N_GOALS), np.float32)
        self.jump, self.lever, self.crate = np.zeros((M, N_GOALS), bool), np.full((M, N_GOALS), -1), np.zeros((M, N_GOALS), bool)  # what the first step needs
        self.ask = np.ones(M, bool); self.sw = self.pb = None  # levers and crates at the last look
        self.core = None  # Speed 32: `refresh` and `pay` in Rust (allen_goals.rs); False: there is none
        self.ahead = None  # D320: ahead.Ahead for a match bot on a map where things move by themselves

    def rust(self, walls):
        """AllenGoals for a LiveMap that is asked in Rust itself -> (it, the same walls without pots), else None: the numpy code, which is what it has to say"""
        if not self.body or walls is None or walls.fast is None or self.core is False or ONE_AWAY or not DASH_FIT or os.environ.get("ALLEN_FAST_GOALS") == "0":
            return None
        from allen_bot.ways import Ways
        live = Ways.no_pots(walls)
        if self.core is None:
            from allen_bot.dashahead import ON_IT
            from allen_bot.rustcore import core
            from allen_bot.ways import PICKUP, REACH as MEET
            from allen_bot.zonenav import BOX_MARGIN, FINAL_HALF
            make = getattr(core(), "AllenGoals", None); c = np.ascontiguousarray; self.core = make is not None and make.WIDE == GOAL_W and hasattr(make, "WALKED") and make(dict(take=TAKE, walked=WALKED, opp=O, disc=D, wide=W, reach=REACH, meet=MEET, pickup=PICKUP, half=FINAL_HALF, margin=BOX_MARGIN, far=FAR, steps=ON_IT.tolist()))
            for t, b in zip(self.t, self.box) if self.core else ():
                f = t._rust(live)
                if f is None:
                    self.core = None; return None
                self.core.add(f[0], f[1], t.mid, t.spots, c(t.hits), [tuple(p.tolist()) for p, _ in t.levers], c(t.lever, np.int64), t.flip, c(t.cfgs, np.int64).reshape(len(t.flip), -1), [g.tolist() for g in t.gate_pos], [(*map(float, p), r, k) for p, r, k in t.crates], b.tolist())
        return (self.core, live) if self.core and os.environ.get("ALLEN_FAST_WAYS") != "0" else None

    def _refresh_rust(self, core, live, ai, feat, wh, center, side, dyn, reset, walls):
        c, gates = np.ascontiguousarray, self.gates; mw, sw, pb = (c(x, np.float32) for x in dyn); bare, ai = live.fast.core, c(ai, np.int64)
        if gates.cd is None: gates.cd, gates.mw = np.zeros_like(sw), np.array(mw)
        self.goal, self.held = c(self.goal, np.int64), c(self.held, np.int64)
        r, a, land, holds = core.look(bare, ai, c(feat, np.float32), c(wh, np.float32), c(center, np.float32), c(side[:, :5], np.float32), (mw, sw), None if reset is None else c(reset, bool),
                                      (c(self.seen, np.int64), c(self.lever, np.int64), None if self.sw is None else c(self.sw)), self.goal, self.held, self.new, (gates.cfg, gates.cd, gates.mw, gates.still))
        if len(r):
            me = center[r] + feat[r, :2] * wh[r] * 0.5  # does a dash over water hold: numpy's sine and cosine
            for m in np.unique(a[~holds]): k = np.nonzero((a == m) & ~holds)[0]; holds[k] = self.t[m]._holds(live, r[k], me[k], land[k])
        out, (self.me, self.next, self.ok, self.dist), (self.jump, self.lever, self.crate), (self.ask, self.seen), then = core.finish(bare, walls.fast.core, pb, holds, self.goal, self.held)
        self.then = live, (ai, *then); self.sw, self.pb = np.array(sw), np.array(pb)
        return out

    def _stays(self, a, t, rect):
        """(cells) in bounds when the arena has shrunk; None while it cannot be told yet. rect: the live bounds now. As ZoneNav._final_box."""
        from allen_bot.zonenav import BOX_MARGIN, FINAL_HALF
        b = self.box[a]; full, now = b[2:] - b[:2], rect[2:] - rect[:2]; end = np.minimum(2 * FINAL_HALF, full); k = int((full - end).argmax()); f = min(float((full[k] - now[k]) / max(full[k] - end[k], 1e-6)), 1.0)
        if f < 0.02:
            return None
        lo, hi = b[:2] + (rect[:2] - b[:2]) / f, b[2:] + (rect[2:] - b[2:]) / f
        q = ((t.cells > lo + BOX_MARGIN) & (t.cells < hi - BOX_MARGIN)).all(-1)
        return q if q.any() else None

    def refresh(self, ai, feat, wh, center, side, dyn, reset=None, walls=None) -> np.ndarray:
        """ai (M,) arena (-1: nobody plays in this row, quickexam.py), feat (M, ..) his other inputs, side (M, 5+): the live bounds and is the arena shrinking,
        dyn: gate centres, lever cooldowns, broken crates (get_map_dynamic, a row per player), walls: LiveMap with a row per player (for FIT) -> the GOAL_W inputs"""
        fast = self.rust(walls) if self.ahead is None and feat.dtype == wh.dtype == center.dtype == side.dtype == np.float32 else None
        if fast: return self._refresh_rust(*fast, ai, feat, wh, center, side, dyn, reset, walls)
        M = self.M; mw, sw, pb = dyn; sudden = (side[:, 4] > 0.5) | (np.abs(np.abs(side[:, :4]) - 1) > 1e-3).any(-1) & side[:, :4].any(-1)  # D328: it shrinks, or has shrunk (then the flag is off again); all 0: nobody told (oob_side_277)
        i, g = np.arange(M), np.maximum(self.seen, 0); lv = self.lever[i, g]
        if self.sw is not None: self.goal[(lv >= 0) & (sw[i, np.maximum(lv, 0)] > self.sw[i, np.maximum(lv, 0)] + 1e-3) & (self.seen == LEVER) & (self.goal == LEVER)] = -1  # hit it, done there: what next? Here and not in pay(), which a match never calls (D243)
        if reset is not None:
            self.goal[reset], self.held[reset], self.new[reset] = -1, 0, True
        me = center + feat[:, :2] * wh * 0.5
        foe, there = me + feat[:, O:O + 2] * wh, feat[:, O + 4] > 0.5
        q = feat[:, D:D + 12 * W].reshape(M, 12, W); r = q[..., :2] * wh[:, None]
        may = (q[..., 6] > 0.5) & (q[..., 7] > TAKE); far = np.where(may, np.hypot(r[..., 0], r[..., 1]), 99.0); k = far.argmin(1)
        disc = me + r[np.arange(M), k]; mine = (far.min(1) < 90) & (feat[:, 6] < 0.5); several = mine & (may.sum(1) > 1) & WALKED
        ok, dist, nxt = np.zeros((M, N_GOALS), bool), np.zeros((M, N_GOALS), np.float32), np.zeros((M, N_GOALS, 2), np.float32); at_ = np.zeros((M, N_GOALS, 2), np.float32)
        self.jump[:], self.lever[:], self.crate[:] = False, -1, False
        if self.body:
            from allen_bot.ways import PICKUP, REACH as MEET, Ways
            live = Ways.no_pots(walls); me = me.astype(np.float32); self.then = live, []  # pots are to be slashed: the flag says when. then: for pay()
        for a in np.unique(ai[ai >= 0]):
            t = self.t[a]; m = np.nonzero(ai == a)[0]; c = self.gates.update(t, m, mw, sw, self.new); (i, lines) = t.stand(c, live, m, me[m]) if self.body else (t.cell(c, me[m]), None); f = t.cell(c, foe[m]); j = np.arange(len(m))
            own = t.D[c, i]; calm = there[m] & ~sudden[m]
            if several[m].any():  # D326: of several the one with the shortest walk; no way to any: the nearest as the crow flies
                walk, crow = np.full(len(m), np.inf, np.float32), np.full(len(m), np.inf, np.float32)
                for x in range(12):
                    k = np.nonzero(several[m] & may[m, x])[0]; p = (me[m[k]] + r[m[k], x]).astype(np.float32); z = t.meet(c[k], i[k], live, m[k], p, MEET) if self.body else t.cell(c[k], p); v = far[m[k], x]
                    w = (t.walk(c[k], i[k], live, m[k], me[m[k]], z[:, None], tuple(l[k] for l in lines))[:, 0] if self.body else own[k, z]) + np.hypot(*(p - t.cells[z]).T); b = (w < walk[k]) | (w == walk[k]) & (v < crow[k])
                    walk[k[b]], crow[k[b]], disc[m[k[b]]] = w[b], v[b], p[b]
            to = np.full((len(m), N_GOALS), t.mid); o = np.zeros((len(m), N_GOALS), bool)
            to[:, ENEMY], o[:, ENEMY] = f, there[m]
            to[:, DISC], o[:, DISC] = t.cell(c, disc[m]), mine[m]
            if self.body:
                for g, q_ in ((ENEMY, foe[m]), (DISC, disc[m])):
                    k = np.nonzero(o[:, g])[0]; to[k, g] = t.meet(c[k], i[k], live, m[k], q_[k].astype(np.float32), MEET)
            fast = t.sides(c, i, f, live, me[m], foe[m], self.goal[m] - AWAY, calm, REACH) if self.body and not ONE_AWAY else None  # Speed 22: in Rust
            if fast: to[:, COVER:AWAY_R + 1], o[:, COVER:AWAY_R + 1] = fast
            else:
                his, see, near, fc = t.D[c, f], t.S[c, f], own < REACH, np.linalg.norm(t.cells[None] - foe[m][:, None], axis=-1)
                e, s_ = foe[m] - me[m], t.cells[None] - me[m][:, None]  # how far behind him and how far to the side (left +) a cell is
                behind, left = -(s_ * e[:, None]).sum(-1), e[:, None, 0] * s_[..., 1] - e[:, None, 1] * s_[..., 0]
                wide = np.abs(left) > 0.577 * behind; gone = [own > np.where(self.goal[m] == g, 0.7, 2.0)[:, None] for g in range(AWAY, AWAY_R + 1)]  # chosen, it stays until he is there: in a corner it would come and go. Straight back is 30 degrees to either side, the angled ones reach from there to 90
                back = ((AWAY, np.ones_like(wide)),) if ONE_AWAY else ((AWAY, gone[0] & (behind > 0) & ~wide), (AWAY_L, gone[1] & (behind > 0) & wide & (left > 0)), (AWAY_R, gone[2] & (behind > 0) & wide & (left < 0)))
                for g, s in ((COVER, np.where(near & ~see, own, np.inf)), (SHOT, np.where(near & see & (fc > 6) & (fc < 9), own, np.inf)),
                             *((g, np.where(w & (own < 7) & np.isfinite(his), -his, np.inf)) for g, w in back)):
                    to[:, g] = s.argmin(1); o[:, g] = calm & np.isfinite(s[j, to[:, g]])
            at = t.hits.any(0)
            if at.any():
                to[:, LEVER] = np.where(at, own, np.inf).argmin(1); o[:, LEVER] = ~sudden[m]
            for n in np.nonzero(sudden[m])[0]:
                rect = np.concatenate([center[m[n]] + side[m[n], :2] * wh[m[n]] * 0.5, center[m[n]] + side[m[n], 2:4] * wh[m[n]] * 0.5]); q_ = self._stays(a, t, rect)
                if q_ is not None:
                    to[n, ZONE] = np.where(q_, own[n], np.inf).argmin(); o[n, ZONE] = True
            for k, s in enumerate(t.spots):
                to[:, SPOT + k], o[:, SPOT + k] = s, ~sudden[m]
            d = own[j[:, None], to]; o &= np.isfinite(d); o[:, CENTER] = True  # so there is always one
            at_[m] = t.cells[to]; at_[m, ENEMY], at_[m, DISC] = foe[m], disc[m]
            if self.body: p, kind, d = t.first(c, i, live, m, me[m], to, o, lines); self.then[1].append((t, c, m, to))
            else: p = t.cells[t.way[c[:, None], i[:, None], to]].copy(); kind = t.kind[c[:, None], i[:, None], to]
            self.jump[m] = (kind == JUMP) & o; here = np.full(len(m), -1)
            for s in range(len(t.levers)):
                here = np.where(t.hits[s, i], s, here)
            lv = np.where(kind == AT_LEVER, t.lever[c, i][:, None], -1); lv[:, LEVER] = np.where(here >= 0, here, lv[:, LEVER]); lv = np.where(o, lv, -1); self.lever[m] = lv
            for s, (q_, _) in enumerate(t.levers):
                p[lv == s] = q_
            if self.body:  # and only if he can walk straight there
                q_ = np.stack([foe[m], disc[m]], 1).astype(np.float32); k, g = np.nonzero(o[:, :2] & (kind[:, :2] == 0) & (np.linalg.norm(q_ - me[m][:, None], axis=-1) < LOOK + 1)); straight = np.zeros((len(m), 2), bool); straight[k, g] = t._clear(live, m[k], me[m[k]], q_[k, g], PICKUP)
            for g, q_ in ((ENEMY, foe[m]), (DISC, disc[m])):  # the last bit goes to the thing itself, not to the middle of its cell
                u = straight[:, g] if self.body else (d[:, g] < LOOK) & (kind[:, g] == 0)
                p[u, g] = q_[u]
            if t.crates:
                self.crate[m] = o & ~self.jump[m] & t.crate_ahead(me[m], p, pb[m])
                if self.body: k, g = np.nonzero(o & ~self.jump[m] & ~self.crate[m]); self.crate[m[k], g] = t.crate_touched(me[m[k]], p[k, g], pb[m[k]], walls, live, m[k])
            ok[m], dist[m], nxt[m] = o, np.where(np.isfinite(d), d, 40.0), p
        self.new[:] = False
        if self.ahead is not None: self.ahead.lead(self, me, there, mine, at_, ok, dist, nxt, sw)
        self.me, self.next, self.ok, self.dist = me.astype(np.float32), nxt, ok, dist
        row = np.arange(M); self.ask = (self.goal < 0) | ~ok[row, np.maximum(self.goal, 0)]; self.seen = np.where(self.ask, -1, self.goal)
        # as inputs: directions seen from the line to the enemy, as the moves are
        e = feat[:, O:O + 2] * wh; n = np.linalg.norm(e, axis=-1); u = np.where(((n > 1e-5) & there)[:, None], e / np.maximum(n, 1e-5)[:, None], np.array([1.0, 0.0], np.float32))
        v = nxt - me[:, None]; l = np.linalg.norm(v, axis=-1); v = v / np.maximum(l, 0.5)[..., None]
        out = np.zeros((M, GOAL_W), np.float32); each = out[:, :4 * N_GOALS].reshape(M, N_GOALS, 4)
        each[..., 0] = ok
        each[..., 1], each[..., 2] = (v * u[:, None]).sum(-1) * ok, (u[:, None, 0] * v[..., 1] - u[:, None, 1] * v[..., 0]) * ok
        each[..., 3] = np.minimum(dist, 20.0) / 20.0 * ok
        keep = np.nonzero(~self.ask)[0]
        out[keep, 4 * N_GOALS + self.goal[keep]] = 1.0
        out[:, CHOOSE], out[:, CHOOSE + 1] = self.ask, np.where(self.ask, 0.0, np.minimum(self.held / 60, 1.0))
        out[keep, CHOOSE + 2:CHOOSE + 5] = each[keep, self.goal[keep], 1:]; g = self.goal[keep]
        out[keep, FLAGS], out[keep, FLAGS + 1] = self.jump[keep, g], self.crate[keep, g] | (self.lever[keep, g] >= 0)
        if DASH_FIT and walls is not None:
            v = at_ - me[:, None]; l = np.linalg.norm(v, axis=-1); bent = (dist > 1.15 * l + 1.0) | self.door[ai] & (dist < l - 1.0)  # not the straight way, or through a portal (D318): along the first leg, and all of the route counts
            v = np.where(bent[..., None], nxt - me[:, None], v); l = np.where(bent, dist, l); r, g = np.nonzero(ok); q = v[r, g]; n = np.linalg.norm(q, axis=-1); fit = np.clip((FAR - l) / FAR, -1.0, 1.0).astype(np.float32); k = l[r, g] < FAR + 0.5  # further away it falls short whatever stands in the way
            r, g, q, n = r[k], g[k], q[k], n[k]; fit[r, g] = np.clip((reach(walls, r, me[r], q / np.maximum(n, 1e-3)[:, None]) - l[r, g]) / FAR, -1.0, 1.0); out[:, FIT:] = fit * ok
        self.sw, self.pb = np.array(sw), np.array(pb)
        return out

    def choose(self, choice: np.ndarray) -> None:
        """The net's second output."""
        self.held = np.where(choice == self.seen, self.held + 1, 0); self.goal = np.array(choice)

    def pay(self, now: np.ndarray, sw=None, pb=None) -> np.ndarray:
        """now (M, 2): where he is after the decision -> how much closer to the next point of the route he is, in walks, -1 .. 1.
        The route is that of the place he was shown: the move was chosen together with the new place, so it could not know it yet."""
        i = np.arange(self.M); p = self.next[i, self.seen]
        d = np.linalg.norm(self.me - p, axis=-1) - np.linalg.norm(now - p, axis=-1)
        g = np.maximum(self.seen, 0)
        if self.body:  # how much shorter all of the way there is, not only the line to the next point: with that, to and fro around a corner was paid without end (D272). Before a jump or at a lever: the line
            live, groups = self.then; now = now.astype(np.float32); real = (self.seen >= 0) & ~self.jump[i, g] & (self.lever[i, g] < 0)
            if type(groups) is tuple:  # Speed 32
                ai, c, to = groups; r = np.nonzero(real & (ai >= 0))[0]; groups = []
                if len(r):
                    left, water = self.core.left(live.fast.core, ai[r], r, c[r], to[r, self.seen[r]], now[r]); k = np.isfinite(left) & ~water; d[r[k]] = (self.dist[r, self.seen[r]] - left)[k]
                    groups = [(self.t[a], c[m], m, to[m]) for a in np.unique(ai[r[water]]) for m in (r[water & (ai[r] == a)],)]  # a dash over water on the way: as before
            for t, c, m, to in groups:
                k = np.nonzero(real[m])[0]; r = m[k]
                if len(k):
                    at, lines = t.stand(c[k], live, r, now[r]); z = to[k, self.seen[r]][:, None]; left = t.first(c[k], at, live, r, now[r], z, np.ones(z.shape, bool), lines)[2][:, 0]; y = np.isfinite(left); d[r[y]] = (self.dist[r, self.seen[r]] - left)[y]
        d = np.clip(d / WALK, -1.0, 1.0)
        if sw is not None:  # the lever or crate the way needed: worth a full walk
            lv = self.lever[i, g]; hit = (lv >= 0) & (sw[i, np.maximum(lv, 0)] > self.sw[i, np.maximum(lv, 0)] + 1e-3)
            d = np.where(hit | self.crate[i, g] & (pb.sum(1) > self.pb.sum(1)), 1.0, d)
        off = (self.seen < 0) | (self.seen == ENEMY) & (self.dist[i, ENEMY] < ENEMY_FREE)
        return np.where(off, 0.0, d).astype(np.float32)


def block(logits, obs, xp):
    """Only places there are, and the head start of the current one. xp: torch or numpy."""
    g = obs[:, -GOAL_W:]
    return xp.where(g[:, 0:4 * N_GOALS:4] > 0.5, logits + KEEP * g[:, 4 * N_GOALS:5 * N_GOALS], xp.full_like(logits, -1e8))


def spread(logits, obs):
    """Entropy of the choice without the head start: rewarding variety must not reward changing his mind all the time."""
    import torch
    g = obs[:, -GOAL_W:].to(logits.dtype)
    return torch.distributions.Categorical(logits=logits - KEEP * g[:, 4 * N_GOALS:5 * N_GOALS]).entropy()


def walk_advantage(pay, end, keep: float = 0.5, slid=None, live=None):
    """pay, end (T, B) torch: a move is judged by the pay per decision, of this one and, half as much each, the next ones of the same round; mean 0.
    slid (T, B), D179: he could not steer in this decision, so it counts in full for the move before (a dash is judged by where it ends).
    An average, not a sum (D195): with the sum a dash or a slash was paid for all the decisions it locks him in, a step for two. He dashed and
    slashed without a break and was locked 80% of the time. Twice the average: a steady walk gets what it got before."""
    import torch
    out, x, w = torch.zeros_like(pay), torch.zeros_like(pay[0]), torch.zeros_like(pay[0])
    for t in reversed(range(len(pay))):
        k = (keep if slid is None or t + 1 == len(pay) else torch.where(slid[t + 1], 1.0, keep)) * (~end[t]).float()
        x, w = pay[t] + k * x, 1.0 + k * w
        out[t] = 2.0 * x / w
    return out - (out.mean() if live is None else (out * live).sum() / live.sum().clamp(min=1))  # live (T, B): only these rows are learned from
