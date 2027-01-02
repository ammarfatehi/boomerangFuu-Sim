"""mickbot as a training-pool member (`--pool-ckpts ... mickbot`), like `aimbot:1.0`.

The env side is a small diff (see `allen_bot/mick_pool_env.diff`): `_draw_opponents` marks a seat as
mick when the pool samples the `mickbot` entry and calls `driver.new_round(e, s)`; `_tick` excludes mick
seats from the aimbot path and calls `driver.act_into(acts)` every 60 Hz tick.

The driver keeps one MickBot per (env, seat) and feeds it the latest raw obs v2 (277) row plus the env's
shared ZoneNav / walls / live gates + crates, so no per-seat map setup is needed.

Any MickBot-based scripted bot can ride the same driver: `new_round(e, s, kind)` picks the class from
SCRIPT_KINDS (pool member `ScriptOpp("<kind>:1")`), so one driver / one env mask serves every scripted seat.

D136: with ALLEN_RUST_BOTS=1 the seats of kind "mick" and "juker" are played by their Rust copy
(`sim_core/src/allen_mick.rs`), all in one call; `test_rust_bots.py` holds it to the Python bots, tick by tick. The
Python bots stay the reference and the default. If the copy can't be trusted here (module without it, mickbot.py /
juker.py edited since the port, numpy 1.x, unknown rounding) the driver says why and uses Python.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from allen_bot.mickbot import RAY_DIRS, MickBot

MICK_SPEC = "mickbot"


def _juker(band: str = ""):
    from allen_bot.juker import Juker
    return Juker(**({"band": float(band)} if band else {}))


BANDS = (5.0, 12.0)  # D225: "jukers" is Juker with another distance every round (his own is 8.4); the env draws it and asks for "juker:7.31"


from allen_bot.committers import KINDS as _COMMIT_KINDS  # noqa: E402
from allen_bot.fighters import NAMES as FIGHTERS  # noqa: E402

_seeds = itertools.count()


def _fighter(kind: str):  # D134: allen_bot/fighters.py; every seat its own random stream
    def make():
        from allen_bot.fighters import KINDS
        return KINDS[kind](seed=next(_seeds))
    return make


SCRIPT_KINDS = {"mick": MickBot, "juker": _juker, **_COMMIT_KINDS, **{"f_" + n: _fighter("f_" + n) for n in FIGHTERS}}  # ScriptOpp.kind -> bot factory

RUST_KINDS = ("mick", "juker")
_told: set[str] = set()


def _rounding() -> tuple[bool, bool]:
    """How this machine's numpy rounds the two results that differ between builds: does np.interp fuse its multiply-add
    (Mac: yes, x86: no), does float64 matrix @ vector (x86 OpenBLAS: yes, Mac Accelerate: no). Everything else the bots
    use has to round the plain way. -> (fma_interp, fma_matvec64); raises RuntimeError if it is neither."""
    if int(np.__version__.split(".")[0]) < 2:
        raise RuntimeError(f"numpy {np.__version__}: the Rust bots follow numpy 2's float32 rules")
    rng = np.random.default_rng(0)

    def fma(a, b, c):
        r = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
        return r.numerator / r.denominator

    f32 = rng.normal(size=(200, 4)).astype(np.float32)
    if not all(np.dot(p[:2], p[2:]) == p[0] * p[2] + p[1] * p[3] for p in f32):
        raise RuntimeError("np.dot of two float32 pairs does not round the plain way")
    for v in f32[:40, :2]:
        if not np.array_equal(RAY_DIRS @ v, RAY_DIRS[:, 0] * v[0] + RAY_DIRS[:, 1] * v[1]):
            raise RuntimeError("float32 matrix @ vector does not round the plain way")

    from allen_bot.juker import DASH_CURVE
    xp, fp = np.linspace(0, 1, 7), DASH_CURVE.astype(float)
    x = rng.uniform(0, 1, 200)
    got = np.interp(x, xp, DASH_CURVE)
    j = np.searchsorted(xp, x, side="right") - 1
    slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
    ways = [slope * (x - xp[j]) + fp[j], np.array([fma(s, d, c) for s, d, c in zip(slope, x - xp[j], fp[j])])]
    interp = [np.array_equal(got, w) for w in ways]

    mat = [True, True]
    for n in range(2, 16):  # the length of a dash that is still to come, in ticks
        M, u = rng.normal(size=(n, 2)), rng.normal(size=2).astype(np.float32)
        g, v = M @ u, u.astype(float)
        mat[0] &= np.array_equal(g, M[:, 0] * v[0] + M[:, 1] * v[1])
        mat[1] &= np.array_equal(g, np.array([fma(a, v[0], b * v[1]) for a, b in M]))
    if sum(interp) != 1 or sum(mat) != 1:
        raise RuntimeError(f"unknown rounding in np.interp ({interp}) or matrix @ vector ({mat})")
    return interp[1], mat[1]


def _source_sha256() -> list[str]:
    here = Path(__file__).parent
    return [hashlib.sha256((here / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in ("mickbot.py", "juker.py")]


def rust_bots(env, unasked: str = "0"):
    """-> `_sim_core.AllenMick` for this env, or None (Python bots): not asked for, or not usable (says why, once). unasked: what counts without ALLEN_RUST_BOTS"""
    if os.environ.get("ALLEN_RUST_BOTS", unasked) != "1":
        return None
    try:
        from bfu_sim import _sim_core
        if not hasattr(_sim_core, "AllenMick"):
            raise RuntimeError("the compiled bfu_sim._sim_core has no AllenMick: rebuild it (maturin develop --release)")
        if _sim_core.AllenMick.source_sha256() != _source_sha256():
            raise RuntimeError("mickbot.py or juker.py changed since the port: update sim_core/src/allen_mick.rs")
        if env.fast is None or getattr(env.zonenav, "_core", None) is not env.fast:
            raise RuntimeError("they need the Rust route inputs (ALLEN_FAST_FEATS)")
        core = _sim_core.AllenMick(env.N, RAY_DIRS, *_rounding())
    except RuntimeError as e:
        if str(e) not in _told:
            _told.add(str(e))
            print(f"ALLEN_RUST_BOTS=1, but {e}. Using the Python Mick and Juker (same play, slower).", file=sys.stderr, flush=True)
        return None
    c = np.ascontiguousarray
    for a, (mi, w) in enumerate(zip(env.arena_infos, env.arena_walls)):
        size, center = np.asarray(mi["size"], np.float32), np.asarray(mi["center"], np.float32)
        ports = _portals_of("mick", mi)
        if [{k: np.asarray(v).tolist() for k, v in p.items()} for p in ports] != [
                {k: np.asarray(v).tolist() for k, v in p.items()} for p in _portals_of("juker", mi)]:
            raise RuntimeError("Mick and Juker read different portals from one map")
        core.add_arena(tuple(size.tolist()), tuple(center.tolist()), float(np.hypot(*size)), c(w.seg_a), c(w.seg_dir), c(w.seg_len), c(w.seg_n),
                       c(w.seg_aabb), c(w.cir_c), c(w.cir_r),
                       [(*(tuple(p[k].tolist()) for k in ("c", "n", "ax")), float(p["hw"]), float(p["hh"]), tuple(p["X"].tolist())) for p in ports])
    return core


def _portals_of(kind: str, map_info: dict) -> list:
    if not map_info.get("teleportals"):
        return []
    b = SCRIPT_KINDS[kind.partition(":")[0]]()
    for x in ("_nav_cache", "_grid_cache", "_walls_cache"):  # only its portals are read, so it does not work out a hundred fields of ways first
        if hasattr(b, x):
            getattr(b, x)[map_info.get("arena_id")] = None
    b.on_round_start(map_info)
    return list(getattr(b, "portals", []))


class MickDriver:
    default_kind = "mick"

    def __init__(self, env) -> None:
        self.env = env
        if env.zonenav is None or env.raw277 is None:
            raise ValueError("scripted pool seats need the env built with grid_feats + path_feats (zonenav, raw277)")
        self.bots: dict[tuple[int, int], MickBot] = {}
        self.rivals: dict = {}  # (env, seat, kind) -> Rival
        self.mask = np.zeros((env.N, 6), dtype=bool)
        self._portal_cache: dict[tuple[str, int], list] = {}
        self._dyn = None
        self._dyn_tick = -1
        self._tick = 0
        self.rust = rust_bots(env)
        self.rust_mask = np.zeros((env.N, 6), dtype=bool)  # the seats of `mask` that the Rust copy plays

    def _dyn_all(self, e: int):
        if self._dyn_tick != self._tick:
            self._dyn, self._dyn_tick = tuple(np.asarray(x) for x in self.env.vec.get_map_dynamic()), self._tick
        return tuple(x[e] for x in self._dyn)

    def _dyn_rows(self, e: int):
        mw, _, pb = self._dyn_all(e)
        return mw, pb

    def new_round(self, e: int, s: int, kind: str | None = None) -> None:
        env = self.env
        kind = kind or self.default_kind
        a = int(env.get_arena_indices()[e])
        self.rust_mask[e, s] = on_rust = self.rust is not None and kind.partition(":")[0] in RUST_KINDS
        if on_rust:
            self.rust.new_round(e, s, kind, a)
            self.bots.pop((e, s), None)
            self.mask[e, s] = True
            return
        mi = env.arena_infos[a]
        if kind.startswith("r_"):  # D146: a submitted bot. Built once per seat, they are slow to load
            from allen_bot.rival import Rival
            bot = self.rivals.get((e, s, kind)) or self.rivals.setdefault((e, s, kind), Rival(kind, next(_seeds)))
            bot._script_kind = kind
            bot.start_round(mi, lambda e=e: self._dyn_all(e), flipped=bool(env.seat_flip[e]))
            self.bots[(e, s)] = bot
            self.mask[e, s] = True
            return
        bot = self.bots.get((e, s))
        if bot is None or getattr(bot, "_script_kind", None) != kind:
            name, _, band = kind.partition(":")
            bot = SCRIPT_KINDS[name](band) if band else SCRIPT_KINDS[name]()
            bot._script_kind = kind
            self.bots[(e, s)] = bot
        bot.bind_env(env.zonenav, a, env.arena_walls[a], mi["size"], mi["center"], lambda e=e: self._dyn_rows(e))
        bot.portals = self._portals(kind, a)
        self.mask[e, s] = True

    def _portals(self, kind: str, a: int) -> list:
        """D86: `bind_env` skips `on_round_start`, which is where these bots read the map's portals (Maze). Without this
        the training copy ignores portals and the tournament copy uses them."""
        if (kind, a) not in self._portal_cache:
            self._portal_cache[(kind, a)] = _portals_of(kind, self.env.arena_infos[a])
        return self._portal_cache[(kind, a)]

    def clear(self, e: int, s: int) -> None:
        self.mask[e, s] = False

    def act_into(self, acts: np.ndarray, held: np.ndarray | None = None) -> None:
        """acts (N, 6, 5): fill every scripted seat for this tick."""
        self._tick += 1
        if not self.mask.any():
            return
        raw = self.env._raw277_next
        on = self.mask & self.env.seat_alive
        if held is not None:
            on[held] = False
        if self.rust is not None:
            r = on & self.rust_mask
            if r.any():
                mw, _, pb = self.env.vec.get_map_dynamic()
                self.rust.act_into(self.env.fast, np.ascontiguousarray(raw, np.float32), r, mw, pb, acts)
                on &= ~r
        for e, s in zip(*np.nonzero(on)):
            acts[e, s] = self.bots[(int(e), int(s))].act(raw[e, s])
