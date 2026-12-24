"""mickbot as a training-pool member (`--pool-ckpts ... mickbot`), like `aimbot:1.0`.

The env side is a small diff (see `allen_bot/mick_pool_env.diff`): `_draw_opponents` marks a seat as
mick when the pool samples the `mickbot` entry and calls `driver.new_round(e, s)`; `_tick` excludes mick
seats from the aimbot path and calls `driver.act_into(acts)` every 60 Hz tick.

The driver keeps one MickBot per (env, seat) and feeds it the latest raw obs v2 (277) row plus the env's
shared ZoneNav / walls / live gates + crates, so no per-seat map setup is needed.

Any MickBot-based scripted bot can ride the same driver: `new_round(e, s, kind)` picks the class from
SCRIPT_KINDS (pool member `ScriptOpp("<kind>:1")`), so one driver / one env mask serves every scripted seat.
"""

from __future__ import annotations

import itertools

import numpy as np

from allen_bot.mickbot import MickBot

MICK_SPEC = "mickbot"


def _juker():
    from allen_bot.juker import Juker
    return Juker()


from allen_bot.committers import KINDS as _COMMIT_KINDS  # noqa: E402
from allen_bot.fighters import NAMES as FIGHTERS  # noqa: E402

_seeds = itertools.count()


def _fighter(kind: str):  # D134: allen_bot/fighters.py; every seat its own random stream
    def make():
        from allen_bot.fighters import KINDS
        return KINDS[kind](seed=next(_seeds))
    return make


SCRIPT_KINDS = {"mick": MickBot, "juker": _juker, **_COMMIT_KINDS, **{"f_" + n: _fighter("f_" + n) for n in FIGHTERS}}  # ScriptOpp.kind -> bot factory


class MickDriver:
    default_kind = "mick"

    def __init__(self, env) -> None:
        self.env = env
        if env.zonenav is None or env.raw277 is None:
            raise ValueError("scripted pool seats need the env built with grid_feats + path_feats (zonenav, raw277)")
        self.bots: dict[tuple[int, int], MickBot] = {}
        self.mask = np.zeros((env.N, 6), dtype=bool)
        self._portal_cache: dict[tuple[str, int], list] = {}
        self._dyn = None
        self._dyn_tick = -1
        self._tick = 0

    def _dyn_rows(self, e: int):
        if self._dyn_tick != self._tick:
            mw, _, pb = (np.asarray(x) for x in self.env.vec.get_map_dynamic())
            self._dyn, self._dyn_tick = (mw, pb), self._tick
        mw, pb = self._dyn
        return mw[e], pb[e]

    def new_round(self, e: int, s: int, kind: str | None = None) -> None:
        env = self.env
        kind = kind or self.default_kind
        a = int(env.get_arena_indices()[e])
        mi = env.arena_infos[a]
        bot = self.bots.get((e, s))
        if bot is None or getattr(bot, "_script_kind", None) != kind:
            bot = SCRIPT_KINDS[kind]()
            bot._script_kind = kind
            self.bots[(e, s)] = bot
        bot.bind_env(env.zonenav, a, env.arena_walls[a], mi["size"], mi["center"], lambda e=e: self._dyn_rows(e))
        bot.portals = self._portals(kind, a)
        self.mask[e, s] = True

    def _portals(self, kind: str, a: int) -> list:
        """D86: `bind_env` skips `on_round_start`, which is where these bots read the map's portals (Maze). Without this
        the training copy ignores portals and the tournament copy uses them."""
        if not self.env.arena_infos[a].get("teleportals"):
            return []
        if (kind, a) not in self._portal_cache:
            b = SCRIPT_KINDS[kind]()
            b.on_round_start(self.env.arena_infos[a])
            self._portal_cache[(kind, a)] = list(getattr(b, "portals", []))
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
        for e, s in zip(*np.nonzero(on)):
            acts[e, s] = self.bots[(int(e), int(s))].act(raw[e, s])
