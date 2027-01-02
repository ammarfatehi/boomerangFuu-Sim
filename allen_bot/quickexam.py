"""The exam, fast: python -m allen_bot.quickexam NET[@g] [NET ...] [--vs ammar,chiraag,ian] [--rounds 48] [--procs N] [--seed S] [--json FILE]

NET: a checkpoint .pt or weights .npz; it plays sampled, as in a match (@g: its best move always). --vs: submitted bots of the field folder (FLD, ~/bfu-field) by name or owner,
mick, juker, and any of our own nets by path, so nets can also play each other. `mickcheese.py` and `field_eval.py` use this too (ALLEN_OLD_EXAM=1: their old way).

The rounds are those of the tournament harness (`SimBackend.play_round`): same maps, seats, start positions, rules and dice, and a round goes on for 1.45 s after the last death,
so two bots can still both die. The harness plays one match after the other and our bot thinks for one row at a time in numpy, which was two thirds of an exam. Here a process plays
many matches in lock-step: the inputs of all our seats come from the Rust code training uses, in one call, and every net answers for all its seats at once. Mick and Juker are the compiled ones of
training, all their seats in one call as well (ALLEN_RUST_BOTS=0: the Python ones). The submitted bots run
as they are, one object a match, and are now most of what is left. A process takes the rounds of one pairing after the other, so that its matches side by side are played by
the same two nets and each net answers for many rows at once: mixed, every opponent had one row, and scoring against 48 nets cost three times as much. Everything is loaded once and shared by forked processes. The net's answers differ from the match bot's in the last
digits (1e-5 in a logit), so once in a great while a move, and with it the round, may fall differently; --exact plays the match bot's own net (`test_quickexam.py`)."""
from __future__ import annotations

import os
import sys

for _k, _v in dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", RAYON_NUM_THREADS="1", BFU_SERIAL="1").items():
    if __name__ == "__main__":
        os.environ[_k] = _v

import argparse
import functools
import hashlib
import json
import math
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from allen_bot.dashright import ENDING, DashRight

MAPS = ["rooms", "maze", "enclosed", "square", "temple", "pinball"]
SLOTS = 128  # matches side by side in one process
LONE = 16  # of them with a bot that plays alone: each needs an object of its own (17 MB for some), and gains nothing from company
CAP = 5400  # ticks, as SimBackend
RUST_KINDS = "mick", "juker"  # bots with a compiled copy (sim_core/src/allen_mick.rs)


def numbers_on(maps: str, n: int) -> list[int]:
    """The numbers of the first n rounds that are on these maps ("" = all six): a round's number says its map, its seat and its dice, so these are rounds of the six-map exam, not new ones"""
    want = [m.strip().partition("~")[0] for m in maps.split(",") if m.strip()] or MAPS  # maze~1, a start for practice, is scored as its map
    if odd := set(want) - set(MAPS):
        raise SystemExit(f"--maps {', '.join(sorted(odd))}: the exam has {', '.join(MAPS)}")
    return [k for k in range(n * len(MAPS) * 2) if MAPS[(k // 2) % len(MAPS)] in want][:n]


UNIT = int(os.environ.get("ALLEN_EXAM_UNIT", "8"))  # Mac: rows from which on the nets' dense layers use Apple's matrix unit, where it gives the same bits; 0: never
PARTS = [f"actor_enc.{k}" for k in ("map_truth", "dash_clock", "disc_way", "seat_input", "push_input", "edge_input", "shield_input", "body_route", "nav_input", "map_input", "change_input", "portal_foe", "style_gate.weight")]
F32 = np.float32


def available() -> bool:
    """Can this machine and this build of the simulator do it? (No on Windows: it has no fork. The old way of the exams still works there.)"""
    from allen_bot import fastfeat
    from bfu_sim import _sim_core
    return hasattr(os, "fork") and hasattr(_sim_core, "exam_step") and hasattr(_sim_core, "AllenNet") and fastfeat.available()


# ---------------------------------------------------------------------------------------------------------------- maps
class World:
    """What all matches share: the six maps, and one simulator environment per match and map."""

    def __init__(self) -> None:
        from allen_bot import keep
        keep.install()  # Speed 34
        from tournament.backends import SimBackend
        from training.map_info import build_map_info
        from allen_bot.field_eval import sd_backend
        self.be = sd_backend(SimBackend(record_replays=False))
        self.free: dict[int, list] = {a: [] for a in range(len(MAPS))}
        self.spots: dict = {}  # where the players of a round start, by map and seed
        self.info = []
        for a in range(len(MAPS)):
            e = self._new(a)
            self.info.append(build_map_info(e._arenas_dict[MAPS[a]], e._constants_dict))
            self.free[a].append(e)
        self.copy = [pickle.dumps(mi) for mi in self.info]
        self.wh = np.asarray([[float(v) for v in mi["size"]] for mi in self.info], F32)
        self.mid = np.asarray([[float(v) for v in mi["center"]] for mi in self.info], F32)

    @functools.cached_property
    def walls(self) -> list:
        from allen_bot.physics import ArenaWalls
        return [ArenaWalls.from_map_info(mi) for mi in self.info]

    def _new(self, a: int):
        e = self.be._env_cls(arena_id=MAPS[a], active_players=2, powerups_enabled=False, combat_delay_at_start_s=self.be.combat_delay, obs_version=2)
        if hasattr(e, "_jitter_spawns"):
            e._jitter_spawns = functools.partial(self._spots, e, e._jitter_spawns)
        return e

    def _spots(self, e, work_out, radius: float, obs: np.ndarray) -> np.ndarray:
        """The start positions of a round: 12 ms of Python to work out, and every pairing plays the same rounds (Speed 35)"""
        key = e.arena_id, e._seed, e.active_players, radius
        if key not in self.spots:
            obs = work_out(radius, obs)
            self.spots[key] = [(int(p["id"]), {"x": float(p["x"]), "y": float(p["y"])}) for p in e._sim.get_snapshot()["players"] if p.get("alive")]
            return obs
        for i, at in self.spots[key]:
            e._sim.set_player_state(i, at)
        return np.asarray(e._sim.get_observations_version(e.obs_version))

    def tell(self, bot, dice: int, a: int) -> None:
        """The start of a round for a bot that plays alone, as SimBackend does it. Every bot gets its own copy of the map (pickle: a tenth of the time of deepcopy)."""
        from tournament.backends import _reset_agent
        _reset_agent(bot, dice)
        if callable(getattr(bot, "on_round_start", None)):
            bot.on_round_start(pickle.loads(self.copy[a]))

    @functools.cache
    def maps(self):
        from allen_bot.mapgrid import MapGrid
        from allen_bot.maptruth import floor_infos
        return MapGrid([*self.info, *floor_infos(self.info)])  # as in training: map a + 6 = map a with the hazards of map_truth

    @functools.cache
    def routes(self):
        from allen_bot import fastfeat
        from allen_bot.zonenav import true_routes
        self.nav = fastfeat.FastZoneNav([*self.info, *true_routes(self.info)])
        return fastfeat.make(self.maps(), self.nav)

    def start(self, a: int, seed: int, shields: list = ()):
        """A match at its first tick -> (env, obs (6, 277)). The options of SimBackend.play_round."""
        e = self.free[a].pop() if self.free[a] else self._new(a)
        e.reset(seed=seed, options={"arena_id": MAPS[a], "active_players": 2, "powerups_enabled": False, "record_replay": False, "spawn_jitter": self.be.spawn_jitter,
                                    "absent_seats": [], "shield_seats": list(shields), "round_end_delay_s": 1.45})
        return e, np.asarray(e._sim.get_observations_version(2), F32)


# ---------------------------------------------------------------------------------------------------------------- our bot, for all matches at once
def unit(net, pictures: bool = False) -> None:
    """Apple's matrix unit for a net, only as far as it gives the same bits: a round must not depend on how many are played beside it"""
    if UNIT and hasattr(net, "SAME"):
        net.blas(UNIT, pictures, True)


class Net:
    """The net of one of our bots: inputs of many rows -> what it would do. One with parts that are not written here (NotImplementedError) plays as an ordinary bot."""

    def __init__(self, path: str, greedy: bool, exact: bool = False) -> None:
        from allen_bot import fastbot, fastfeat, submission_v2 as S
        b = self.b = S.AllenBotV2(path, greedy=greedy)
        odd = fastbot.odd_parts(b)
        self.old = not b.menu  # before D119: four outputs (direction, throw, slash, dash) in place of the menu, no recall inputs, cooldowns as shown
        parts = b.rec is None and b.fe.fix is None and not b.core and b.toggle is None and not b.rel and "actor_enc.aim_lock" not in b.w if self.old else b.rec is not None and b.fe.fix is not None
        if odd or not (parts and b.grid and b.oob and b.path_w == 5) or not fastfeat.available():
            raise NotImplementedError(f"{path}: {', '.join(odd) or 'older inputs'}")
        self.flags = dict(ready=b.fe.ready, kill=b.fe.want_kill, fight=b.fe.fight_in)
        self.net, b.fast = None if exact else fastbot.allen_net(b), None
        self.core = b.w["actor_enc.core.out.weight"].shape[0] if b.core else 0
        self.router = fastbot.allen_net(b, own=True) if b._own and not exact else None  # Speed 15: places to walk to (goals.py), chosen by its second output or by a net of its own
        self.memory = self.core + (b._own[0]["actor_enc.core.out.weight"].shape[0] if b._own and "actor_enc.core.out.weight" in b._own[0] else 0)  # the router's behind its own
        self.has = [k in b.w for k in PARTS] + [b.dash_ahead, b.goals_on]
        self.team = f"alone {id(self)}"
        if not exact:
            unit(self.net)
            unit(self.router)
            said = None if b.seer is None else hashlib.sha1(b"".join(k.encode() + np.asarray(b.seer[k]).tobytes() for k in sorted(b.seer))).digest()
            # Nets for which this is the same are asked together: all but the sums is done once for all their rows
            self.team = hashlib.sha1(repr((self.old, None if b._obs_mask is None else b._obs_mask.tobytes(), b.rel, *self.has, *[f"actor_enc.{k}" in b.w for k in ("lock", "no_slash", "aim_lock", "two_step", "keep", "style_gate.weight")],
                                           said, [b.w[f"actor_heads.{k}.bias"].shape[0] for k in range(1, 4)], self.router is None)).encode()).hexdigest()

    def logits(self, f: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """f (R, inputs), state (2, R, memory) -> the 53 moves (R, 53), new state, the places (R, N_GOALS) of a net that chooses where to walk. An old net: its four outputs side by side (R, 23)"""
        b, m = self.b, self.core
        if self.net is not None:
            z, new, to = together([self], [len(f)], f, [state])
            return z, new[0], to
        out, to, state = [], [], state.copy()  # the match bot's own net, row by row
        for i, x in enumerate(f):
            b._hc = (state[0, i, :m], state[1, i, :m]) if b.core else None
            b._hc_place = (state[0, i, m:], state[1, i, m:]) if self.memory > m else None
            z = b.logits_from_features(x)
            out.append(np.concatenate(z) if self.old else z[0])
            to.append(z[1])
            if b.core:
                state[0, i, :m], state[1, i, :m] = b._hc
            if self.memory > m:
                state[0, i, m:], state[1, i, m:] = b._hc_place
        return np.stack(out), state, np.stack(to) if b.goals_on else None


def together(nets: list[Net], ends: list[int], f: np.ndarray, states: list) -> tuple[np.ndarray, list, np.ndarray | None]:
    """`Net.logits` of several nets of one team, each with its own rows of f (the n-th up to ends[n]) -> moves, what each remembers, places. What is worked out before and after the
    sums took as long as the sums when every net did it for its own few rows (Speed 35)"""
    from allen_bot.fastbot import extras
    from allen_bot.goals import N_GOALS, block as only_there
    from allen_bot.stylein import mix_heads, style_of
    from allen_bot.submission_v2 import MENU_NVEC, block_np, keep_or_stop, two_step
    b, s, Z, news, T = nets[0].b, 0, [], [], []
    seen = f if b._obs_mask is None else np.ascontiguousarray(f * b._obs_mask, F32)  # only the net itself does not see them, the rules of the menu do
    more = extras(b, seen)
    for q, e, state in zip(nets, ends, states):
        m, gate, w = q.core, q.b.w.get("actor_enc.style_gate.weight"), q.b.w["actor_heads.0.bias"].shape[0]  # gate: D255, stored turned round
        out, new = q.net.run(seen[s:e], more[s:e], np.ascontiguousarray(state[:, :, :m]) if q.b.core else None)
        new = state if new is None else new
        if q.router is not None:
            to, kept = q.router.run(seen[s:e], more[s:e], np.ascontiguousarray(state[:, :, m:]) if q.memory > m else None)
            T.append(to)
            new = new if kept is None else np.concatenate([np.asarray(new)[:, :, :m], kept], -1)
        elif b.goals_on:
            T.append(out[:, w:w + N_GOALS])
        Z.append(out if gate is None else np.concatenate([mix_heads(out[:, :w], style_of(f[s:e]), gate.T, np), out[:, w:]], -1))
        news.append(new)
        s = e
    out = Z[0] if len(Z) == 1 else np.concatenate(Z)
    if nets[0].old:
        return out, news, None
    to = only_there(T[0] if len(T) == 1 else np.concatenate(T), f, np) if T else None
    n, w0 = MENU_NVEC[0], out.shape[1] - sum(b.w[f"actor_heads.{k}.bias"].shape[0] for k in range(1, 4))
    z = block_np(out[:, :n], f, "actor_enc.lock" in b.w, "actor_enc.no_slash" in b.w, "actor_enc.aim_lock" in b.w)
    if "actor_enc.two_step" in b.w:
        z = two_step(np.concatenate([z, out[:, n:w0]], -1), np)
    if "actor_enc.keep" in b.w:
        z = keep_or_stop(z, f, out[:, w0], out[:, w0 + b.w["actor_heads.1.bias"].shape[0]], np)
    return z, news, to


class Seats:
    """AllenBotV2 for `n` seats at once, whichever of our nets sits there: the inputs of all of them in one call, then every net for its own rows. old: the seats of the nets from before the menu."""

    def __init__(self, world: World, n: int, flags: dict, old: bool = False) -> None:
        from allen_bot import fastinputs
        from allen_bot.fastpath import attach
        from allen_bot.features import FeatureExtractor
        from allen_bot.livemap import LiveMap
        from allen_bot.recall import RecallTracker
        self.world, self.n, self.old = world, n, old
        self.fe, self.fast = FeatureExtractor(num_agents=n, frame_skip=2, oob=True, fix=not old, **flags), world.routes()
        self.rec, self.live = (None, None) if old else (RecallTracker(n, 2 / 60.0), attach(LiveMap(world.info, n)))
        fastinputs.attach(self.fe, self.rec, self.live, world.walls)
        self.truth = None  # maptruth.py, when a net asks
        self.net: list[Net | None] = [None] * n
        self.has = np.zeros((len(PARTS) + 2, n), bool)  # which of PARTS the net of a seat has, then dash_ahead and goals_on
        self.kind, self.kinds = np.zeros(n, np.int64), []  # the net of a seat by number, the nets of one team next to each other
        self.state = np.zeros((2, n, 0), F32)  # what the net of a seat remembers; one with a small memory leaves the rest empty
        self.held, self.greedy, self.fresh = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        self.hold, self.hold_left, self.hold_dir = np.ones(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.dice, self.at = np.zeros((n, CAP // 2 + 1, 4), F32), np.zeros(n, np.int64)
        self.seq = np.zeros((2, n, 5), F32)
        self.free = list(range(n))[::-1]
        self.style = None  # D255: (n, STYLE_W), what each seat is told about its enemy
        self.nav = None  # D286, when a net asks
        self.index = None  # D308, when a net asks
        self.mouths = None  # D318, when a net asks
        self.places: dict = {}  # Speed 15: the places of the seats whose nets choose where to walk (goals.Goals), with and without D272's body

    def ways(self, net: Net):
        """The places for the seats of this net; its tables are there before the processes part"""
        from allen_bot import goals
        body = "actor_enc.body_route" in net.b.w
        goals.FROM_DISK = os.environ.get("ALLEN_KEPT") != "0"
        if "actor_enc.nav_input" in net.b.w and self.nav is None:
            from allen_bot.navigator import Navigator
            self.nav = Navigator(self.world.info, self.n)
            from allen_bot.autorouter import the_router
            unit(the_router().net, True)
        if net.b.goals_on and body not in self.places:
            self.places[body] = goals.Goals(self.world.info, self.n, body=body)

    def start(self, net: Net, seed: int, style: np.ndarray | None = None) -> int:
        """AllenBotV2.reset and on_round_start, for a seat that is free -> its row"""
        i = self.free.pop()
        self.net[i], self.greedy[i], self.hold[i] = net, net.b.greedy, net.b.move_hold
        if net.memory > self.state.shape[2]:
            self.state = np.concatenate([self.state, np.zeros((2, self.n, net.memory - self.state.shape[2]), F32)], -1)
        self.state[:, i] = 0.0
        self.fresh[i], self.held[i], self.hold_left[i], self.hold_dir[i], self.at[i] = True, False, 0, 0, 0
        self.has[:, i] = net.has
        if net not in self.kinds:
            was = self.kinds
            self.kinds = sorted(was + [net], key=lambda q: q.team)
            self.kind[:] = np.array([self.kinds.index(q) for q in was] or [0])[self.kind]
        self.kind[i] = self.kinds.index(net)
        if style is not None or self.style is not None:
            from allen_bot.stylein import STYLE_W
            self.style = np.zeros((self.n, STYLE_W), F32) if self.style is None else self.style
            self.style[i] = 0.0 if style is None else style
        if not net.b.greedy:  # four draws a decision, one per output; with the menu the last three have nothing to choose
            self.dice[i] = np.random.default_rng(seed).random(self.dice[i].size).reshape(-1, 4)
        return i

    def _draw(self, r: np.ndarray, z: np.ndarray, k: int) -> np.ndarray:
        """Output k of the nets of rows r: its best choice, or one by its chances, as AllenBotV2._decide"""
        cdf = np.cumsum(np.exp(z - z.max(-1, keepdims=True)), -1)
        return np.where(self.greedy[r], z.argmax(-1), np.minimum((cdf <= (self.dice[r, self.at[r], k] * cdf[:, -1])[:, None]).sum(-1), z.shape[1] - 1))

    def decide(self, r: np.ndarray, ai: np.ndarray, raw: np.ndarray, mw, sw, pb, shields: np.ndarray | None = None, moving: np.ndarray | None = None) -> None:
        """Rows r (R,) play, each on map ai (R,), sees raw (R, 277), gates mw, switches sw, broken pots pb, who has a shield (R, 6), how long the walls still move (R,) -> self.seq, their buttons for the next two ticks."""
        from allen_bot.features import adapt_obs_277, oob_side_277, put_seat, put_shield
        from allen_bot.submission_v2 import DIRS, NVEC, V2_ENEMY_OFF, decode_menu, holding, walk_on
        order = np.argsort(self.kind[r], kind="stable")  # the rows of a net next to each other, and the nets of a team: then each gets its piece without a copy
        r, ai, raw, mw, sw, pb, shields, moving = (None if x is None else x[order] for x in (r, ai, raw, mw, sw, pb, shields, moving))
        W, n, raw = self.world, self.n, np.nan_to_num(raw)
        seen = adapt_obs_277(raw)

        def full(x):
            y = np.zeros((n,) + x.shape[1:], x.dtype)
            y[r] = x
            return y
        on = np.zeros(n, bool)
        on[r] = True
        if self.fresh.any() and not self.old:
            self.rec.reset(self.fresh)
        a = full(ai)
        map_truth, dash_clock, disc_way, seat_input, push_input, edge_input, shield_input, body_route, nav_input, map_input, change_input, portal_foe, style_gate, dash, goes = self.has[:, r]
        mapped = map_truth  # D243
        if mapped.any():
            from allen_bot.maptruth import RAYS, MapTruth, put_edge
            self.truth = self.truth or MapTruth(W.info, n, fast=True)
            seen = seen.copy()
            seen[mapped, RAYS] = self.truth.rays(a, full(seen), full(mw), full(pb), full(mapped))[r[mapped]]
        feat = self.fe.transform(np.clip(np.nan_to_num(full(seen), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0), W.wh[a], alive_mask=on, reset_mask=self.fresh,
                                 arena_walls=W.walls if self.old else self.live.sync(a, full(mw), full(pb)), arena_indices=a if self.old else np.arange(n), arena_centers=W.mid[a],
                                 oob_side=full(oob_side_277(raw)), recall=self.rec, held=self.held,
                                 dash_clock=full(dash_clock), true_clocks=full(mapped))
        if mapped.any():
            feat[r[mapped]] = put_edge(feat[r[mapped]], seen[mapped], oob_side_277(raw)[mapped], W.wh[ai[mapped]])
        told = disc_way
        if told.any():
            from allen_bot.discway import put_way
            q = r[told]
            feat[q] = put_way(feat[q], seen[told], W.nav, ai[told], self.live, q, W.wh[ai[told]], W.mid[ai[told]], pb[told], mw[told])
        new, self.fresh, told = self.fresh, np.zeros(n, bool), seat_input
        if told.any():
            feat[r[told]] = put_seat(feat[r[told]], seen[told])
        told = push_input
        if told.any():
            from allen_bot.pushes import free_border, put_push
            q = r[told]
            feat[q] = put_push(feat[q], seen[told], oob_side_277(raw)[told], self.live, q, W.wh[ai[told]], W.mid[ai[told]], free_border(W.info)[ai[told]])
        see, line = None, seen
        if portal_foe.any():  # D318
            from allen_bot.beyond import look, mouths
            self.mouths = mouths(W.info) if self.mouths is None else self.mouths
            see = look(self.mouths, full(seen), a, W.wh[a], W.mid[a], self.live, np.arange(n), full(portal_foe), full(disc_way))
            line = seen if see is None else see.raw(full(seen))[r]
        told = edge_input
        if told.any():
            from allen_bot.edges import put_edges
            from allen_bot.pushes import free_border
            q = r[told]
            feat[q] = put_edges(feat[q], line[told], oob_side_277(raw)[told], self.live, q, W.wh[ai[told]], W.mid[ai[told]], free_border(W.info)[ai[told]])
        told = map_input
        if told.any():
            from allen_bot.mapindex import INDEX_AT, INDEX_W, index_rows
            self.index = index_rows(W.info) if self.index is None else self.index
            feat[r[told], INDEX_AT:INDEX_AT + INDEX_W] = self.index[ai[told]]
        told = change_input
        if told.any():
            from allen_bot.mapchange import put_change
            feat[r[told]] = put_change(feat[r[told]], moving[told])
        told = shield_input
        if told.any():
            feat[r[told]] = put_shield(feat[r[told]], seen[told], np.zeros((int(told.sum()), 6), bool) if shields is None else shields[told])
        at = ai + len(W.info) * mapped
        from allen_bot import fastfeat
        arrow, told = self.fast.route(at, raw, None, pb, mw, 1, True, *fastfeat.portal())[0], body_route
        if told.any():
            from allen_bot.bodyroute import put_route
            arrow = np.array(arrow)
            arrow[told] = put_route(arrow[told], raw[told], W.nav, ai[told], self.live, r[told], pb[told], mw[told])
        f = np.concatenate([feat[r], self.fast.grid(at, raw, mw, sw, pb), arrow] + ([] if self.old else [self.fe.rec_out[r]]), -1)
        told = nav_input
        if self.nav is not None:  # D286, last: the router reads all the others
            f = self.nav.put(full(f), full(told), a, W.wh[a], W.mid[a], full(np.nan_to_num(oob_side_277(raw))), (full(mw), full(sw), full(pb)), new, self.live, False, see, self.fe.fight_in)[r]
        elif see is not None:
            f = see.put(full(f), self.fe.fight_in)[r]
        if self.style is not None:
            from allen_bot.stylein import style_of
            told = style_gate
            style_of(f)[told] = self.style[r[told]]
        to = {}
        if dash.any():  # D175
            from allen_bot.dashahead import inputs
            ahead = inputs(self.live, full(f), full(seen), W.wh[a], W.mid[a], full(dash))[r]
        for body, g in self.places.items():  # D177: where each place is from here, and the next step on the way
            mine = goes & (body_route == body)
            to[body] = g.refresh(np.where(full(mine), a, -1), feat, W.wh[a], W.mid[a], full(np.nan_to_num(oob_side_277(raw))), (full(mw), full(sw), full(pb)), reset=new, walls=self.live)[r]
        z, go, kind = np.empty((len(r), sum(NVEC) if self.old else 53), F32), np.full(n, -1), self.kind[r]
        cut = [0, *(np.flatnonzero(np.diff(kind)) + 1).tolist(), len(r)]
        teams: list[list] = []  # (net, its rows from, to), the nets of a team side by side
        for s, e in zip(cut, cut[1:]):
            net = self.kinds[kind[s]]
            if not teams or teams[-1][0][0].team != net.team:
                teams.append([])
            teams[-1].append((net, s, e))
        for team in teams:
            net, s0 = team[0][0], team[0][1]
            js = slice(s0, team[-1][2])
            x = [f[js]] + ([ahead[js]] if net.b.dash_ahead else []) + ([to["actor_enc.body_route" in net.b.w][js]] if net.b.goals_on else [])
            x, states = x[0] if len(x) == 1 else np.concatenate(x, -1), [self.state[:, r[s:e], :q.memory] for q, s, e in team]
            if net.net is None:
                z[js], new, there = net.logits(x, states[0])
                news = [new]
            else:
                z[js], news, there = together([q for q, _, _ in team], [e - s0 for _, _, e in team], x, states)
            for (q, s, e), new in zip(team, news):
                self.state[:, r[s:e], :q.memory] = new
            if there is not None:
                go[r[js]] = self._draw(r[js], there, 1)
        for body, g in self.places.items():  # the others keep what they have
            g.choose(np.where((go >= 0) & (full(body_route) == body), go, g.goal))  # go: of seats that play now
        # AllenBotV2._decide
        moves = [self._draw(r, x, k) for k, x in enumerate(np.split(z, np.cumsum(NVEC)[:-1], -1))] if self.old else [self._draw(r, z, 0)]
        move = moves[0]
        self.at[r] += 1
        if self.old:
            going = self.hold_left[r] > 0
            move = np.where(going, self.hold_dir[r], move)
            self.hold_dir[r], self.hold_left[r] = move, np.where(going, self.hold_left[r] - 1, self.hold[r] - 1)
        else:
            move, self.hold_dir[r], self.hold_left[r], _ = walk_on(move, z, self.hold_dir[r], self.hold_left[r], self.hold[r])
        if self.old:
            self.seq[:, r] = np.concatenate([DIRS[move], np.stack(moves[1:], -1)], -1)
            return
        e = seen[:, V2_ENEMY_OFF:V2_ENEMY_OFF + 5]; to = e[:, :2] * W.wh[ai] * (e[:, 4:5] > 0.5)  # the moves are angles from this line
        self.seq[:, r], self.held[r] = decode_menu(move, to if see is None else see.line(full(to))[r], 2, holding(f)[0])  # worked out as the match bot does, to the last bit: a round soon becomes another one


# ---------------------------------------------------------------------------------------------------------------- the matches
class Slot:
    __slots__ = ("job", "env", "obs", "map", "seats", "alive", "ticks", "last_death", "cause", "winner", "bots", "rows", "halls", "rust")


class Table:
    """Plays matches side by side in this process. who: {name: ("net", npz, greedy) | ("bot", spec)}."""

    def __init__(self, who: dict, slots: int = SLOTS, exact: bool = False, shield: str | None = None) -> None:
        self.styles = None  # D255: (stylein.Bank, tell the counts of another bot instead)
        self.who, self.n, self.exact, self.shield = who, slots, exact, shield  # shield: "me" or "him" starts every round with one (D240)
        self.world = World()
        self.right = DashRight(slots, 2) if any(k.endswith(ENDING) for k in who) else None  # D275: bots that dash where they mean to
        self.nets: dict[str, Net | None] = {}
        self.all: Seats | None = None  # the seats our nets play from
        self.old: Seats | None = None  # and those from before the menu, which see less
        self.shelf: dict[str, list] = {}  # bots whose match is over, for the next one
        self.compiled = {k for k, v in who.items() if v[0] == "bot" and v[1] in RUST_KINDS}  # Speed 20: Mick and Juker as in training, all their seats in one call
        self.rust = self._rust() if self.compiled else None
        if self.rust is None:
            self.compiled = set()
        self.first: dict[str, object] = {}  # of every bot the first object that was made

    def _rust(self):
        """Their compiled copy, or None (ALLEN_RUST_BOTS=0, or it cannot be used: mick_pool says why)"""
        from allen_bot.mick_pool import rust_bots
        fast = self.world.routes()
        return rust_bots(SimpleNamespace(N=self.n, fast=fast, zonenav=self.world.nav, arena_infos=self.world.info, arena_walls=self.world.walls), unasked="1")

    def _net(self, name: str) -> Net | None:
        """None: this one plays alone, one row at a time."""
        if name not in self.nets:
            kind, spec, *greedy = self.who[name]
            q = None
            if kind == "net":
                try:
                    q = Net(spec, bool(greedy and greedy[0]), self.exact)
                    if q.old and self.old is None:
                        self.old = Seats(self.world, 2 * self.n, q.flags, old=True)
                    if not q.old and self.all is None:
                        self.flags, self.all = q.flags, Seats(self.world, 2 * self.n, q.flags)
                    if not q.old:
                        self.all.ways(q)
                    if not q.old and q.flags != self.flags:
                        raise NotImplementedError(f"{name}: other inputs than the first net")
                except NotImplementedError as why:
                    print(f"quickexam: plays one row at a time ({why})", flush=True)
                    q = None
            self.nets[name] = q
        return self.nets[name]

    def _told(self, foe: str, seed: int) -> np.ndarray | None:
        """D255: how this enemy plays, by the file of --style; a bot that is not in it is an error, not a stranger. None: nothing is told"""
        if self.styles is None:
            return None
        bank, other = self.styles
        foe = foe.removesuffix(ENDING).split("@")[0].lower()
        if foe not in bank.at:
            raise ValueError(f"--style has nothing on {foe}")
        return bank.draw((bank.at[foe] + (len(bank.v) // 2 if other else 0)) % len(bank.v), np.random.default_rng([seed, 255]))

    def alone(self, job) -> bool:
        return any(x not in self.compiled and self._net(x) is None for x in job[:2])

    def _bot(self, name: str, seed: int):
        from allen_bot import field_eval
        from training.agents import agent_obs_version
        if self.shelf.get(name):
            return self.shelf[name].pop()
        kind, spec, *greedy = self.who[name]
        if kind == "net":
            from allen_bot.fastpath import whole_process
            whole_process()
        bot = field_eval._make(spec, seed, bool(greedy and greedy[0]))
        if agent_obs_version(bot) != 2:
            raise SystemExit(f"{name}: it reads another version of the inputs, and the quick exam shows version 2 only (field_eval plays it right)")
        first = self.first.setdefault(name, bot)
        if first is not bot and type(bot).__module__ in ("allen_bot.mickbot", "allen_bot.juker"):  # the ways through a map (.3 s each) are worked out once, by the first one and before the processes part
            bot._nav_cache, bot._grid_cache, bot._walls_cache = first._nav_cache, first._grid_cache, first._walls_cache
        return bot

    def warm(self, jobs: list) -> None:
        """Before the processes part: our nets' inputs, and each submitted bot made and shown the maps."""
        for name in dict.fromkeys(x for j in jobs for x in j[:2]):
            if name not in self.compiled and self._net(name) is None:
                bot = self._bot(name, 1)
                for a in range(len(MAPS)):
                    self.world.tell(bot, 1, a)
                self.shelf.setdefault(name, []).append(bot)

    def _start(self, i: int, job) -> Slot:
        a, b, k, seed = job
        s = Slot()
        s.job, s.map, s.ticks, s.last_death, s.cause, s.winner = job, (k // 2) % len(MAPS), 0, 0, [None, None], None
        s.seats, s.alive = ((a, b) if k % 2 == 0 else (b, a)), [True, True]
        if self.right is not None:
            self.right.reset(i)
        s.env, s.obs = self.world.start(s.map, seed, [] if self.shield is None else [k % 2 if self.shield == "me" else 1 - k % 2])
        s.bots, s.rows, s.halls, s.rust = [None, None], [None, None], [None, None], [False, False]
        rng = np.random.default_rng(seed + 17)
        for seat, name in enumerate(s.seats):
            dice, own = int(rng.integers(0, 2**31 - 1)), seed if seat == k % 2 else seed + 101
            if name in self.compiled:
                self.rust.new_round(i, seat, self.who[name][1], s.map)
                s.rust[seat] = True
                continue
            q = self._net(name)
            if q is None:
                bot = s.bots[seat] = self._bot(name, own)
                if self.styles is not None and "actor_enc.style_gate.weight" in getattr(bot, "w", {}):
                    raise ValueError(f"{name} plays one row at a time, and there nobody tells it how the enemy plays")
                if self.who[name][0] == "net":
                    bot.seed = own
                self.world.tell(bot, dice, s.map)
            else:
                s.halls[seat] = self.old if q.old else self.all
                s.rows[seat] = s.halls[seat].start(q, own, self._told(s.seats[1 - seat], seed) if "actor_enc.style_gate.weight" in q.b.w else None)
        return s

    def play(self, take):
        """take() -> the next job (a, b, k, seed) or None. Yields (job, winner's seat or None, cause of death per seat, ticks)."""
        from bfu_sim._sim_core import ACTION_DIM, NUM_PLAYERS, exam_look, exam_step
        from training.map_info import MAP_INFO_SCHEMA_VERSION, map_state_from_sim_snapshot
        n, info = self.n, self.world.info
        zone0 = [float(mi["zone"]["initial_radius"]) for mi in info]
        slots: list[Slot | None] = [None] * n
        job, more, t = None, True, 0  # job: taken, but there was no room for it yet
        ai, obs, alive = np.zeros(n, np.int64), np.zeros((n, NUM_PLAYERS, 277), F32), np.zeros((n, 2), bool)
        G = self.world.maps()
        while True:
            if t % 2 == 0 and more:  # our bots decide every second tick of a match: all matches begin on an even one
                lone = sum(s is not None and s.bots != [None, None] for s in slots)
                for i in range(n):
                    if slots[i] is not None:
                        continue
                    job = job or take()
                    if job is None:
                        more = False
                        break
                    if self.alone(job):
                        if lone >= LONE:
                            break
                        lone += 1
                    s = slots[i] = self._start(i, job)
                    ai[i], obs[i], alive[i], job = s.map, s.obs, True, None
            busy = [i for i in range(n) if slots[i] is not None]
            if not busy:
                if not more:
                    return
                t += 1  # the last ones ended on an odd tick
                continue
            sims = [slots[i].env._sim for i in busy]
            mw, sw, pb = G.mw_home[ai], np.empty((n, G.n_sw), F32), np.empty((n, G.n_pr), F32)
            sw[:], pb[:] = 0.0, 0.0
            want = [any(b is not None for b in slots[i].bots) for i in busy]
            states = dict(zip(busy, exam_look(sims, busy, want, [zone0[ai[i]] for i in busy], MAP_INFO_SCHEMA_VERSION, mw, sw, pb)))
            act = np.zeros((n, NUM_PLAYERS, ACTION_DIM), F32)
            for hall in (self.all, self.old):
                at = [(i, seat, slots[i].rows[seat]) for i in busy for seat in (0, 1) if hall is not None and slots[i].halls[seat] is hall and slots[i].alive[seat]]
                if not at:
                    continue
                i, seat, row = np.array(at).T
                if t % 2 == 0:
                    hall.decide(row, ai[i], obs[i, seat], mw[i], sw[i], pb[i], None if self.shield is None else np.array([slots[j].env._sim.get_shields() for j in i]),
                                np.array([slots[j].env._sim.get_map_moving() for j in i], F32) if hall.has[PARTS.index("actor_enc.change_input")].any() else None)
                act[i, seat] = hall.seq[t % 2, row]
            if self.rust is not None:
                on = np.zeros((n, NUM_PLAYERS), bool)
                for i in busy:
                    on[i, :2] = [r and a for r, a in zip(slots[i].rust, slots[i].alive)]
                if on.any():
                    self.rust.act_into(self.world.routes(), obs, on, mw, pb, act)
            for i, w in zip(busy, want):
                if not w:
                    continue
                s = slots[i]
                now = states[i] or map_state_from_sim_snapshot(s.env._sim.get_snapshot(), info[s.map])
                for seat in (0, 1):
                    bot = s.bots[seat]
                    if bot is not None and s.alive[seat]:
                        if hasattr(bot, "observe_map"):
                            bot.observe_map(now)
                        x = np.asarray(bot.act(obs[i, seat]), F32).reshape(-1)
                        if x.shape[0] == 5:
                            act[i, seat] = x
            if self.right is not None:
                turn = np.array([[s is not None and s.alive[k] and s.seats[k].endswith(ENDING) for k in (0, 1)] for s in slots])
                two = act[:, :2].copy()
                self.right.apply(two, turn)
                act[:, :2] = two
            obs, alive, cut, deaths = exam_step(sims, busy, act)  # a new array every tick: a bot may keep what it was shown
            for i, who, why in deaths:
                if slots[i].cause[who] is None:
                    slots[i].cause[who] = why
            for i, up, late in zip(busy, alive[busy].tolist(), cut[busy].tolist()):
                s = slots[i]
                s.ticks += 1
                if (all(up) and not late and s.ticks < CAP) or not self._over(s, up, late):
                    continue
                yield s.job, s.winner, s.cause, s.ticks
                self.world.free[s.map].append(s.env)
                for seat in (0, 1):
                    if s.bots[seat] is not None:
                        self.shelf.setdefault(s.seats[seat], []).append(s.bots[seat])
                    elif not s.rust[seat]:
                        s.halls[seat].free.append(s.rows[seat])
                slots[i] = None
            t += 1

    @staticmethod
    def _over(s: Slot, live: list, cut: bool) -> bool:
        """The end of a round as BoomerangFuEnv.step and SimBackend.play_round have it: 1.45 s after the last death once one is left, or nobody is, or time is up."""
        if any(was and not is_ for was, is_ in zip(s.alive, live)):
            s.last_death = s.ticks
        s.alive = live
        up = sum(live)
        over = (cut and up > 1) or (up <= 1 and s.ticks - s.last_death >= s.env._end_delay_ticks) or up == 0 or s.ticks >= CAP
        if over and up == 1:
            s.winner = live.index(True)
        return over


# ---------------------------------------------------------------------------------------------------------------- the command
def read_pt(path: str) -> dict[str, np.ndarray]:
    """A state dict saved with torch.save, without torch (loading that takes longer than an exam's set-up)."""
    import zipfile
    from collections import OrderedDict
    kind = dict(FloatStorage="f4", DoubleStorage="f8", HalfStorage="f2", LongStorage="i8", IntStorage="i4", ShortStorage="i2", CharStorage="i1", ByteStorage="u1", BoolStorage="?")
    with zipfile.ZipFile(path) as z:
        root = next(n for n in z.namelist() if n.endswith("/data.pkl"))[: -len("data.pkl")]

        def tensor(store, offset, size, stride, *_):
            a = np.lib.stride_tricks.as_strided(store[offset:], size, [s * store.itemsize for s in stride]) if len(size) else store[offset:offset + 1].reshape(())
            return np.array(a)

        class U(pickle.Unpickler):
            def find_class(self, mod, name):
                if (mod, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return tensor
                if (mod, name) == ("torch._utils", "_rebuild_parameter"):
                    return lambda x, *_: x
                if mod == "torch" and name in kind:
                    return kind[name]
                if (mod, name) == ("collections", "OrderedDict"):
                    return OrderedDict
                raise pickle.UnpicklingError(f"{mod}.{name}")

            def persistent_load(self, pid):
                return np.frombuffer(z.read(f"{root}data/{pid[2]}"), kind[pid[1]] if pid[1] in kind else pid[1])
        with z.open(root + "data.pkl") as f:
            return dict(U(f).load())


def as_npz(path: str, folder: str) -> str:
    """The weights a match bot reads, as `submission_v2.export` writes them."""
    if path.endswith(".npz"):
        return path
    from allen_bot.features import OOB_SELF_W, SELF_ENV_DIM
    from allen_bot.recall import REC_ME
    sd = {k: v for k, v in read_pt(path).items() if k.startswith(("actor_enc.", "actor_heads."))}
    if sd["actor_enc.self_enc.0.weight"].shape[1] > SELF_ENV_DIM + OOB_SELF_W + REC_ME or "actor_enc.label_in.weight" in sd:
        raise ValueError(f"{path} reads what a real match does not show (D88, D97): it can't play one")
    for k in [k[: -len(".in_mu")] for k in sd if k.endswith(".in_mu")]:  # policy.fold_input_scales
        mu, w = sd.pop(k + ".in_mu"), sd[k + ".weight"] / sd.pop(k + ".in_sd")
        sd[k + ".weight"], sd[k + ".bias"] = w, sd[k + ".bias"] - w @ mu
    out = os.path.join(folder, f"{len(os.listdir(folder))}.npz")
    np.savez(out, **{k: np.asarray(v, F32) for k, v in sd.items()})
    return out


def players(nets: list[str], vs: list[str], field: str, folder: str) -> tuple[dict, list[str], list[str]]:
    """-> (who, names under test, names of opponents)"""
    from tournament.submissions import find_submissions
    who: dict[str, tuple] = {}
    subs = [e for e in find_submissions(Path(field))[0] if e["owner"] != "allen"] if any(not v.removesuffix(ENDING).split("@")[0].endswith((".pt", ".npz")) for v in vs) else []

    def add(x: str) -> str:
        if x.endswith(ENDING):  # the same bot, but it turns before it dashes
            before = set(who)
            name = add(x.removesuffix(ENDING))
            who[name + ENDING] = who[name]
            if name not in before:
                del who[name]
            return name + ENDING
        path, _, how = x.partition("@")
        if path.endswith((".pt", ".npz")):
            if not os.path.isfile(path):
                raise SystemExit(f"no such net: {path}")
            q = Path(path).resolve()
            name = (f"{q.parent.name}/{q.stem}" if q.stem in ("final", "best", "last", "me") else q.stem) + (f"@{how}" if how else "")
            spec = ("net", str(q), how == "g")
            while name in who and who[name][1:] != spec[1:]:
                name += "'"
        elif x in ("mick", "juker"):
            name, spec = x, ("bot", x)
        else:
            hit = [e for e in subs if x.lower() in e["name"].lower() or x.lower() in e["owner"].lower()]
            if len(hit) != 1:
                raise SystemExit(f"{x!r}: {len(hit)} bots of that name in {field}; there are {', '.join(e['name'] + ' (' + e['owner'] + ')' for e in subs)}")
            name, spec = hit[0]["name"], ("bot", f'{hit[0]["path"]}|{hit[0]["spec"]}')
        who[name] = spec
        return name
    a, b = [add(x) for x in nets], [add(x) for x in vs]
    return {k: (v[0], as_npz(v[1], folder), v[2]) if v[0] == "net" else v for k, v in who.items()}, list(dict.fromkeys(a)), list(dict.fromkeys(b))


_T: dict = {}  # what a forked process finds ready: the table, the parts of the exam, the number of the next one


def parts(table: Table, jobs: list, procs: int) -> list[list]:
    """The matches in the parts the processes take: rounds of one pairing together, and all pairings with the same opponent, so that few nets answer for many rows: for a big net
    2 rows take as long as 16 (Speed 35). Pairings with a bot that plays alone come first, because their matches cost the most, and in the order given: that way the objects needed
    at a time are of all those bots, not many of the same."""
    foes = {b: i for i, b in enumerate(dict.fromkeys(j[1] for j in jobs))}
    pair: dict = {}
    for j in jobs:
        pair.setdefault("alone" if table.alone(j) else j[:2], []).append(j)
    size = max(1, min(table.n, math.ceil(len(jobs) / procs / 4)))  # four parts a process at least, or the last ones to come find nothing left
    pairs = sorted(pair.items(), key=lambda x: -1 if x[0] == "alone" else foes[x[0][1]])
    return [L[i:i + size] for _, L in pairs for i in range(0, len(L), size)]


def _work(_) -> list:
    todo, nxt, mine = _T["parts"], _T["next"], []

    def take():
        if not mine:
            with nxt.get_lock():
                i = nxt.value
                nxt.value += 1
            mine.extend(todo[i][::-1] if i < len(todo) else ())
        return mine.pop() if mine else None
    return list(_T["table"].play(take))


def exam(who: dict, jobs: list, procs: int = 1, slots: int = SLOTS, exact: bool = False, shield: str | None = None, styles=None) -> list:
    """jobs: (a, b, k, seed) -> [(job, winner's seat or None, cause of death per seat, ticks)], in the order of the jobs"""
    from multiprocessing import get_context
    procs = max(1, min(procs, len(jobs)))
    lone = {k for k, v in who.items() if v[0] == "bot" and not (v[1] in RUST_KINDS and os.environ.get("ALLEN_RUST_BOTS", "1") == "1")}
    if all(lone & {a, b} for a, b, *_ in jobs):
        slots = min(slots, LONE)
    t = Table(who, max(2, min(slots, math.ceil(len(jobs) / procs))), exact, shield)
    t.styles = styles
    t.warm(jobs)
    _T.update(table=t, parts=parts(t, jobs, procs))
    ctx = get_context("fork")  # everything is loaded and prepared once, and shared
    _T["next"] = ctx.Value("i", 0)
    if procs == 1:
        out = _work(0)
    else:
        with ctx.Pool(procs) as pool:
            out = [r for part in pool.imap_unordered(_work, range(procs)) for r in part]
    at = {j: i for i, j in enumerate(jobs)}
    if len(out) != len(jobs):
        raise RuntimeError(f"{len(jobs)} rounds asked for, {len(out)} played")
    return sorted(out, key=lambda r: at[r[0]])


def table(rows: list, mine: list[str], vs: list[str]) -> tuple[str, dict]:
    """The rounds -> what to print, and the same as numbers"""
    from allen_bot.gate import _ci
    got: dict = {}
    for (a, b, k, seed), w, cause, ticks in rows:
        s = k % 2
        got.setdefault((a, b), []).append(dict(k=k, seed=seed, map=MAPS[(k // 2) % len(MAPS)], win=w == s, draw=w is None, my_death=cause[s], their_death=cause[1 - s], seconds=round(ticks / 60, 2)))
    W, V = max(len(x) for x in [*mine, "won"]) + 2, [max(len(v), 20) + 2 for v in vs]
    text, num = ["won".ljust(W) + "".join(v.rjust(n) for v, n in zip(vs, V)) + ("     mean" if len(vs) > 1 else "")], {}
    for a in mine:
        line, L = a.ljust(W), []
        for b, n in zip(vs, V):
            R = got.get((a, b))
            if not R:
                line += "-".rjust(n)
                continue
            p, N = float(np.mean([r["win"] for r in R])), len(R)
            L.append(p)
            half = _ci(p, N)
            both = float(np.mean([r["draw"] for r in R]))
            line += (f"{p * 100:.0f}% ±{half * 100:.0f}" + (f" (draw {both * 100:.0f}%)" if both >= 0.05 else "")).rjust(n)
            num[f"{a} vs {b}"] = dict(rounds=N, win=round(p, 4), half=round(half, 4), draw=round(float(np.mean([r["draw"] for r in R])), 4), seconds=round(float(np.mean([r["seconds"] for r in R])), 1),
                                      maps={m: round(float(np.mean([r["win"] for r in R if r["map"] == m])), 3) for m in MAPS if any(r["map"] == m for r in R)}, games=R)
        text.append(line + (f"{np.mean(L) * 100:8.1f}%" if len(vs) > 1 and L else ""))
    return "\n".join(text), num


def main() -> int:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(prog="python -m allen_bot.quickexam")
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--vs", default="ammar,chiraag,ian")
    ap.add_argument("--rounds", type=int, default=48, help="per pairing; multiples of 12 play all six maps from both sides")
    ap.add_argument("--maps", default="", help="only these, as rooms,maze,enclosed: the same rounds as without it, those on other maps left out and later ones played instead")
    ap.add_argument("--procs", type=int, default=0, help="default: the cores nobody uses, 4 to 12")
    ap.add_argument("--seed", type=int, default=9700000)
    ap.add_argument("--field", default=os.environ.get("FLD") or os.environ.get("ALLEN_FIELD") or os.path.expanduser("~/bfu-field"))
    ap.add_argument("--exact", action="store_true", help="the match bot's own numpy net: slower, the very same rounds as the tournament harness")
    ap.add_argument("--slots", type=int, default=SLOTS)
    ap.add_argument("--shield", choices=("me", "him"), default=None, help="D240: every round starts with a shield on this side; me = the net under test")
    ap.add_argument("--style", default=None, help="D255: FILE of playstyles for nets that are told how the enemy plays; FILE@other tells them another bot's; without it they are told nothing")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if not available():
        raise SystemExit("quickexam needs Linux or a Mac, and a simulator built from this branch (maturin develop --release)")
    import tempfile
    procs = a.procs or int(min(12, max(4, (os.cpu_count() or 4) - os.getloadavg()[0])))
    with tempfile.TemporaryDirectory() as d:
        who, mine, vs = players(a.nets, [v for v in a.vs.split(",") if v], a.field, d)
        jobs = [(m, v, k, a.seed + 7 * k) for m in mine for k in numbers_on(a.maps, a.rounds) for v in vs if m != v]
        styles = None
        if a.style:
            from allen_bot.stylein import Bank
            path, _, how = a.style.partition("@")
            if how not in ("", "other"):
                raise SystemExit("--style FILE or FILE@other")
            styles = (Bank(path), how == "other")
        rows = exam(who, jobs, procs, a.slots, a.exact, a.shield, styles)
    text, num = table(rows, mine, vs)
    print(text)
    print(f"{len(rows)} rounds, {a.rounds} a pairing, in {time.perf_counter() - t0:.1f} s with {procs} processes", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(num, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
