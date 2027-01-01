"""D87: start some training rounds from saved moments instead of the spawn points.

Close fights are ~28% of a round's decisions but ~57% of what surprises the critic. While rounds are played, the env
keeps complete copies of the last ~2 s. When something worth practising happens, the copy from a bit before (or right
after) goes into a small buffer, and a share of the new rounds starts from there:

    death    0.3 - 2.0 s before the learner died   (early enough that dying is still avoidable)
    before   0.2 - 0.8 s before a parry, by either player
    after    right after a parry                   (the punish)

A moment keeps being practised while its outcome is open: it is drawn in proportion to p(1-p) of the learner's win rate
from it, and dropped once it is always won, always lost, or used up. Everything a decision depends on is saved: the sim
world, the learner's and a pool net's frame history, the critic's trackers and a scripted bot's memory
(`test_midstart.py` replays a restored round and checks it is identical).
"""
from __future__ import annotations

from collections import deque

import numpy as np

KINDS = ("death", "before", "after")
LAG_S = {"death": (0.3, 2.0), "before": (0.2, 0.8)}
MAX_USES, MIN_USES = 12, 4
_ENV_ROWS = ("obs", "raw277", "oob_side", "alive",  # raw277 / oob_side are the same arrays as their `_next` twins here
              "seat_alive", "_opp_dash_cd", "_opp_slash_cd",
             "_opp_prev_dash", "_opp_prev_slash", "bot_types", "is_snap", "snap_idx", "script_idx", "aimbot_bucket", "snap_act", "_aim_rec",
             "_stun0", "_was_stunned", "_was_back", "_pull_ago")  # the last four: what the extra pay (env._bias_pay) looks back at
_POOL = ("fe", "rec", "fe_t", "rec_t", "mv")  # what a pool net's seat remembers, one row per opponent seat that plays
# what a scripted bot gets from the env it sits in (rebuilt by MickDriver.new_round), not from the round
_BOT_SKIP = {"nav", "walls", "grid", "_nav_cache", "_grid_cache", "_walls_cache", "portals", "_dyn_fn", "_ai", "size", "center", "_script_kind"}


def _copy(v):
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, (dict, list, set, deque)):
        return v.copy()
    return v


def _rows(obj, m: int, skip=()) -> dict[str, np.ndarray]:
    """Every array with one row per seat, also those of the helpers inside (D199: the corrected inputs keep theirs in fe.fix and fe.fix.dashes): {"fix.tag": ..}"""
    out = {}
    for k, v in vars(obj).items():
        if k in skip:
            continue
        if isinstance(v, np.ndarray):
            if v.ndim and v.shape[0] == m:
                out[k] = v
        elif type(v).__module__.startswith("allen_bot.") and hasattr(v, "__dict__"):
            out.update({f"{k}.{q}": x for q, x in _rows(v, m).items()})
    return out


def _put(obj, rows: dict[str, np.ndarray], at) -> None:
    for k, v in rows.items():
        *path, last = k.split(".")
        o = obj
        for x in path:
            o = getattr(o, x)
        getattr(o, last)[at] = v


class MidStarts:
    def __init__(self, env, share: float, mix=(0.5, 0.2, 0.3), every: int = 3, seconds: float | None = None, cap: int = 256, seed: int = 0,
                 death_lag: tuple[float, float] = LAG_S["death"], temp: float = 1.0, temp_lag: float = 1.25, press: float = 0.0) -> None:
        if env.L != 1:
            raise ValueError("mid-round starts support one learner seat per match")
        self.env, self.share = env, float(share)
        self.mix = dict(zip(KINDS, (float(x) for x in mix)))
        self.every = int(every)
        self.lag = {**LAG_S, "death": (float(death_lag[0]), float(death_lag[1]))}
        seconds = max(hi for _, hi in self.lag.values()) + 0.2 if seconds is None else seconds
        # Extra exploration: rounds that start at most `temp_lag` s before a death are played at this temperature until the
        # moment the learner originally died. Measured on 40 real deaths: 1.5 finds more escapes from 0.5 - 1 s before
        # (36% -> 44% at 1 s) and none from 2 - 3 s, where it only costs kills. The update uses the same temperature
        # (train_ppo), so it stays on-policy.
        self.temp, self.temp_lag = float(temp), float(temp_lag)
        self.press = float(press)  # D118: forced minimum chance of dash and slash in those same decisions
        self.hot = np.zeros(env.N, np.int64)  # decisions left with that extra exploration
        self.dt = env.frame_skip / 60.0
        self.ring: deque = deque(maxlen=int(np.ceil(seconds / self.dt / self.every)) + 1)
        self.buf: dict[str, list[dict]] = {k: [] for k in KINDS}
        self.cap = int(cap)
        self.rng = np.random.default_rng(seed + 87)
        self.t = 0
        self.round = np.zeros(env.N, np.int64)  # round counter per env: a copy is only used for the round it is from
        self.want_after = np.zeros(env.N, bool)
        self.cur: list[dict | None] = [None] * env.N  # the moment this env's round started from

    # ---- copies ------------------------------------------------------------------------------------------------
    def _bots(self, e: int) -> dict:
        d = self.env.mick
        if d is None:
            return {}
        out = {s: (b._script_kind, {k: _copy(v) for k, v in vars(b).items() if k not in _BOT_SKIP})
               for (ee, s), b in d.bots.items() if ee == e and d.mask[e, s]}
        for s in np.nonzero(d.rust_mask[e] & d.mask[e])[0]:  # D136: played by the Rust copy, which hands out its own copy
            m = d.rust.save(e, int(s))
            out[int(s)] = (m.kind, m)
        return out

    def snapshot(self) -> dict:
        """Everything the next decision depends on. Call right before `_refresh_features` (the learner's frame history
        then does not contain the current obs yet, exactly as when a restored round calls it)."""
        env = self.env
        pool, pfe = env.pool, getattr(env.pool, "fe", None)
        if any(getattr(n, "lstm", 0) for n in getattr(pool, "nets", None) or []):
            raise ValueError("mid-round starts do not keep the memory of pool nets with an LSTM")
        if any(str(getattr(n, "kind", "")).startswith("r_") for n in getattr(pool, "nets", None) or []):
            raise ValueError("mid-round starts can't copy a submitted bot (rival:): one bot would play in several matches at once")
        return {
            "t": self.t, "round": self.round.copy(), "sim": env.vec.save_states(),
            "env": {k: getattr(env, k).copy() for k in _ENV_ROWS if getattr(env, k, None) is not None},
            # fe.raw is this decision's obs again, for the old inputs the very same memory: putting the older one back overwrote env.obs (found in D199)
            "fe": {k: v.copy() for k, v in _rows(env.fe, env.fe.M, skip=("raw",)).items()},
            "priv": {k: v.copy() for k, v in _rows(env.priv, env.N, skip=("arena_meta",)).items()},
            "rec": {k: v.copy() for k, v in _rows(env.rec, env.N).items()} if env.rec is not None else {}, "held": env.throw_held.copy(),
            "pfe": {"": {"held": pool.held.copy()} if len(getattr(pool, "held", None) if getattr(pool, "held", None) is not None else ()) == pfe.M else {},
                    **{o: {k: v.copy() for k, v in _rows(getattr(pool, o), pfe.M, skip=("raw",)).items()} for o in _POOL if getattr(pool, o, None) is not None}}
            if pfe is not None and env.is_snap.any() else None,
            "bots": [self._bots(e) for e in range(env.N)],
            "style": pool.styles.save(slice(None)) if getattr(pool, "styles", None) is not None else None,
            "paid": {k: v.copy() for k, v in env._paid.items()}, "events": self._events(),
        }

    def _events(self) -> dict:
        """What the extra pay for events remembers of the round (events.py, situations.py): rows of arrays, and of the arrays in `since`."""
        ev = self.env.events
        if ev is None:
            return {}
        out = {k: v.copy() for k, v in _rows(ev, self.env.N, skip=("a", "e", "lv", "wh", "centers")).items()}
        return {**out, **{f"{w}/{k}": v.copy() for w in ("since", "when") for k, v in (getattr(ev, w, None) or {}).items()}}

    def _cut(self, snap: dict, e: int) -> dict:
        """One env's part of a snapshot (so the rest can be freed)."""
        K = self.env.pool.fe.M // self.env.N if snap["pfe"] is not None else 0  # D156: a row per seat that plays, no longer five
        return {"sim": snap["sim"].pick(e), "env": {k: v[e].copy() for k, v in snap["env"].items()},
                "fe": {k: v[e].copy() for k, v in snap["fe"].items()}, "priv": {k: v[e].copy() for k, v in snap["priv"].items()},
                "rec": {k: v[e].copy() for k, v in snap["rec"].items()}, "held": bool(snap["held"][e]),
                "pfe": {o: {k: v[e * K:(e + 1) * K].copy() for k, v in x.items()} for o, x in snap["pfe"].items()} if snap["pfe"] is not None else None,
                "style": self._style(snap["style"], e), "paid": {k: v[e].copy() for k, v in snap["paid"].items()}, "events": {k: v[e].copy() for k, v in snap["events"].items()},
                "bots": snap["bots"][e], "uses": 0, "wins": 0, "flip": bool(self.env.seat_flip[e])}

    def _style(self, x, e: int):
        if x is None:
            return None
        K = self.env.pool.styles.m // self.env.N; r = slice(e * K, (e + 1) * K)
        return {k: {q: v[r].copy() for q, v in w.items()} if k == "p" else w[:, r].copy() if k == "late" else w[r].copy() for k, w in x.items()}

    def restore(self, e: int, m: dict) -> None:
        env = self.env
        for k, v in env._paid.items():
            v[e] = m["paid"].get(k, 0.0)
        for k, v in m["events"].items():
            w, _, x = k.partition("/")  # "since/..." and "when/...": dicts of arrays
            (getattr(env.events, w)[x] if x else getattr(env.events, w))[e] = v
        if m["style"] is not None:
            K = env.pool.styles.m // env.N; env.pool.styles.load(slice(e * K, (e + 1) * K), m["style"])
        env.start_tick[e] = env.vec.load_state(e, m["sim"], 0)
        for k, v in m["env"].items():
            getattr(env, k)[e] = v
        _put(env.fe, m["fe"], e)
        _put(env.priv, m["priv"], e)
        _put(env.rec, m["rec"], e)
        env.throw_held[e] = m["held"]
        pfe = getattr(env.pool, "fe", None)
        if m["pfe"] is not None and pfe is not None:
            K = pfe.M // env.N
            for o, x in m["pfe"].items():
                _put(getattr(env.pool, o) if o else env.pool, x, slice(e * K, (e + 1) * K))
            env.pool._pending.discard(e)
        if env.mick is not None:
            for s in range(6):
                env.mick.clear(e, s)
            for s, (kind, state) in m["bots"].items():
                env.mick.new_round(e, s, kind)
                if not isinstance(state, dict):
                    env.mick.rust.load(e, s, state)
                    continue
                b = env.mick.bots[(e, s)]
                for k in [k for k in vars(b) if k not in _BOT_SKIP and k not in state]:
                    delattr(b, k)  # set later in that bot's life than the saved moment
                for k, v in state.items():
                    setattr(b, k, _copy(v))

    # ---- picking moments -----------------------------------------------------------------------------------------
    def _add(self, kind: str, m: dict) -> None:
        b = self.buf[kind]
        m["kind"] = kind
        b.append(m)
        if len(b) > self.cap:
            b.pop(0)

    def _pick_before(self, kind: str, e: int) -> None:
        lo, hi = self.lag[kind]
        lag = self.rng.uniform(lo, hi) / self.dt
        best = None
        for s in self.ring:
            age = self.t - s["t"]
            if s["round"][e] != self.round[e] or not s["env"]["alive"][e, 0] or not s["env"]["seat_alive"][e, 1:].any() or age * self.dt < lo \
                    or s["priv"]["round_tick"][e] <= 0:  # copied before the new round's memories were cleared: it holds the round before (D243; reverse.py had this); and the very start is a full round, not a moment
                continue
            if best is None or abs(age - lag) < abs(self.t - best["t"] - lag):
                best = s
        if best is not None:
            m = self._cut(best, e)
            m["lag"] = (self.t - best["t"]) * self.dt
            self._add(kind, m)

    def _start_midway(self, e: int) -> bool:
        return self.rng.random() < self.share

    def after_step(self, died: np.ndarray, parried: np.ndarray, ended: np.ndarray, killed: np.ndarray | None = None) -> np.ndarray:
        """End of one decision, before the features are refreshed. died / parried / ended: (N,) this decision.
        -> (N,) bool: envs whose new round was replaced by a saved moment."""
        env = self.env
        self.t += 1
        for e in np.nonzero(died)[0]:
            self._pick_before("death", int(e))
        for e in np.nonzero(parried)[0]:
            self._pick_before("before", int(e))
        self.want_after |= parried
        self.want_after[ended | died] = False
        self.round[ended] += 1
        self.hot = np.where(ended, 0, np.maximum(self.hot - 1, 0))
        out = np.zeros(env.N, bool)
        for e in np.nonzero(ended)[0]:
            self.cur[e] = None
            if self._start_midway(int(e)):
                m = self._draw(int(e))
                if m is not None:
                    self.restore(int(e), m)
                    self.cur[e], out[e] = m, True
                    if (self.temp != 1.0 or self.press > 0) and m["kind"] == "death" and m["lag"] <= self.temp_lag:
                        self.hot[e] = int(round(m["lag"] / self.dt))
        if self.share <= 0.0:  # switched off for now (--mid-window): no copies either
            self.want_after[:] = False
            self.ring.clear()
        elif self.t % self.every == 0:
            s = self.snapshot()
            self.ring.append(s)
            for e in np.nonzero(self.want_after)[0]:
                if env.alive[e, 0] and env.seat_alive[e, 1:].any():
                    self._add("after", self._cut(s, int(e)))
            self.want_after[:] = False
        return out

    def _draw(self, e: int) -> dict | None:
        side = bool(self.env.seat_flip[e])  # D199: a moment is played on from the seat it was saved in
        own = {k: [m for m in self.buf[k] if m["flip"] == side] for k in KINDS}
        ks = [k for k in KINDS if own[k] and self.mix[k] > 0]
        if not ks:
            return None
        w = np.asarray([self.mix[k] for k in ks])
        b = own[ks[int(self.rng.choice(len(ks), p=w / w.sum()))]]
        p = np.asarray([(m["wins"] + 1) / (m["uses"] + 2) for m in b])
        q = p * (1 - p)
        return b[int(self.rng.choice(len(b), p=q / q.sum()))]

    def finished(self, e: int, won: bool, killed: bool = False) -> str | None:
        """Round over: score the moment it started from. -> its kind, or None for a full round."""
        m = self.cur[e]
        if m is None:
            return None
        m["uses"] += 1
        m["wins"] += bool(won)
        if m["uses"] >= MAX_USES or (m["uses"] >= MIN_USES and m["wins"] in (0, m["uses"])):
            b = self.buf[m["kind"]]
            for i, x in enumerate(b):
                if x is m:
                    del b[i]
                    break
        return m["kind"]
