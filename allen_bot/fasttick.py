"""Rust-backed ticks for training (`sim_core/src/allen_tick.rs`): what `AllenVecEnv.step` does around the simulator in every tick (seat swap, observations, rewards,
counts, the critic's trackers), the critic's inputs, the potential and the aimbot opponent. The numpy code stays the reference; `test_fasttick.py` holds the two to
the same bits. Here `env.obs`, `raw277` and `oob_side` are changed in place by a tick, so what must outlive it needs a copy (env.step makes its own).
Rays are only worked out in ticks after which somebody looks at them. ALLEN_FAST_TICK=0 runs numpy in training too."""
from __future__ import annotations

import os

import numpy as np

from allen_bot.aimbot import MAX_CHARGE, MAX_SPEED, MIN_CHARGE, RAY_DIRS, TAP_SPEED
from allen_bot.reward import RewardCfg

_exp_ok: bool | None = None
STATS = 15  # columns of get_tick_stats


def available() -> bool:
    """Built, not switched off, and its exp is numpy's on this machine."""
    global _exp_ok
    if os.environ.get("ALLEN_FAST_TICK", "1") == "0" or os.environ.get("ALLEN_FAST_FEATS", "1") == "0":
        return False
    try:
        from bfu_sim._sim_core import AllenTick
    except Exception:
        return False
    if _exp_ok is None:
        x = -np.concatenate([np.linspace(0, 12, 40_001), np.random.default_rng(0).random(40_000) * 110, [0.0]]).astype(np.float32)
        _exp_ok = np.array_equal(np.exp(x), AllenTick.exp(x))
    return _exp_ok


def make(env):
    """-> the fast ticks of this AllenVecEnv, or None if it is set up in a way they don't know."""
    if env.obs_version != 2 or env.raw277 is None or (env.bias and env.vuln_death) or env.bait_whiff or env.bait_punish or type(env.cfg) is not RewardCfg or not available():
        return None
    from allen_bot.seatflip import SeatFlip
    from bfu_sim._sim_core import VecSimCore
    sim = env.vec._vec if type(env.vec) is SeatFlip else env.vec
    return FastTick(env, sim) if isinstance(sim, VecSimCore) else None


class FastTick:
    def __init__(self, env, sim) -> None:
        from bfu_sim._sim_core import AllenTick
        c = np.ascontiguousarray
        self.sim, self.vec, self.of, self.cfg = sim, env.vec, env.cfg, dict(vars(env.cfg), vuln_death=env.vuln_death, slow_kills=float(env.true_critic))
        self.core = AllenTick(env.L, env.active_players, env.seat_flip.tolist(), self.cfg, c(env.arena_wh, np.float32), c(env.priv.arena_meta, np.float32),
                              env.aimbot_skills.tolist(), c(RAY_DIRS, np.float64))
        self.all = np.ones((env.N, 6), bool)

    def free(self, env) -> bool:
        """Does nobody watch the ticks? Tools and tests put their own object around the simulator or their own function in place of _tick, and have to see every tick.
        And is the env still set up in a way they know? A tool that counts events (tendency.py) sets env.bias after the env is made: that is heard, tick() tells
        _bias_pay everything. Round 1 of the league loop counted nothing, because it was only looked at when the env was made (D217)."""
        return (env.vec is self.vec and (self.vec is self.sim or self.vec._vec is self.sim) and "_tick" not in vars(env) and env.cfg is self.of
                and not (env.bait_whiff or env.bait_punish or env.bias and env.vuln_death))

    def tick(self, env, now: dict, acts, bots, look) -> tuple[list[int], list[int]]:
        """look (N, 6): whose rays somebody needs before the decision is over (None: all, at its end). -> (matches whose round is over, who won each)"""
        if env.bias:  # for env._bias_pay, which sees obs, raw277 and oob_side as they are after this tick, with the rays of both players
            if "stats" not in now:
                now["stats"], now["up"] = np.zeros((env.N, 6, STATS), np.int32), np.zeros((env.N, 6), bool)
            if look is not None:
                look = look.copy()
                look[:, :env.active_players] = True
        return self.core.tick(self.sim, vars(env), vars(env.priv), now, acts, bots, self.all if look is None else look, float(env.shaping_scale))

    def potential(self, obs, wh, cfg=None) -> np.ndarray:
        return self.core.potential(obs, np.ascontiguousarray(wh, np.float32))

    def critic(self, env) -> np.ndarray:
        return self.core.critic(dict(vars(env), obs=env.true_obs()) if env.true_critic else vars(env), vars(env.priv), env.get_arena_indices(), float(env.shaping_scale))

    def aimbot(self, bot, env, wh, on, acts) -> None:
        """bot.act for the seats `on` (N, 6), with bot's own dice in the same order."""
        M = int(on.sum())
        if bot._recall_toggle is None or len(bot._recall_toggle) != M:
            bot._recall_toggle = np.zeros(M, bool)
        react, turn, noise = bot.rng.random(M) < (0.25 + 0.75 * bot.skill), None, (1.0 - bot.skill) * 12.0
        if noise > 0:
            ang = np.deg2rad(bot.rng.normal(0.0, noise, M))
            turn = np.cos(ang), np.sin(ang)
        spd = TAP_SPEED + (MAX_SPEED - TAP_SPEED) * np.clip((bot.charge_s - MIN_CHARGE) / (MAX_CHARGE - MIN_CHARGE), 0, 1)
        self.core.aimbot(vars(env), wh, on, acts, react, [bot.charge_s, bot.parry_horizon_s, bot.engage_range, bot.melee_range, float(spd)], turn, None if bot.recall else bot._recall_toggle)
