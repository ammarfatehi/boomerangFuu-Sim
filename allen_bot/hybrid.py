"""JukeHybrid: the jukebot net plays; mickbot may override it on exactly two rules.

  1. PARRY:      an enemy boomerang is about to hit us -> slash it (mickbot branch "1. PARRY / DODGE", slash intent)
  2. KILL SLASH: a sure hit on an enemy in reach      -> slash  (mickbot branch "2. KILL SLASH")

Mickbot's movement, spacing, dash and every other rule are ignored, so the net's juking stays intact.
Mickbot still sees every tick (its cooldown / enemy trackers need the full history); its idea of our last stick
is reset to what was actually played, so its aim-one-tick-then-swing check is about the real previous input.
On an override tick the net's stick and slash are replaced, dash is cleared (a dash would redirect along the
override stick), and the throw bit is left to the net. `stats` counts ticks and overrides.
"""
from __future__ import annotations

import numpy as np

from allen_bot.mickbot import MickBot
from allen_bot.submission_v2 import AllenBotV2

OVERRIDES = {"1. PARRY / DODGE": "parry", "2. KILL SLASH": "kill_slash"}


class JukeHybrid:
    obs_version = 2

    def __init__(self, weights_path: str, frame_skip: int = 2, greedy: bool = True, seed: int = 0) -> None:
        self.net = AllenBotV2(weights_path=weights_path, frame_skip=frame_skip, greedy=greedy, seed=seed)
        self.mick = MickBot(seed=seed)
        self.stats = {"ticks": 0, "parry": 0, "kill_slash": 0, "aim_tick": 0}

    def reset(self, *a, **k) -> None:
        self.net.reset()
        self.mick.reset()

    def on_round_start(self, map_info: dict) -> None:
        self.net.on_round_start(map_info)
        self.mick.on_round_start(map_info)

    def observe_map(self, map_state: dict) -> None:
        self.net.observe_map(map_state)
        fn = getattr(self.mick, "observe_map", None)
        if callable(fn):
            fn(map_state)

    def act(self, obs: np.ndarray) -> np.ndarray:
        a_net = np.asarray(self.net.act(obs), np.float32).copy()
        self.mick.intent_slash = False
        a_m = np.asarray(self.mick.act(obs), np.float32)
        self.stats["ticks"] += 1
        rule = OVERRIDES.get(self.mick.why)
        if rule is not None and (rule != "parry" or self.mick.intent_slash):
            out = a_net.copy()
            out[0:2] = a_m[0:2]
            out[3] = 0.0
            out[4] = a_m[4]
            if a_m[4] > 0.5:
                self.stats[rule] += 1
            else:
                self.stats["aim_tick"] += 1  # aiming the tick before the swing
        else:
            out = a_net
        if float(np.linalg.norm(out[0:2])) > 1e-6:
            self.mick.last_stick = out[0:2].copy()
        return out
