"""JukeHybrid: the jukebot net plays; mickbot may override it only for auto-defense and sure hits.

Allowed overrides (mickbot branch -> category):
  parry       "1. PARRY / DODGE"                 an enemy boomerang is about to hit us (swing, or its aim tick)
  counter     "1b. COUNTER", "1c1. SWING BACK", "1c1. PRE-AIM", "1d. HOLD SLASH", "5. MEET SWING"
                                                 an enemy dash / lunge / live swing that will reach us
  dodge       "1c0. SIDESTEP DASH", "1c0. DASH DODGE", "1c. SIDESTEP", "1c. DASH DODGE", "5. DODGE SWING",
              "1. DISC DODGE"                    a threat a parry can't handle (on foot first; dash only when
                                                 walking out is too late - mickbot's own rule)
  sure_slash  "2. KILL SLASH"                    a sure hit on an enemy in reach
Everything else (spacing, standoff, engage, punish, slam, backing off, routing) stays with the net, so the
juking is intact. Defense only fires on mickbot's imminent-threat branches, never on preemptive spacing.

Mickbot still sees every tick (its cooldown / enemy trackers need the full history); its idea of our last stick
is reset to what was actually played, so its aim-one-tick-then-swing check is about the real previous input.
On an override tick the stick comes from mickbot; slash/dash come from mickbot for the categories that use
them (only dodge may dash); the throw bit stays with the net. `stats` counts ticks and overrides per category.
"""
from __future__ import annotations

import numpy as np

from allen_bot.mickbot import MickBot
from allen_bot.submission_v2 import AllenBotV2

CATEGORY = {
    "1. PARRY / DODGE": "parry",
    "1b. COUNTER": "counter", "1c1. SWING BACK": "counter", "1c1. PRE-AIM": "counter",
    "1d. HOLD SLASH": "counter", "5. MEET SWING": "counter",
    "1c0. SIDESTEP DASH": "dodge", "1c0. DASH DODGE": "dodge", "1c. SIDESTEP": "dodge", "1c. DASH DODGE": "dodge",
    "5. DODGE SWING": "dodge", "1. DISC DODGE": "dodge",
    "2. KILL SLASH": "sure_slash",
}


class JukeHybrid:
    obs_version = 2

    def __init__(self, weights_path: str, frame_skip: int = 2, greedy: bool = True, seed: int = 0) -> None:
        self.net = AllenBotV2(weights_path=weights_path, frame_skip=frame_skip, greedy=greedy, seed=seed)
        self.mick = MickBot(seed=seed, emergency_dash=True)  # dash away from a disc we can't parry
        self.stats = {"ticks": 0, "parry": 0, "counter": 0, "dodge": 0, "sure_slash": 0}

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
        cat = CATEGORY.get(self.mick.why)
        if cat is not None:
            out = a_net.copy()
            out[0:2] = a_m[0:2]
            out[3] = a_m[3] if cat == "dodge" else 0.0
            out[4] = a_m[4] if cat != "dodge" else 0.0
            self.stats[cat] += 1  # override ticks, aim ticks included
        else:
            out = a_net
        if float(np.linalg.norm(out[0:2])) > 1e-6:
            self.mick.last_stick = out[0:2].copy()
        return out
