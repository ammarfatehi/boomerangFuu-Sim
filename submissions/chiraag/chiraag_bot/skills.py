import math
from typing import Any

import numpy as np

from .kite import Kite, stick

CLOSE, EVADE, RUSH, DODGE, SLASH, THROW, RECALL = range(7)
MOVES = ("close", "evade", "rush", "dodge", "slash", "throw", "recall")


class Pilot(Kite):
    def __init__(self, policy: Any = None) -> None:
        self.policy = policy
        super().__init__()

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        if self.policy is not None:
            self.policy.reset(seed)
        self.pending = None
        self.last_skill = None
        self.dash_age = self.rival_slash_age = 100
        self.was_dashing = self.rival_was_slashing = False

    def act(self, obs: np.ndarray) -> np.ndarray:
        x, y = float(obs[15]) * self.width, float(obs[16]) * self.height
        distance = math.hypot(x, y)
        allowed = self.available(obs, x, y, distance)
        if self.policy is None:
            skill = self.script(obs, distance, allowed)
        else:
            network = self.policy
            hidden = network.encode(network.observation(obs), network.memory)
            scores = network.actions @ hidden
            skill = max(allowed, key=scores.__getitem__)
        self.last_skill = MOVES[skill]
        action = self.execute(skill, obs, x, y, distance)
        self.last_walk = float(action[0]), float(action[1])
        return action

    def available(self, obs: np.ndarray, x: float, y: float, distance: float) -> list[int]:
        dash, slash, rival = obs[9] > 0.5, obs[10] > 0.5, obs[26] > 0.5
        self.dash_age = 1 if dash and not self.was_dashing else self.dash_age + 1
        self.slash_age = 1 if slash and not self.was_slashing else self.slash_age + 1
        self.rival_slash_age = (
            1 if rival and not self.rival_was_slashing else self.rival_slash_age + 1
        )
        self.was_dashing, self.was_slashing, self.rival_was_slashing = dash, slash, rival
        if self.pending is not None:
            return [self.pending]
        moves = [CLOSE, EVADE]
        if obs[11] >= 0.5 or slash:
            return moves
        if not dash and self.dash_age >= 33:
            moves.extend([RUSH, DODGE])
        if obs[12] >= 0.5:
            return moves
        if self.slash_age >= 40:
            moves.append(SLASH)
            if obs[6] > 0.5 and not dash and distance < 10.0:
                ray = round(math.atan2(y, x) * 8 / math.pi) % 16
                if float(obs[239 + 2 * ray]) * self.diag > distance - 0.5:
                    moves.append(THROW)
        if obs[6] <= 0.5 and not dash:
            moves.append(RECALL)
        return moves

    def script(self, obs: np.ndarray, distance: float, allowed: list[int]) -> int:
        if self.pending is not None:
            return self.pending
        if DODGE in allowed and (obs[12] or self.incoming_disc(obs) is not None):
            return DODGE
        if SLASH in allowed and distance <= 2.7 and not obs[25]:
            return SLASH
        exposed = 5 <= self.rival_slash_age <= 22 or not obs[22] or obs[27]
        if THROW in allowed and not obs[25] and distance <= 7.5 and exposed:
            return THROW
        if obs[25] or (distance < 4.6 and not exposed):
            return DODGE if DODGE in allowed else EVADE
        if RECALL in allowed and distance >= 5:
            return RECALL
        if THROW in allowed and 5.7 < distance < 7.0 and self.rival_slash_age > 55:
            return THROW
        if RUSH in allowed and exposed and SLASH in allowed and 4.0 < distance < 6.3:
            return RUSH
        return CLOSE if distance > 8.5 else EVADE

    def execute(
        self, skill: int, obs: np.ndarray, x: float, y: float, distance: float
    ) -> np.ndarray:
        if self.pending is not None:
            last, self.pending = self.pending, None
            return stick(x, y, slash=last == SLASH)
        if skill == THROW:
            self.pending = THROW
            return self.intercept(obs, x, y)
        if skill == SLASH:
            alignment = self.last_walk[0] * x + self.last_walk[1] * y
            if obs[9] > 0.5 or alignment >= 0.92 * distance:
                return stick(x, y, slash=True)
            self.pending = SLASH
            return stick(x, y)
        if skill in (EVADE, DODGE, RECALL):
            direction = self.escape(obs, x, y, distance, self.incoming_disc(obs))
            return stick(*direction, dash=skill == DODGE, hold=skill == RECALL)
        lead = self.player_speed * (0.12 if skill == RUSH else 0.04)
        return stick(x + lead * float(obs[17]), y + lead * float(obs[18]), dash=skill == RUSH)

    def intercept(self, obs: np.ndarray, dx: float, dy: float) -> np.ndarray:
        drift = 0.07 * self.player_speed
        x = dx - 0.4272 * float(obs[4]) - drift * float(obs[2])
        y = dy - 0.4272 * float(obs[5]) - drift * float(obs[3])
        horizon = 0.08 if obs[25] > 0.5 or obs[26] > 0.5 else 0.35
        aim_x, aim_y = x, y
        for _ in range(3):
            t = min(horizon, 1 / 60 + math.hypot(aim_x, aim_y) / 25.6323)
            aim_x = x + t * self.player_speed * float(obs[17])
            aim_y = y + t * self.player_speed * float(obs[18])
        return stick(aim_x, aim_y, hold=True)
