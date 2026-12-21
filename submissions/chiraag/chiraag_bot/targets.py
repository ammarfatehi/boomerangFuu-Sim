import math

import numpy as np

from .kite import stick
from .skills import MOVES, SLASH, THROW, Pilot

MOVE_TO, PARRY, DIRECT = range(7, 10)
COMMANDS = (*MOVES, "move_to", "parry", "direct")


def direct_controls(scores: np.ndarray) -> np.ndarray:
    x = (int(scores[:7].argmax()) - 3) / 3
    y = (int(scores[7:14].argmax()) - 3) / 3
    buttons = scores[14:20].reshape(3, 2).argmax(axis=1)
    return np.array([x, y, *buttons], dtype=np.float32)


class TargetPilot(Pilot):
    def act(self, obs: np.ndarray) -> np.ndarray:
        network = self.policy
        hidden = network.encode(network.observation(obs), network.memory)
        scores = network.actions @ hidden
        if len(scores) == 20:
            self.last_skill = "direct"
            return direct_controls(scores)

        x, y = float(obs[15]) * self.width, float(obs[16]) * self.height
        distance = math.hypot(x, y)
        allowed = self.available(obs, x, y, distance)
        verbs = 9 if len(scores) == 23 else 10
        if self.pending is None:
            allowed.append(MOVE_TO)
            if SLASH in allowed and obs[6] > 0.5 and not self.was_dashing:
                incoming = self.incoming_disc(obs)
                if incoming is not None:
                    allowed.append(PARRY)
            if verbs == 10:
                allowed.append(DIRECT)
        skill = max(allowed, key=scores.__getitem__)
        self.last_skill = COMMANDS[skill]
        params = scores[verbs:]
        if skill == DIRECT:
            action = direct_controls(params)
        elif skill == PARRY:
            vx, vy = incoming
            action = self.execute(SLASH, obs, -vx, -vy, 1.0)
        elif skill in (MOVE_TO, THROW) and self.pending is None:
            u = int(params[:7].argmax()) - 3
            v = int(params[7:14].argmax()) - 3
            if skill == MOVE_TO:
                tx = u * (self.width * 0.5 - 1.0) / 3
                ty = v * (self.height * 0.5 - 1.0) / 3
                action = self.move_to(obs, tx, ty)
            else:
                action = self.execute(THROW, obs, x + 0.5 * u, y + 0.5 * v, distance)
        else:
            action = self.execute(skill, obs, x, y, distance)
        self.last_walk = float(action[0]), float(action[1])
        return action

    def move_to(self, obs: np.ndarray, x: float, y: float) -> np.ndarray:
        return stick(x - float(obs[0]) * self.width * 0.5, y - float(obs[1]) * self.height * 0.5)
