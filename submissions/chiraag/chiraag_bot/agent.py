from pathlib import Path

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


class Bot:
    obs_version = 2

    def __init__(self, checkpoint: Path | None = None) -> None:
        path = checkpoint or Path(__file__).with_name("weights.npz")
        with np.load(path) as weights:
            self.encoder = weights["encoder"]
            self.layers = weights["layers"]
            self.actions = weights["actions"]
            self.stable_tags = bool(weights.get("stable_tags", False))
            self.interface = str(weights.get("interface", ""))
        self.disc_tags: dict[float, float] = {}
        self.memory = np.zeros((len(self.layers), len(self.encoder)), dtype=np.float32)

    def reset(self, seed: int | None = None) -> None:
        self.memory.fill(0)
        self.disc_tags.clear()

    def observation(self, obs: np.ndarray) -> np.ndarray:
        if not self.stable_tags:
            return obs
        normalized = obs.copy()
        discs = normalized[95:239].reshape(12, 12)
        for slot in np.flatnonzero(discs[:, 6]):
            tag = float(discs[slot, 11])
            if tag not in self.disc_tags:
                self.disc_tags[tag] = ((len(self.disc_tags) + 1) % 256) / 256
            discs[slot, 11] = self.disc_tags[tag]
        return normalized

    def encode(self, obs: np.ndarray, memory: np.ndarray) -> np.ndarray:
        x = self.encoder @ obs
        for layer, state in zip(self.layers, memory, strict=True):
            hidden, gate, highway = (layer @ x).reshape(3, -1)
            candidate = np.where(hidden >= 0, hidden + 0.5, sigmoid(hidden))
            state += sigmoid(gate) * (candidate - state)
            mix = sigmoid(highway)
            x = mix * state + (1 - mix) * x
        return x

    def controls(self, x: np.ndarray) -> np.ndarray:
        output = self.actions @ x
        output[:2] = np.tanh(output[:2])
        output[2:] = output[2:] > 0
        return output

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.controls(self.encode(self.observation(obs), self.memory))
