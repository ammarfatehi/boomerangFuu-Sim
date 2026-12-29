"""Made-up kills with a known setup; and that no kill gets two names."""
import numpy as np

from allen_bot.clipgroups import TICKS
from allen_bot.clipnet import C
from allen_bot.setups import name_setups
from allen_bot.test_clipnet import BANK, STRAIGHT, clip


def named(x, cause=None):
    R, free = name_setups(x[None], None if cause is None else np.array([cause])); return next((k for k, m in R if m[0]), "unnamed")


def put(x, k, a, b): x = x.copy(); x[TICKS - a:TICKS - b if b else None, C[k]] = 1; return x


def test_names():
    far = clip(STRAIGHT); far[:60, C["me_x"]] = far[60:, C["me_x"]] = -12
    assert named(clip(BANK, throw=60, clash=63)) == "throw, then clash" and named(clip(BANK, throw=50, clash=63)) == "throw, then clash" and named(clip(STRAIGHT, throw=70, clash=60)) == "clash, then throw"
    assert named(put(put(clip(STRAIGHT, throw=79), "me_dash", 24, 20), "he_stun", 20, 0)) == "bump, then throw"
    assert named(put(clip(slash=True), "he_dash", 30, 20)) == "punish: slash right after its attack" and named(clip(slash=True)) == "plain slash"
    assert named(put(clip(slash=True), "he_stun", 15, 0)) == "bump, then slash" and named(clip(STRAIGHT)) == "close throw" and named(far) == "long throw" and named(clip(BANK)) == "bank shot, no clash"
    assert named(clip(STRAIGHT, back=True)) == "disc called back, no clash" and named(clip(), "hazard") == "falls off, no hit in the clip" and named(clip(clash=30), "hazard") == "knocked off the map" and named(clip(), "sudden death") == "sudden death"


def test_one_name_each():
    rng = np.random.default_rng(0); X = np.stack([put(put(clip(BANK if i % 2 else STRAIGHT, throw=int(rng.integers(40, 80)), clash=int(rng.integers(30, 85)) if i % 3 else None, slash=i % 5 == 0), "he_dash", 40, 30), "me_dash", 38, 28) for i in range(60)])
    R, free = name_setups(X); assert (sum(m.astype(int) for _, m in R) + free == 1).all()
