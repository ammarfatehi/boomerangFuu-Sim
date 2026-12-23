"""D108: the disc path tracer against real throws in the sim (tournament harness, two scripted throwers)."""
import numpy as np
import pytest

from allen_bot.physics import ArenaWalls
from allen_bot.shots import aim_power, launch, trace


class Thrower:
    """Walks around, holds the throw button for a while, lets go, and sometimes holds a recall."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self, **_):
        self.n = 0

    def act(self, obs):
        if self.n <= 0:
            a = self.rng.uniform(0, 2 * np.pi)
            self.n, self.hold = int(self.rng.integers(6, 40)), self.rng.random() < 0.6
            self.dir = (np.cos(a), np.sin(a))
        if self.hold and self.n == 5 and self.rng.random() < 0.5:  # flick the aim just before letting go
            a = np.arctan2(self.dir[1], self.dir[0]) + self.rng.uniform(-1.5, 1.5)
            self.dir = (np.cos(a), np.sin(a))
        self.n -= 1
        self.last = float(self.hold)
        return np.array([*self.dir, self.last, 0.0, 0.0], np.float32)


@pytest.mark.parametrize("arena", ["rooms", "square", "enclosed"])
def test_path_matches_the_sim(arena):
    from tournament.backends import SimBackend

    err, bounced = {5: [], 17: [], 29: []}, 0
    curved = 0
    A, B = Thrower(1), Thrower(2)
    be = SimBackend(record_replays=False, max_ticks=900)
    be.play_round([A, B], arena, 1)
    env, S, H = be._env, [], []
    snap0, step0 = env.get_snapshot, env.step

    def snap():
        x = snap0()
        S.append(x)
        return x

    def step(a):
        H.append(np.array(a.get("player_0", np.zeros(5)), float))
        return step0(a)

    env.get_snapshot, env.step = snap, step
    for seed in range(10, 58):
        S.clear(), H.clear()
        be.play_round([A, B], arena, seed)
        W = ArenaWalls.from_map_info(env.get_map_info())
        for i in range(1, len(S)):
            if not any(e["type"] == "throw" and e["killer_id"] == 0 for e in S[i]["events"]):
                continue
            d = [b for b in S[i]["boomerangs"] if b["owner_id"] == 0]
            real = []
            for j in range(i, min(i + 30, len(S))):
                b = [b for b in S[j]["boomerangs"] if d and b["id"] == d[0]["id"]]
                P = S[j]["players"]
                if not b or b[0]["just_deflected"] or not (P[0]["alive"] and P[1]["alive"]):
                    break
                real.append((b[0]["x"], b[0]["y"]))
            L = len(real)
            if L < 6:
                continue
            at = lambda s: np.array([[S[i + j]["players"][s][c] for c in "xy"] for j in range(L)])[:, None]
            p = S[i - 1]["players"][0]
            f = p["facing"]
            hold = np.array([[H[i + j][2] > 0.5] for j in range(L)])
            unit = lambda j: H[j][:2] / np.hypot(*H[j][:2])
            aimed = [j for j in range(max(i - 10, 0), i) if S[j]["players"][0]["aim_timer"] > 0.05 and all(H[m][2] > 0.5 for m in range(j, i))]
            start = launch(np.array([[p["x"], p["y"]]]), np.array([[p["vx"], p["vy"]]]), unit(i - 1)[None], np.array([p["aim_timer"]]),
                           facing=np.array([[np.cos(f), np.sin(f)]]), aim_from=unit(aimed[0])[None] if aimed else None)
            curved += int(bool(aimed) and unit(aimed[0]) @ unit(i - 1) < 0.9)
            dash = np.array([[S[i + j]["players"][1]["dashing"]] for j in range(L)])
            pos, _, b, _ = trace(start, at(0), at(1), W, recall=hold, enemy_dashing=dash)
            bounced += int(b[-1, 0] > 0)
            for t in err:
                if L > t:
                    err[t].append(float(np.hypot(*(pos[t, 0] - real[t]))))
    n = len(err[17])
    print(arena, n, 'bounced', bounced, 'curved', curved, {k: (round(float(np.median(v)), 2), round(float(np.quantile(v, 0.9)), 2)) for k, v in err.items()})
    assert n >= 15, n
    assert np.median(err[5]) < 0.15 and np.median(err[17]) < 0.6, {k: round(float(np.median(v)), 2) for k, v in err.items() if v}
    assert bounced > 0 and curved > 0, (bounced, curved)


def test_charge_curve_and_reach():
    assert aim_power(np.array([0.0, 0.1, 1.0, 2.0])) == pytest.approx([0, 0, 1, 1])
    empty = ArenaWalls.from_map_info({"solid_walls": []})
    z = np.zeros((60, 2, 2))
    start = launch(np.zeros((2, 2)), np.zeros((2, 2)), np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([0.1, 1.0]))
    pos, speed, bounces, state = trace(start, z, z + 1000.0, empty)
    assert pos[:, 1, 0].max() > pos[:, 0, 0].max() > 8.0  # a full charge flies further
    assert (state[-1] == 1).all() and (pos[-1, :, 0] < pos[:, :, 0].max(0)).all()  # both turned back without a recall
    assert bounces.max() == 0
