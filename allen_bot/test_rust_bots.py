"""D136: the Rust copy of Mick and Juker (`sim_core/src/allen_mick.rs`) plays exactly like the Python bots.

`compare` runs real rounds in the training env. Every scripted seat is played by both versions side by side, each with
its own memory, on the same observations; action, chosen rule and memory have to be identical on every tick (no tolerance).

  python -m allen_bot.test_rust_bots SEAT0 SEAT1 GAMES DECISIONS SEED [SD]     one match-up, prints the counts
      SEAT0 = mick | juker | NET.pt    SEAT1 = mickbot | juker | aimbot:1.0 | NET.pt    SD = share of rounds with early sudden death
  python -m allen_bot.test_rust_bots fuzz GAMES TICKS SEED                         made-up observations, all six seats scripted
  python -m allen_bot.test_rust_bots loop MODE SEAT0 SEAT1 GAMES DECISIONS SEED    closed loop: MODE = 0 | 1 (ALLEN_RUST_BOTS); prints every round's end
"""
import inspect
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ARENAS = "rooms,maze,enclosed,square,temple,pinball"
ROOT = Path(__file__).resolve().parents[1]


def _env(seat0: str, seat1: str, n: int, seed: int, sd: float = 0.0, players: int = 2):
    """Seat 0 is scripted (or a net), the others are pool members: a small copy of preflight._duel with a seed."""
    import torch

    from allen_bot.env import AllenVecEnv
    from allen_bot.mick_pool import MickDriver
    from allen_bot.snapshot import SnapshotPool, pool_member
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.distributions.Distribution.set_default_validate_args(False)
    net, kw = None, {}
    if seat0.endswith(".pt"):
        from allen_bot.policy import AllenPolicy, ckpt_has_rec, ckpt_has_toggle, ckpt_memory
        ck = torch.load(seat0, map_location="cpu", weights_only=True)
        kw = dict(memory=ckpt_memory(ck), recall_feats=ckpt_has_rec(ck), throw_toggle=ckpt_has_toggle(ck))
    env = AllenVecEnv(num_envs=n, learner_seats=1, active_players=players, seed=seed, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True,
                      path_feats=True, sd_curriculum=(sd, 3.0, 12.0) if sd else None, **kw)
    if kw:
        net = AllenPolicy.from_checkpoint(ck, obs_dim=env.obs_dim, device="cpu", actor_only=True).eval()
        net.set_options(press_min=0.0)
    pool = SnapshotPool(None, "cpu", seed=seed)
    for m in seat1.split(","):
        pool.add_net(pool_member(m, obs_dim=env.obs_dim, device="cpu"))
    env.pool, env.snapshot_prob = pool, 1.0
    if env.mick is None:
        env.mick = MickDriver(env)
    if net is None:  # a scripted seat 0: the driver overwrites the learner's action on every tick
        draw = env._draw_opponents

        def both(e):
            draw(e)
            env.mick.new_round(e, 0, seat0)
        env._draw_opponents = both
    return env, net


def _start(env):
    for e in range(env.N):
        env._draw_opponents(e)
    env._refresh_features(np.ones(env.num_agents, bool))


def _steps(env, net, k: int):
    import torch
    with torch.no_grad():
        for _ in range(k):
            if net is None:
                a = np.zeros((env.N, 4), np.int64)
                a[:, 0] = 16
            else:
                a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in net.actor_logits(torch.from_numpy(np.array(env.learner_obs())))], -1)
            env.step(a)
            yield env.pop_infos()


class Both:
    """Stands in for MickDriver: both versions act on every scripted seat, Python's action is played."""

    def __init__(self, env):
        from allen_bot.mick_pool import MickDriver
        old = os.environ.get("ALLEN_RUST_BOTS")
        try:
            os.environ["ALLEN_RUST_BOTS"] = "0"
            self.py = MickDriver(env)
            os.environ["ALLEN_RUST_BOTS"] = "1"
            self.rs = MickDriver(env)
        finally:
            os.environ.pop("ALLEN_RUST_BOTS") if old is None else os.environ.update(ALLEN_RUST_BOTS=old)
        assert self.rs.rust is not None, "the Rust bots are not usable here (reason above)"
        self.env, self.mask = env, self.py.mask
        self.ticks, self.diffs, self.count, self.why = 0, [], Counter(), Counter()

    def new_round(self, e, s, kind=None):
        self.py.new_round(e, s, kind)
        self.rs.new_round(e, s, kind)
        assert self.rs.rust_mask[e, s] and (e, s) not in self.rs.bots

    def clear(self, e, s):
        self.py.clear(e, s)
        self.rs.clear(e, s)

    def act_into(self, acts, held=None):
        b = acts.copy()
        self.py.act_into(acts, held)
        self.rs.act_into(b, held)
        on = self.mask & self.env.seat_alive
        if held is not None:
            on[held] = False
        raw, ai = self.env._raw277_next, self.env.get_arena_indices()
        for e, s in zip(*map(np.ndarray.tolist, np.nonzero(on))):
            p, o, k = self.py.bots[(e, s)], raw[e, s], (e, s)
            name = p._script_kind.partition(":")[0]
            juk = name == "juker"
            mine = ((p.t, p.my_ready, p.my_dash_t, p.my_slash_t, p.slam_until, p.strafe_t if juk else 0.0, p.strafe_sign if juk else 1.0),
                    tuple(p.last_stick.tolist()), p.recall_toggle)
            why = p.mwhy if juk else p.why
            self.ticks += 1
            self.count[f"{name} map {ai[e]}"] += 1
            self.count["sudden death"] += bool(o[275] > 0.5)
            self.count["outside"] += bool(o[13] > 0.5)
            self.count["ghost through a portal"] += bool(p._ghosts)
            self.why[f"{name} {p.why}"] += 1
            if not np.array_equal(acts[k], b[k]) or self.rs.rust.why(e, s) != why or self.rs.rust.state(e, s) != mine:
                self.diffs.append(dict(e=e, s=s, kind=p._script_kind, t=p.t, map=int(ai[e]), py=acts[k].tolist(), rs=b[k].tolist(), why=(why, self.rs.rust.why(e, s)),
                                       mine=mine, theirs=self.rs.rust.state(e, s), juke=p.why))


def compare(seat0, seat1, n, decisions, seed, sd=0.0, players=2):
    env, net = _env(seat0, seat1, n, seed, sd, players)
    env.mick = both = Both(env)
    _start(env)
    rounds = sum(len(i) for i in _steps(env, net, decisions))
    return both, rounds


def _fuzz_obs(rng, raw, size, st):
    """Made-up observations around the real ones: rules that real rounds reach rarely or never still get compared.
    Positions jump from tick to tick on purpose; flags stay up for a while, as the bots time them."""
    o, n = raw.copy(), raw.shape[0] * raw.shape[1]
    f = o.reshape(n, -1)
    sz = np.repeat(size, raw.shape[1], 0)
    st["flags"] ^= rng.random((n, 40)) < st["p"]
    g = st["flags"]
    f[:, 0:2] = rng.uniform(-1.05, 1.05, (n, 2))
    f[:, 2:4] = rng.normal(0, .3, (n, 2))
    a = rng.uniform(0, 2 * np.pi, n)
    f[:, 4], f[:, 5] = np.cos(a), np.sin(a)
    f[:, 6] = ~(g[:, 0] & g[:, 1])
    f[:, 7] = g[:, 2] & g[:, 3] & g[:, 4]
    f[:, 8] = 0
    f[:, 9], f[:, 10], f[:, 11] = g[:, 5] & g[:, 6], g[:, 7] & g[:, 8], g[:, 9] & g[:, 10] & g[:, 11]
    f[:, 13] = rng.random(n) < .1
    for k in range(5):
        b, q = 15 + 16 * k, g[:, 12 + 4 * k:16 + 4 * k]
        f[:, b + 4] = q[:, 0] & (k < 3) | (k == 0)
        d, th = rng.uniform(.8, 11, n) ** 1.0, rng.uniform(0, 2 * np.pi, n)
        rel = np.stack([d * np.cos(th), d * np.sin(th)], 1)
        f[:, b:b + 2] = rel / sz
        dash, slash = q[:, 1] & (rng.random(n) < .9), q[:, 2] & ~q[:, 1]
        to = -rel / d[:, None] + rng.normal(0, .15, (n, 2))
        f[:, b + 2:b + 4] = to * np.where(dash, rng.uniform(.5, 1, n), rng.uniform(-.2, .3, n))[:, None]
        f[:, b + 5:b + 7] = np.where(rng.random((n, 1)) < .7, to, -to) / np.maximum(np.linalg.norm(to, axis=1), 1e-6)[:, None]
        f[:, b + 7], f[:, b + 8] = rng.random(n) < .8, rng.random(n) < .1
        f[:, b + 10], f[:, b + 11], f[:, b + 12] = dash, slash, rng.random(n) < .1
        f[:, b + 15] = (np.tile(np.arange(raw.shape[1]), raw.shape[0]) + 1 + k) % 6
    for k in range(12):
        b = 95 + 12 * k
        on = rng.random(n) < (.12 if k < 4 else .01)
        rel = rng.uniform(-9, 9, (n, 2))
        f[:, b:b + 2] = rel / sz
        f[:, b + 2:b + 4] = -rel / np.linalg.norm(rel, axis=1)[:, None] * rng.uniform(.02, 1, n)[:, None] + rng.normal(0, .05, (n, 2))
        f[:, b + 4:b + 6] = rng.normal(0, .004, (n, 2))
        f[:, b + 6], f[:, b + 7], f[:, b + 10] = on, rng.random(n) < .4, rng.random(n) < .5
        f[:, b + 8] = rng.integers(0, 6, n)
    f[:, 239:271] = rng.uniform(0, 1, (n, 32)) ** rng.choice([.3, 1.5, 3], (n, 1))
    c, h = rng.uniform(-.2, .2, (n, 2)), rng.uniform(.15, .9, (n, 2))
    small = rng.random(n) < st["sd"]
    f[:, 271:273], f[:, 273:275] = np.where(small[:, None], c - h, -1.0), np.where(small[:, None], c + h, 1.0)
    f[:, 275] = small & (rng.random(n) < .7)
    f[rng.random(n) < .002, 3] = np.nan
    return o


def fuzz(n, ticks, seed):
    env, _ = _env("mick", "mickbot,juker", n, seed)
    env.mick = both = Both(env)
    rng = np.random.default_rng(seed)
    size = np.asarray([mi["size"] for mi in env.arena_infos], np.float32)[env.get_arena_indices()]
    real = np.array(env.raw277)
    env.seat_alive = np.ones((n, 6), bool)
    for t in range(ticks):
        if t % 240 == 0:  # a new round for every seat
            st = dict(flags=rng.random((n * 6, 40)) < .5, p=rng.choice([.03, .1, .3]), sd=rng.choice([0., .15, .5]))
            for e in range(n):
                for s in range(6):
                    both.new_round(e, s, ("mick", "juker")[(e + s) % 2])
        env._raw277_next = _fuzz_obs(rng, real, size, st).astype(np.float32)
        both.act_into(np.zeros((n, 6, 5), np.float32))
    return both, 0


def closed_loop(mode, seat0, seat1, n, decisions, seed):
    os.environ["ALLEN_RUST_BOTS"] = mode
    env, net = _env(seat0, seat1, n, seed)
    assert (env.mick.rust is not None) == (mode == "1")
    _start(env)
    return [(i["env"], i["arena"], i["win"], i["draw"], i["ticks"]) for r in _steps(env, net, decisions) for i in r]


def _run(*a, **env):
    r = subprocess.run([sys.executable, "-m", "allen_bot.test_rust_bots", *map(str, a)], cwd=ROOT, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "ALLEN_ARENAS": ARENAS, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "ALLEN_BIAS_DIR": "1", **env})
    assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-1500:])
    return r


# ---- tests ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("a,b,sd,players", [("mick", "juker", 0, 2), ("juker", "mickbot", .7, 2), ("mick", "aimbot:1.0", 0, 2), ("juker", "aimbot:1.0", 0, 2),
                                            ("mick", "mickbot,juker,aimbot:1.0", .3, 4), ("mick", "jukers", .2, 2)])
def test_same_action_every_tick(a, b, sd, players):
    out = _run(a, b, 12, 900, 5, sd, players).stdout
    assert "different ticks 0 " in out, out[-2500:]


@pytest.mark.parametrize("a,b", [("mick", "juker"), ("juker", "aimbot:1.0")])
def test_same_rounds_when_they_play_for_real(a, b):
    p, r = (_run("loop", m, a, b, 12, 900, 11).stdout for m in "01")
    assert p == r and p.count("\n") > 5


def test_same_action_on_made_up_observations():
    out = _run("fuzz", 12, 960, 3).stdout
    assert "different ticks 0 " in out, out[-2500:]


def test_jukers_keep_other_distances():
    """D225: a new distance every round, within BANDS, and the bot really stands there."""
    from allen_bot.mick_pool import BANDS
    env, _ = _env("mick", "jukers", 24, 7)
    asked, real = [], env.mick.new_round

    def note(e, s, kind=None):
        asked.append(kind)
        real(e, s, kind)
    env.mick.new_round = note
    _start(env)
    for _ in _steps(env, None, 400):
        pass
    d = [float(k[6:]) for k in asked if k.startswith("juker:")]
    assert len(d) > 24 and BANDS[0] <= min(d) < 6.5 and 10.5 < max(d) <= BANDS[1], (len(d), min(d), max(d))
    assert "juker" not in asked and "jukers" not in asked


def test_a_changed_source_or_missing_class_falls_back(monkeypatch, capsys):
    from allen_bot import mick_pool as P
    monkeypatch.setenv("ALLEN_RUST_BOTS", "1")
    monkeypatch.setattr(P, "_told", set())
    monkeypatch.setattr(P, "_source_sha256", lambda: ["x", "y"])
    assert P.rust_bots(None) is None and "changed since the port" in capsys.readouterr().err
    monkeypatch.setenv("ALLEN_RUST_BOTS", "0")
    assert P.rust_bots(None) is None and capsys.readouterr().err == ""


def test_the_ported_defaults_are_still_the_defaults():
    from allen_bot.juker import Juker
    from allen_bot.mickbot import MickBot
    d = {k: v.default for k, v in inspect.signature(MickBot.__init__).parameters.items() if k != "self"}
    want = dict(reach=3.6, close_reach=2.6, parry_t=0.13, emergency_dash=False, throw=False, seed=0, dodge="through", reach_test=True, walk_first=False,
                     meet=0, meet_d=3.2, meet_age=4, meet_dash=4.0, catch_cd=True, edge=3.0, disc_dodge=2, edge_cone=1, edge_d=8.0, portal=2, zone_m=2.0,
                     evade="back", evade_d=4.2, evade_dash=1.5, swing_reach=0.5, zone_slam=0, bound_m=1.0, shared="")
    if "shared" not in d:  # the training folders have the mickbot.py of 3570d78 (macsync.sh, pcsync.sh)
        del want["shared"]
    assert d == want
    j = Juker()
    assert (j.band, j.band_w, j.allow_throw) == (8.4, 0.6, False)


if __name__ == "__main__":
    v = sys.argv[1:]
    if v[0] == "loop":
        for row in closed_loop(v[1], v[2], v[3], int(v[4]), int(v[5]), int(v[6])):
            print(*row)
    else:
        both, rounds = fuzz(*map(int, v[1:4])) if v[0] == "fuzz" else compare(v[0], v[1], int(v[2]), int(v[3]), int(v[4]), *(f(x) for f, x in zip((float, int), v[5:])))
        for d in both.diffs[:3]:
            print("DIFFERENT", d)
        print(f"{v[0]} vs {v[1]}: bot ticks {both.ticks}, rounds {rounds}, different ticks {len(both.diffs)} |", dict(sorted(both.count.items())))
        print("rules", dict(both.why.most_common()))
