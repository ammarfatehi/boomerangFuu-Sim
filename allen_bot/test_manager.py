"""D78 manager: shadow-feeding equivalence, determinism, latency.  python -m allen_bot.test_manager [--lat]"""
from __future__ import annotations

import sys
import tempfile
import time

import numpy as np

from allen_bot.manager import EXPERTS, NE, OBS_DIM, Manager


def _round(bots, arena="rooms", seed=3, maxt=900, record=0):
    """One sim duel; returns the action sequence of seat `record` and its per-act ms."""
    from bfu_sim.env import BoomerangFuEnv
    from training.map_info import call_round_start, wants_map_state
    from allen_bot.juker_eval import _jitter
    from allen_bot.sel_eval import _reset
    env = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
    env.reset(seed=seed, options={"arena_id": arena, "active_players": 2, "powerups_enabled": False})
    _jitter(env, 3.0, seed)
    mi = env.get_map_info()
    for i, b in enumerate(bots):
        _reset(b, seed + i)
        call_round_start(b, mi)
    A, ms = [], []
    for _ in range(maxt):
        if not env.agents:
            break
        m = env.get_map_state(mi)
        ob = env.get_observations_version(2)
        acts = {}
        for s, b in enumerate(bots):
            aid = f"player_{s}"
            if aid not in env.agents:
                continue
            if wants_map_state(b):
                b.observe_map(m)
            t0 = time.perf_counter()
            a = np.clip(np.nan_to_num(np.asarray(b.act(np.asarray(ob[aid], np.float32)), np.float32)), [-1, -1, 0, 0, 0], 1)
            if s == record:
                ms.append((time.perf_counter() - t0) * 1e3)
                A.append(a.copy())
            acts[aid] = a
        _, _, terms, truncs, _ = env.step(acts)
        if all(terms.get(x, False) or truncs.get(x, False) for x in env.possible_agents[:2]):
            break
    return np.array(A), np.array(ms)


def _plain(name, seed):
    from allen_bot.juker import Juker
    from allen_bot.mickbot import MickBot
    if name == "mick":
        return MickBot(seed=seed)
    if name == "juker":
        return Juker(seed=seed)
    from allen_bot.submission_v2 import AllenBotV2
    return AllenBotV2(weights_path=_net_path(), seed=seed)


def _net_path():
    import os
    from allen_bot.manager import DEFAULT_NET
    for p in (DEFAULT_NET, os.path.expanduser("~/juker/d71.npz")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("d71.npz")


def test_fixed_equals_plain():
    """Manager(fixed=X) plays exactly like plain X (the tap / shadow corrections change nothing when X plays)."""
    from allen_bot.sel_eval import make
    for name in EXPERTS:
        for arena, seed in (("rooms", 3), ("maze", 8), ("enclosed", 11)):
            a1, _ = _round([Manager(fixed=name, seed=5), make("d64", 9)], arena, seed)
            a2, _ = _round([_plain(name, 5), make("d64", 9)], arena, seed)
            assert a1.shape == a2.shape and np.array_equal(a1, a2), (name, arena, a1.shape, a2.shape)


class _RandomSwitch:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def __call__(self, x, cur, cs):
        assert x.shape == (OBS_DIM,) and np.all(np.isfinite(x))
        self.k = getattr(self, "k", 0) + 1
        return (cur + 1 + int(self.rng.integers(2))) % NE if self.k % 4 == 0 else cur


def test_tap_equals_standalone_mick():
    """Under random switching, the tapped Mick proposal == a standalone MickBot fed the executed actions."""
    from allen_bot.mickbot import MickBot
    from allen_bot.sel_eval import make
    used_all = set()
    for arena, seed in (("rooms", 4), ("maze", 6), ("enclosed", 12)):
        m = Manager(seed=5, chooser=_RandomSwitch(seed))
        ref = MickBot(seed=5)
        bank = m.bank
        orig_step = bank.step
        bad = []
        used = set()

        def step(o):
            s0 = (ref.slam_until, ref.slam_pid)
            p = orig_step(o)
            r = np.clip(np.nan_to_num(np.asarray(ref.act(o), np.float32)), [-1, -1, 0, 0, 0], 1)
            if not np.array_equal(r, p["mick"]):
                bad.append(len(bad))
            step.s0 = s0
            return p

        orig_commit = bank.commit

        def commit(a, chosen):
            orig_commit(a, chosen)
            used.add(chosen)
            if chosen == "mick":
                return  # the reference played its own action
            if chosen == "juker":  # Juker's own stick bookkeeping (what a standalone Mick would see executed)
                ref.last_stick = bank.juk.last_stick.copy()
                return  # Juker keeps Mick's slam plan as a standalone Juker does: the reference mirrors that
            if float(np.linalg.norm(a[0:2])) > 1e-6:
                ref.last_stick = a[0:2].copy()
            if ref.slam_until != step.s0[0] and a[3] < 0.5:
                ref.slam_until, ref.slam_pid = step.s0

        bank.step, bank.commit = step, commit
        orig_rs, orig_ob = bank.on_round_start, bank.observe_map
        bank.on_round_start = lambda mi: (orig_rs(mi), ref.on_round_start(mi))
        bank.observe_map = lambda ms: (orig_ob(ms), ref.observe_map(ms))
        orig_reset = bank.reset
        bank.reset = lambda seed=None: (orig_reset(seed), ref.reset(seed))
        A, _ = _round([m, make("aimbot:0.8", 9)], arena, seed, maxt=1500)
        assert len(A) > 100 and not bad, (arena, len(bad), len(A))
        assert len(used) >= 2, used
        used_all |= used


    assert used_all == set(EXPERTS), used_all


def _rand_policy(path):
    rng = np.random.default_rng(0)
    np.savez(path, mu=np.zeros(OBS_DIM, np.float32), sd=np.ones(OBS_DIM, np.float32),
             W0=rng.normal(0, 0.3, (OBS_DIM, 64)).astype(np.float32), b0=np.zeros(64, np.float32),
             W1=rng.normal(0, 0.3, (64, 64)).astype(np.float32), b1=np.zeros(64, np.float32),
             W2=rng.normal(0, 1.0, (64, NE)).astype(np.float32), b2=np.zeros(NE, np.float32))


def test_determinism():
    """reset -> same obs sequence -> same actions (validator style), with a random policy that switches."""
    from allen_bot.sel_eval import make
    with tempfile.TemporaryDirectory() as d:
        p = f"{d}/pol.npz"
        _rand_policy(p)
        a1, _ = _round([Manager(policy=p, seed=5), make("mick", 9)], "maze", 21)
        a2, _ = _round([Manager(policy=p, seed=5), make("mick", 9)], "maze", 21)
        assert np.array_equal(a1, a2)


def latency(n_rounds=3):
    from allen_bot.sel_eval import make
    with tempfile.TemporaryDirectory() as d:
        p = f"{d}/pol.npz"
        _rand_policy(p)
        out = {}
        for name, mk in [("net", lambda: _plain("net", 1)), ("juker(+mick)", lambda: _plain("juker", 1)),
                         ("mick", lambda: _plain("mick", 1)), ("manager", lambda: Manager(policy=p, seed=1))]:
            ms = []
            for r, arena in enumerate(["rooms", "maze", "enclosed"][:n_rounds]):
                _, t = _round([mk(), make("d64", 9)], arena, 30 + r, maxt=1200)
                ms.append(t)
            ms = np.concatenate(ms)
            out[name] = dict(n=len(ms), mean=round(float(ms.mean()), 3), p95=round(float(np.percentile(ms, 95)), 3),
                             p99=round(float(np.percentile(ms, 99)), 3), max=round(float(ms.max()), 2))
            print(name, out[name], flush=True)
        return out


if __name__ == "__main__":
    for f in (test_fixed_equals_plain, test_tap_equals_standalone_mick, test_determinism):
        t0 = time.time()
        f()
        print("PASS", f.__name__, f"{time.time() - t0:.1f}s", flush=True)
    if "--lat" in sys.argv:
        latency()
