"""D132: rootcause.py for opponents that are not pool members (the unseen tournament bots). DIAGNOSIS ONLY, nothing here is trained on.
A real tournament round is played once to know its end, then again; at chosen moments the process forks, so every copy goes on from
exactly the same state (simulator, both bots). Each copy changes one thing and plays the round out:
  same   nothing at all, same random numbers      -> has to end exactly like the round itself (check)
  own    our net plays on, new random numbers     -> the real chance to win from there
  sub    another bot plays our seat to the end    -> could anybody win from there? (their = the opponent's own bot, mick, hold = our net but never throws..)
  opt    our net is made to do one thing first    -> did a better move exist?

  python -m allen_bot.rootfield OUT.pkl NET.pt PROCS ROUNDS "Ammar,Chiraag,Self-play A" [FIRST_ROUND]     PARTS=own,sub,opt
"""
import faulthandler
import os
import pickle
import random
import signal
import sys
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from allen_bot import field_eval as F

LAGS = (0.5, 1.0, 2.0, 4.0, 7.0)
OPT_LAGS = (1.0, 2.0, 4.0)
OPTS = ["walk to it", "walk away", "walk left", "walk right", "stand still", "dash to it", "dash away", "dash left", "dash right", "slash",
        "throw at it", "pull disc back", "keep the disc 1 s"]
SUBS = ["their", "mick"]
N_OWN, N_SUB, N_OPT = 8, 6, 4
DEADLINE = 60


def forced(o, w, d, x, armed, held):
    """What option o does in tick w (0 = first) to the net's own action x; d = unit vector to the enemy."""
    x = x.copy()
    side = {0: d, 1: -d, 2: np.array([-d[1], d[0]]), 3: np.array([d[1], -d[0]])}
    if o < 4 and w < 16:
        x[:2], x[3], x[4] = side[o], 0, 0
    elif o == 4 and w < 16:
        x[:2], x[3], x[4] = 0, 0, 0
    elif 5 <= o <= 8 and w < 10:
        x[:2], x[4] = side[o - 5], 0
        if w < 2:
            x[3] = 1
    elif o == 9 and w < 2:
        x[:2], x[3], x[4] = d, 0, 1
    elif o == 10 and w < 10 and armed:
        x[:2], x[2], x[3], x[4] = d, float(w < 8), 0, 0
    elif o == 11 and w < 40 and not armed:
        x[2] = float(w >= 2)
    elif o == 12 and w < 60 and armed:
        x[2] = float(held)
    return x


def go(a):
    me, on, opp, k, seed, parts = a
    from tournament.backends import SimBackend, agent_obs_version, call_round_start, wants_map_state
    ar, s = F.EVENT_DUEL_MAPS[(k // 2) % 6], k % 2
    C = F._C
    for key, mk in ((("w", ar), lambda: SimBackend(record_replays=False)), (("o", opp), lambda: F._make(opp, seed + 101, True)), (("m", me), lambda: F._make(me, seed, False)),
                    (("their", opp), lambda: F._make(opp, seed + 7, True)), (("mick",), lambda: F._make("mick", seed, True))):
        if key not in C:
            C[key] = mk()
    be, B, A = C[("w", ar)], C[("o", opp)], C[("m", me)]
    if be._env is None:
        be.play_round([A, B], ar, 1)
    env = be._env
    if not hasattr(env, "_snap0"):
        env._snap0, env._P = env.get_snapshot, None

    def snap():
        x = env._snap0()
        env._P = x.get("players", [])[:2]
        return x
    env.get_snapshot = snap
    if not hasattr(A, "_act0"):
        A._act0, A._dec0, A._map0 = A.act, A.logits, A.observe_map
    st = dict(t=0, moments={}, shadows={}, mode=None)

    def probs(obs):
        lg = A._dec0(obs)
        st["lg"] = lg
        return lg
    A.logits = probs

    def observe_map(ms):
        A._map0(ms)
        for n, f in st["shadows"].items():
            if wants_map_state(f) and (not st["mode"] or st["mode"][:2] == ("sub", n)):
                f.observe_map(ms)
    A.observe_map = observe_map

    def act(obs):
        t = st["t"]
        st["t"] += 1
        for n, f in st["shadows"].items():  # they watch from the start so that their memory is warm; a copy only needs the one that plays
            if st["mode"] and st["mode"][:2] != ("sub", n):
                continue
            v = agent_obs_version(f)
            f._last = f.act(np.asarray(env.get_observations_version(v)[f"player_{s}"] if v != 1 else env._sim.get_observations_version(1)[s], np.float32))
        if t in st["moments"] and st["mode"] is None:
            fork_all(st["moments"][t], t, obs)
        m = st["mode"]
        if m and m[0] == "sub":
            return np.asarray(st["shadows"][m[1]]._last, np.float32)
        x = A._act0(obs)
        if m is None and t in st["moments"]:  # what the net itself wanted there (its own call: a second one would shift its frame history)
            info[st["moments"][t]]["probs"] = [np.exp(z - z.max()) / np.exp(z - z.max()).sum() for z in st["lg"]]
        if m and m[0] == "opt":
            P = env._P
            d = np.array([P[1 - s]["x"] - P[s]["x"], P[1 - s]["y"] - P[s]["y"]])
            armed = P[s]["boomerangs_held"] > 0
            x = forced(m[1], t - m[2], d / max(np.hypot(*d), 1e-6), x, armed, st.get("held", False))
            st["held"] = x[2] > .5 and armed
            A.last = x.copy()
        else:
            st["held"] = x[2] > .5
        return x
    A.act = act
    rows, info = [], {}

    def fork_all(lag, t, obs):
        jobs = [("same", 0)] + [("own", i) for i in range(N_OWN)]
        if "sub" in parts:
            jobs += [("sub", n) for n in SUBS for _ in range(N_SUB)]
        if "opt" in parts and lag in OPT_LAGS:
            jobs += [("opt", o) for o in range(len(OPTS)) for _ in range(N_OPT)]
        P = env._P
        info[lag] = dict(P=[{q: p.get(q) for q in ("x", "y", "boomerangs_held", "dash_cd", "slash_cd", "facing")} for p in P], discs=env._snap0().get("boomerangs", []))
        for j, (kind, z) in enumerate(jobs):
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r)
                if os.environ.get("DUMP"):
                    faulthandler.dump_traceback_later(float(os.environ["DUMP"]), exit=True)
                signal.alarm(DEADLINE)
                st["mode"], st["pipe"] = (kind, z, t), w
                if kind != "same":
                    A.rng = np.random.default_rng(seed * 1000 + t * 200 + j)
                    np.random.seed((seed + t * 200 + j) % 2**31)
                    random.seed(seed + t * 200 + j)
                return
            os.close(w)
            raw = b""
            while True:
                b = os.read(r, 4096)
                if not b:
                    break
                raw += b
            os.close(r)
            os.waitpid(pid, 0)
            rows.append((lag, kind, z, pickle.loads(raw) if raw else None))

    def play():
        A.seed, st["t"], st["mode"] = seed, 0, None
        env._P = None
        np.random.seed(seed)
        random.seed(seed)
        if hasattr(B, "seed"):
            B.seed = seed + 101
        r = be.play_round([A, B] if s == 0 else [B, A], ar, seed)
        out = (float(r.winner_seat == s), float(r.winner_seat is None), int(r.ticks))
        if st["mode"] is not None:  # a copy: report and vanish
            os.write(st["pipe"], pickle.dumps(out))
            os._exit(0)
        return out
    r0 = play()
    if "sub" in parts:
        st["shadows"] = {"their": C[("their", opp)], "mick": C[("mick",)]}
        for f in st["shadows"].values():
            if hasattr(f, "reset"):
                f.reset()
            call_round_start(f, env.get_map_info())
    T = r0[2] - 87  # a round ends 1.45 s after the last death
    st["moments"] = {T - int(lag * 60) - (T - int(lag * 60)) % 2: lag for lag in LAGS if T - lag * 60 > 80}
    r1 = play()
    st["shadows"] = {}
    return on, k, ar, r0, r1, rows, info


if __name__ == "__main__":
    from allen_bot.submission_v2 import export
    from tournament.submissions import find_submissions
    out, ck, procs, n, ons = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",")
    first = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    parts = os.environ.get("PARTS", "own,sub,opt").split(",")
    O = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(os.path.expanduser("~/bfu-field")))[0] if e["owner"] != "allen"}
    O.update(Mick="mick", Juker="juker")
    me = f"{tempfile.mkdtemp()}/me.npz"
    export(ck, me)
    J = [(me, o, O[o], k, 55000 + 7 * k, parts) for k in range(first, first + n) for o in ons]
    R, t0 = [], time.time()
    with get_context("spawn").Pool(procs) as P:
        for r in P.imap_unordered(go, J, chunksize=1):
            R.append(r)
            pickle.dump(R, open(out, "wb"))
            same = [x[3] for x in r[5] if x[1] == "same"]
            print(f"{r[0]:12s} round {r[1]:3d} {r[2]:9s} win {r[3][0]:.0f} {r[3][2] / 60:5.1f} s | replay ends the same: {r[3] == r[4]} | copies that change nothing end the same: {sum(x == r[3] for x in same)}/{len(same)}"
                  f" | {len(r[5])} copies, lost {sum(x[3] is None for x in r[5])} | {time.time() - t0:.0f} s", flush=True)
