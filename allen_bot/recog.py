"""D78 step 1: can the opponent's style (mick / net / juker) be recognised from our obs early in a round?

gen:  python -m allen_bot.recog gen OUT.npz ROUNDS_PER_PAIR [seed0]
      Duels on the tournament maps, observer in {d71, mick, juker} x opponent in OPPS (style-labelled, incl.
      perturbed variants), each round cut at T_MAX ticks. Stores the observer's obs[0:239] (float16) per tick.
ana:  python -m allen_bot.recog ana OUT.npz [...]
      Replays the obs through style.StyleTracker and classifies the opponent's style from the round-cumulative
      features at t = 0.5 .. 6 s. Logistic regression (numpy), leave-one-opponent-spec-out (held-out variants)
      and a grouped 5-fold split. Prints accuracy vs time.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

T_MAX = 360
OBSERVERS = ["d71", "mick", "juker"]
# (spec, style) ; variants perturb reach / band / parry timing
OPPS = [
    ("mick", "mick"), ("mick:reach=3.2,close_reach=2.4", "mick"), ("mick:reach=4.0,parry_t=0.1", "mick"),
    ("mick:reach=3.8,close_reach=2.8,parry_t=0.16", "mick"),
    ("juker", "juker"), ("juker:band=7.6", "juker"), ("juker:band=9.4,band_w=0.9", "juker"),
    ("juker:band=8.0,reach=3.3", "juker"),
    ("d71", "net"), ("d64", "net"), ("d66", "net"), ("lg68r2", "net"), ("d64@1.2", "net"),
    ("aimbot:1.0", "other"), ("aimbot:0.8", "other"),
]
STYLES = ["mick", "net", "juker"]


def gen_round(obs_spec, opp_spec, arena, seed):
    from bfu_sim.env import BoomerangFuEnv
    from training.map_info import call_round_start, wants_map_state
    from allen_bot.juker_eval import _jitter
    from allen_bot.sel_eval import _reset, make
    bots = [make(obs_spec, seed), make(opp_spec, seed + 7)]
    me = seed % 2
    if me == 1:
        bots = bots[::-1]
    env = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
    env.reset(seed=seed, options={"arena_id": arena, "active_players": 2, "powerups_enabled": False})
    _jitter(env, 3.0, seed)
    mi = env.get_map_info()
    for i, b in enumerate(bots):
        _reset(b, seed + 31 * i)
        call_round_start(b, mi)
    rec = []
    for _ in range(T_MAX):
        if not env.agents:
            break
        ms = env.get_map_state(mi)
        ob = env.get_observations_version(2)
        acts = {}
        for s, b in enumerate(bots):
            aid = f"player_{s}"
            if aid not in env.agents:
                continue
            o = np.asarray(ob[aid], np.float32)
            if s == me:
                rec.append(o[:239].astype(np.float16))
            if wants_map_state(b):
                b.observe_map(ms)
            acts[aid] = np.clip(np.nan_to_num(np.asarray(b.act(o), np.float32).reshape(-1)), [-1, -1, 0, 0, 0], 1)
        _, _, terms, truncs, _ = env.step(acts)
        if all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents[:2]):
            break
    return np.stack(rec), np.asarray(mi["size"], np.float32)


def gen(out, per_pair, seed0=0):
    arenas = [a for a in os.environ.get("ALLEN_ARENAS", "rooms,maze,enclosed").split(",") if a]
    O, L, meta, sizes = [], [], [], []
    t0 = time.time()
    k = 0
    total = len(OBSERVERS) * len(OPPS) * per_pair
    for r in range(per_pair):
        for ob in OBSERVERS:
            for oi, (spec, style) in enumerate(OPPS):
                seed = seed0 + 100003 * r + 1009 * oi + 17 * OBSERVERS.index(ob)
                arena = arenas[(r + oi) % len(arenas)]
                obs, size = gen_round(ob, spec, arena, seed)
                O.append(obs)
                L.append(len(obs))
                sizes.append(size)
                meta.append((ob, spec, style, arena))
                k += 1
                if k % 45 == 0:
                    print(f"progress {k}/{total} ({time.time() - t0:.0f}s)", flush=True)
        np.savez_compressed(out, obs=np.concatenate(O), lens=np.array(L), sizes=np.stack(sizes),
                            meta=np.array(json.dumps(meta)))
    print("GEN DONE", out, flush=True)


# ---------------------------------------------------------------------------------------------- analysis
TIMES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]


def feats_at_times(obs, size):
    """Round-cumulative style features of the (single) opponent at each t in TIMES (None once the round ended)."""
    from allen_bot.style import StyleTracker
    st = StyleTracker()
    out = {}
    want = {int(round(t * 60)): t for t in TIMES}
    pid = None
    for i in range(len(obs)):
        o = obs[i].astype(np.float32)
        st.update(o, size, (i + 1) / 60.0)
        if pid is None and o[15 + 4] > 0.5:
            pid = int(round(o[15 + 15]))
        if (i + 1) in want:
            out[want[i + 1]] = st.round_feats(pid if pid is not None else -1)
    return out


def _fit_lr(X, y, K, l2=1e-2, iters=400, lr=0.5):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    W = np.zeros((Z.shape[1], K))
    b = np.zeros(K)
    Y = np.eye(K)[y]
    for _ in range(iters):
        P = Z @ W + b
        P = np.exp(P - P.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(Z)
        W -= lr * (Z.T @ G + l2 * W)
        b -= lr * G.sum(0)
    return mu, sd, W, b


def _pred(m, X):
    mu, sd, W, b = m
    return np.argmax(((X - mu) / sd) @ W + b, 1)


def ana(files):
    rows = []  # (observer, spec, style, t, feat)
    for f in files:
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        off = np.concatenate([[0], np.cumsum(z["lens"])])
        for i, (ob, spec, style, arena) in enumerate(meta):
            ft = feats_at_times(z["obs"][off[i]:off[i + 1]], z["sizes"][i])
            for t, x in ft.items():
                rows.append((ob, spec, style, t, x, i))
    res = {}
    for t in TIMES:
        R = [r for r in rows if r[3] == t and r[2] in STYLES]
        if len(R) < 30:
            continue
        # observer one-hot is known to us (it's our own expert)
        X = np.stack([np.concatenate([r[4], np.eye(3)[OBSERVERS.index(r[0])]]) for r in R])
        y = np.array([STYLES.index(r[2]) for r in R])
        specs = sorted({r[1] for r in R})
        # leave-one-opponent-spec-out
        corr = n = 0
        per_obs = {o: [0, 0] for o in OBSERVERS}
        per_style = {s: [0, 0] for s in STYLES}
        for sp in specs:
            tr = np.array([r[1] != sp for r in R])
            m = _fit_lr(X[tr], y[tr], 3)
            p = _pred(m, X[~tr])
            c = p == y[~tr]
            corr += c.sum()
            n += len(c)
            for r, ok in zip([r for r in R if r[1] == sp], c):
                per_obs[r[0]][0] += ok
                per_obs[r[0]][1] += 1
                per_style[r[2]][0] += ok
                per_style[r[2]][1] += 1
        # aimbot ('other'): what does a model trained on everything call it?
        m = _fit_lr(X, y, 3)
        Ro = [r for r in rows if r[3] == t and r[2] == "other"]
        oth = {}
        if Ro:
            Xo = np.stack([np.concatenate([r[4], np.eye(3)[OBSERVERS.index(r[0])]]) for r in Ro])
            po = _pred(m, Xo)
            oth = {STYLES[k]: round(float(np.mean(po == k)), 2) for k in range(3)}
        alive = len(R)
        res[t] = dict(n=alive, loso_acc=round(corr / n, 3),
                      by_observer={o: round(a / max(b, 1), 3) for o, (a, b) in per_obs.items()},
                      by_style={s: round(a / max(b, 1), 3) for s, (a, b) in per_style.items()}, aimbot_as=oth)
        print(f"t={t:.1f}s", json.dumps(res[t]), flush=True)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    else:
        ana(sys.argv[2:])
