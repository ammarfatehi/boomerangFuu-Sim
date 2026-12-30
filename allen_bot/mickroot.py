"""D136 (Allen: "in theory, can't Mick defend against everything, and kill whenever it is certain?"). DIAGNOSIS ONLY.
Mick plays our seat in the training env. Every moment of the last ~1 s is kept (midstart.py: exact copies incl. the bots' memory).
  1. DEATHS  from .1-1.0 s before each of Mick's deaths: make Mick do one thing (66 options), then Mick plays on; the opponent
     REACTS (closed loop). Did he outlive his death by .5 s? The best few are replayed 6 more times, so a lucky one does not count.
  2. TABLE   at a moment, every option of ours against every option of theirs (open loop, 1 s): is there a certain kill
     (one move of ours that kills whatever they do), a safe answer to each single attack, one move that is safe against all?
  python -m allen_bot.mickroot OUT.pkl OPP SEED [N=96] [DECISIONS=400] [MAX_DEATHS=24] [RANDOM_MOMENTS=40]
"""
import pickle
import sys
import time

import numpy as np

LAGS = (0.1, 0.2, 0.3, 0.5, 1.0)
A8 = np.arange(8) * np.pi / 4  # 0 = towards the enemy, counter-clockwise
OPTS = [("same", 0, 0)] + [("walk", a, 0) for a in A8] + [("dash", a, d) for d in (0, 6) for a in A8] + [("slash", a, d) for d in (0, 6, 12) for a in A8] \
    + [("dash+slash", a, 0) for a in A8] + [("stand", 0, 0)] + [("throw", a, 0) for a in (0, .26, -.26, np.pi)]
LEN = {"same": 0, "walk": 24, "stand": 24, "throw": 12}


def move(o, w, u, commit=False):
    """What option o does in tick w after its start, u = unit vector to the enemy then -> 5 numbers, or None: the bot plays."""
    k, a, d = OPTS[o]
    n = LEN.get(k, d + (14 if k == "dash" else 3 if k == "slash" else 16))
    if k == "same" or (w >= n and not commit):
        return None
    c, s = np.cos(a), np.sin(a)
    x = np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c, 0, 0, 0], np.float32)
    if k == "stand":
        x[:] = 0
    elif k == "dash":
        x[3] = d <= w < d + 2
    elif k == "slash":
        x[4] = d <= w < d + 3
    elif k == "dash+slash":
        x[3], x[4] = w < 2, 10 <= w < 16
    elif k == "throw":
        x[2] = w < 10
    return x


class Vec:
    """Stands in front of the Rust env: puts our forced moves in, notes deaths."""
    def __init__(s, v, N):
        s.v, s.force, s.log = v, None, None

    def __getattr__(s, n):
        return getattr(s.v, n)

    def step(s, acts, bt=None):
        if s.force is not None:
            acts = s.force(acts.copy())
        out = s.v.step(acts, bt)
        if s.log is not None:
            s.log(np.asarray(out[6]), np.asarray(out[3]) | np.asarray(out[4]))
        return out


def setup(opp, seed, N):
    """The training env with Mick in our seat."""
    import torch
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot import preflight as F
    from allen_bot.mick_pool import MickDriver
    torch.manual_seed(seed); np.random.seed(seed)
    env, _ = F._duel("runs/xs/TK_s0/final.pt", opp, N, seed, flip=0)
    env.rng = np.random.default_rng(seed)
    if env.mick is None:
        env.mick = MickDriver(env)
    draw0 = env._draw_opponents

    def draw(e):
        draw0(e)
        env.mick.new_round(e, 0, "mick")
    env._draw_opponents = draw
    env.vec = Vec(env.vec, N)
    for e in range(N):
        draw(e)
    env._refresh_features(np.ones(N, bool))
    return env


def main():
    from allen_bot.midstart import MidStarts
    out, opp, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    N, T, MAXD, MAXR = (int(x) for x in (sys.argv[4:8] + ["96", "400", "24", "40"][len(sys.argv) - 4:]))
    env = setup(opp, seed, N); vec = env.vec; rng = np.random.default_rng(seed + 5)
    M = MidStarts(env, 1.0, every=1, seconds=1.1, seed=seed)
    M._start_midway = lambda e: False  # only the copies, never a restart
    M._pick_before = lambda kind, e: None
    zero = np.zeros((N, 4), np.int64)
    size = lambda e: np.asarray(env.arena_infos[int(env.get_arena_indices()[e])]["size"], np.float32)

    def geo(raw, s=0):  # nearest living enemy seen from our seat
        E = raw[s][15:95].reshape(5, 16)
        return E[E[:, 4] > .5]

    deaths, kills, moments, wins = [], [], [], []
    stats, won = {}, {}

    def log(sx, fin):
        for e in np.nonzero(sx[:, 0, 2])[0]:
            stats.setdefault(int(e), sx[e, 0].copy())
        for e in np.nonzero((sx[:, 1, 2] > 0) & (sx[:, 0, 0] > 0) & (sx[:, 0, 2] == 0))[0]:
            won.setdefault(int(e), sx[e, 1].copy())
    vec.log = log
    t0 = time.time()
    env.mid = M
    for t in range(T):
        stats.clear(); won.clear()
        alive0 = env.alive[:, 0].copy()
        ring_ids = M.round.copy()
        env.step(zero)
        for e, sx in stats.items():
            if not alive0[e] or len(deaths) >= 400:
                continue
            cause = "disc" if sx[5] else "slash" if sx[6] else "own disc" if sx[1] else "fall/zone"
            c = {}
            for s in M.ring:
                lag = round((M.t - s["t"]) * M.dt, 3)
                if s["round"][e] == ring_ids[e] and any(abs(lag - x) < 1e-2 for x in LAGS):
                    c[min(LAGS, key=lambda x: abs(x - lag))] = M._cut(s, e)
            if len(c) == len(LAGS):
                deaths.append(dict(cause=cause, at=c, arena=int(env.get_arena_indices()[e]), size=None))
        for e, sx in won.items():  # control for the table: Mick really killed here
            c = {}
            for s in M.ring:
                lag = round((M.t - s["t"]) * M.dt, 3)
                if alive0[e] and s["round"][e] == ring_ids[e] and any(abs(lag - x) < 1e-2 for x in (.1, .2, .5)):
                    c[round(lag, 1)] = M._cut(s, e)
            if len(c) == 3 and len(kills) < 100:
                kills.append(dict(at=c, how="disc" if sx[5] else "slash" if sx[6] else "other", arena=int(env.get_arena_indices()[e])))
        if t % 15 == 7 and M.ring:
            s = M.ring[-1]
            for e in rng.choice(N, 3, replace=False):
                if s["round"][e] == M.round[e] and env.alive[e, 0] and s["priv"]["round_tick"][e] > 90:
                    moments.append(dict(m=M._cut(s, e), arena=int(env.get_arena_indices()[e]), env=int(e), t=M.t, round=int(M.round[e])))
        wins += [i["win"] for i in env.pop_infos()]
    env.mid, vec.log = None, None
    if not env.is_snap.any():  # only a net reads these inputs ("change nothing" below still has to die on the same tick)
        env._refresh_features = lambda reset_mask=None: None
    print(f"{opp}: {len(wins)} rounds, Mick wins {np.mean(wins):.3f}, {len(deaths)} deaths kept, {len(moments)} random moments, {time.time() - t0:.0f} s", flush=True)
    sizes = [np.asarray(i["size"], np.float32) for i in env.arena_infos]

    def info(m, ar):
        r = m["env"]["raw277"]
        E = geo(r)
        if not len(E):
            return None
        rel = E[0, :2] * sizes[ar]
        d = float(np.hypot(*rel))
        return dict(d=d, u=rel / max(d, 1e-6), me_armed=bool(r[0][6] > .5), en_armed=bool(E[0, 7] > .5), en_stun=bool(E[0, 12] > .5), me_slash=float(m["priv"]["slash_cd"][0]), me_dash=float(m["priv"]["dash_cd"][0]), me_flags=[bool(x > .5) for x in r[0][7:13]])

    def closed(jobs, extra=30):
        """jobs: (moment, arena, option, ticks to the original death) -> per job (our death tick or None, enemy dead before that)"""
        res = []
        for i in range(0, len(jobs), N):
            J = jobs[i:i + N]
            us, H = [], max(j[3] for j in J) + extra
            for e, (m, ar, o, dt) in enumerate(J):
                M.restore(e, m); us.append(info(m, ar)["u"])
            env._refresh_features(None)
            w, dead, foe, over = [0], np.full(N, 9999), np.full(N, 9999), np.zeros(N, bool)

            def force(a):
                for e, (m, ar, o, dt) in enumerate(J):
                    if not over[e]:
                        x = move(o, w[0], us[e])
                        if x is not None:
                            a[e, 0] = x
                return a

            def note(sx, fin):
                w[0] += 1
                l = ~over
                dead[l & (sx[:, 0, 2] > 0)] = np.minimum(dead, w[0])[l & (sx[:, 0, 2] > 0)]
                foe[l & (sx[:, 1, 2] > 0)] = np.minimum(foe, w[0])[l & (sx[:, 1, 2] > 0)]
                over[:] |= fin
            vec.force, vec.log = force, note
            for _ in range(H // 2 + 1):
                env.step(zero)
            vec.force = vec.log = None
            env.pop_infos()
            res += [(int(dead[e]), int(foe[e])) for e in range(len(J))]
        return res

    R = dict(opp=opp, kills=[k['how'] for k in kills], win=float(np.mean(wins)), rounds=len(wins), causes=[d["cause"] for d in deaths], deaths=[], table=[])
    pick = [deaths[i] for i in rng.permutation(len(deaths))[:MAXD]]
    jobs, key = [], []
    for k, D in enumerate(pick):
        for lag in LAGS:
            if info(D["at"][lag], D["arena"]) is None:
                continue
            for o in range(len(OPTS)):
                jobs.append((D["at"][lag], D["arena"], o, int(round(lag * 60)))); key.append((k, lag, o))
    order = np.argsort([j[3] for j in jobs], kind="stable")
    t0 = time.time()
    r = closed([jobs[i] for i in order])
    S = {}
    for i, x in zip(order, r):
        S[key[i]] = x
    dt_ = {q: j[3] for q, j in zip(key, jobs)}
    ok = lambda q, x: x[0] > dt_[q] + 30 or x[1] < x[0]
    print(f"   {len(jobs)} what-ifs in {time.time() - t0:.0f} s; 'change nothing' dies on the same tick (+-2): {np.mean([abs(S[q][0] - dt_[q]) <= 2 for q in S if q[2] == 0]):.2f}", flush=True)
    j2, k2 = [], []
    for k, D in enumerate(pick):
        for lag in LAGS:
            c = [o for o in range(1, len(OPTS)) if (k, lag, o) in S and ok((k, lag, o), S[(k, lag, o)])]
            c = list(rng.permutation(c)[:4]) + [0]
            if (k, lag, 0) in S:
                for o in c:
                    for _ in range(6):
                        j2.append((D["at"][lag], D["arena"], int(o), int(round(lag * 60)))); k2.append((k, lag, int(o)))
    order = np.argsort([j[3] for j in j2], kind="stable")
    A = {}
    for i, x in zip(order, closed([j2[i] for i in order])):
        A.setdefault(k2[i], []).append((ok(k2[i], x), x[1] < x[0]))
    for k, D in enumerate(pick):
        for lag in LAGS:
            if (k, lag, 0) in S:
                R["deaths"].append(dict(k=k, cause=D["cause"], lag=lag, info=info(D["at"][lag], D["arena"]), first={o: ok((k, lag, o), S[(k, lag, o)]) for o in range(len(OPTS))},
                                        again={o: A[(k, lag, o)] for o in range(len(OPTS)) if (k, lag, o) in A}))
    pickle.dump(R, open(out, "wb"))
    print(f"   what-ifs done {time.time() - t0:.0f} s", flush=True)

    P = [(i, j) for i in range(1, len(OPTS)) for j in range(1, len(OPTS))]
    K = len(OPTS) - 1

    def table(m, ar, H=54):
        u = info(m, ar)["u"]
        mine = np.stack([[move(o, w, u, True) for w in range(H)] for o in range(1, K + 1)])
        his = np.stack([[move(o, w, -u, True) for w in range(H)] for o in range(1, K + 1)])
        d = np.full((len(P), 2), 9999)
        bt = np.zeros((N, 6), np.int32)
        for b in range(0, len(P), N):
            Q = np.array(P[b:b + N]) - 1
            for e in range(len(Q)):
                vec.v.load_state(e, m["sim"], 0)
            over = np.zeros(N, bool)
            a = np.zeros((N, 6, 5), np.float32)
            for w in range(H):
                a[:len(Q), 0], a[:len(Q), 1] = mine[Q[:, 0], w], his[Q[:, 1], w]
                o = vec.v.step(a, bt)
                sx = np.asarray(o[6])[:len(Q), :2, 2] > 0
                sx &= ~over[:len(Q), None]
                d[b:b + len(Q)] = np.where(sx, np.minimum(d[b:b + len(Q)], w), d[b:b + len(Q)])
                over |= np.asarray(o[3]) | np.asarray(o[4])
        d = d.reshape(K, K, 2)
        me, en = d[..., 0] < 9999, d[..., 1] < 9999
        return dict(sure_kill=bool((en & ~me).all(1).any()), sure_kill_opts=np.nonzero((en & ~me).all(1))[0] + 1, best_kill=float((en & ~me).mean(1).max()), best_kill_opt=int((en & ~me).mean(1).argmax()) + 1,
                    his_sure=bool((me & ~en).all(0).any()), any_answer=float((~me).any(0).mean()), one_safe=bool((~me).all(1).any()), safest=float((~me).mean(1).max()))
    t0 = time.time()
    for q in [moments[i] for i in rng.permutation(len(moments))[:MAXR]]:
        f = info(q["m"], q["arena"])
        if f is None:
            continue
        R["table"].append(dict(kind="random", info=f, **table(q["m"], q["arena"])))
    for K_ in [kills[i] for i in rng.permutation(len(kills))[:max(6, MAXR // 4)]]:
        for lag in (.1, .2, .5):
            f = info(K_["at"][lag], K_["arena"])
            if f is not None:
                R["table"].append(dict(kind="kill", klag=lag, cause=K_["how"], info=f, **table(K_["at"][lag], K_["arena"])))
    for k, D in enumerate(pick[:max(6, MAXR // 4)] if MAXD else []):
        for lag in (0.2, 0.5, 1.0):
            f = info(D["at"][lag], D["arena"])
            if f is not None:
                R["table"].append(dict(kind="death", lag=lag, cause=D["cause"], info=f, **table(D["at"][lag], D["arena"])))
    pickle.dump(R, open(out, "wb"))
    print(f"   {len(R['table'])} tables in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
