"""D136: how good could Mick be with a perfect look ahead? MEASUREMENT ONLY: it looks into the simulator, no real bot can.
Every 6 ticks the exact state is copied and Mick's next move and 22 others are each tried against 15 things the enemy may do
(open loop, .6 s). Mick's own move is replaced only if another one is clearly better (score = kills - W x deaths over the 15).
  python -m allen_bot.mickguard OUT.pkl OPP SEED MODE [N=16] [MAX_SECONDS=300] [W=3] [ROUNDS=2]
MODE: plain = Mick as he is, guard = all of it, defend = only when his own move can get him killed (then: fewest deaths).
Counts the first ROUNDS rounds of each of the N matches, so quick rounds do not weigh more."""
import pickle
import sys
import time

import numpy as np

from allen_bot.mickroot import OPTS, move, setup

ix = lambda k, deg, d=0: next(i for i, (a, b, c) in enumerate(OPTS) if a == k and round(np.degrees(b)) == deg and c == d)
MINE = [ix("walk", 45 * i) for i in range(8)] + [ix("dash", 45 * i) for i in range(8)] + [ix("slash", a) for a in (0, 90, 180, 270)] + [ix("slash", 0, 6), ix("stand", 0), ix("throw", 0)]
HIS = [ix("walk", 0), ix("stand", 0), ix("walk", 90), ix("walk", 270), ix("dash", 0), ix("dash", 0, 6), ix("slash", 0), ix("slash", 0, 6), ix("slash", 0, 12), ix("dash+slash", 0),
       ix("dash+slash", 45), ix("dash+slash", 315), ix("throw", 0), ix("throw", 15), ix("throw", -15)]
ATT = {ix("dash", 0), ix("slash", 0), ix("slash", 0, 6), ix("throw", 0)}  # attacks
H, EVERY = 36, 6


def main():
    out, opp, seed, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    N, secs, W, K = (float(x) for x in (sys.argv[5:9] + ["16", "300", "3", "2"][len(sys.argv) - 5:]))
    N, K = int(N), int(K)
    env = setup(opp, seed, N); vec = env.vec
    sizes = [np.asarray(i["size"], np.float32) for i in env.arena_infos]
    cur, tick, C = [None] * N, [0], dict(plans=0, changed=0, unsafe=0, sure=0)
    bt0, dead_by = np.zeros((N, 6), np.int32), []

    def plan(acts):
        S, ai = vec.v.save_states(), env.get_arena_indices()
        cand = {}
        for e in range(N):
            cur[e] = None
            r = env._raw277_next[e, 0]
            E = r[15:95].reshape(5, 16); E = E[E[:, 4] > .5]
            D = r[95:239].reshape(12, 12)
            if not env.seat_alive[e, 0] or not len(E):
                continue
            rel = E[0, :2] * sizes[int(ai[e])]; d = float(np.hypot(*rel))
            if d > 14 and bool(E[0, 7] > .5):  # far away and its disc in its hand
                continue
            u = rel / max(d, 1e-6)
            own = acts[e, 0].copy()
            mine = [np.stack([own if w < EVERY else np.array([own[0], own[1], 0, 0, 0], np.float32) for w in range(H)])] + [np.stack([move(o, w, u, True) for w in range(H)]) for o in MINE]
            his = [np.stack([move(o, w, -u, True) for w in range(H)]) for o in HIS]
            cand[e] = (mine, his, d)
        res = {}

        def tryout(job):
            for b in range(0, len(job), N):
                J = job[b:b + N]
                for k, (e, *_r) in enumerate(J):
                    vec.v.load_state(k, S, e)
                A = np.zeros((N, 6, 5, H), np.float32)
                for k, (_e, _i, m, h) in enumerate(J):
                    A[k, 0], A[k, 1] = m.T, h.T
                A = np.ascontiguousarray(A.transpose(3, 0, 1, 2))
                me, en, over = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, bool)
                for w in range(H):
                    o = vec.v.step(A[w], bt0)
                    sx = np.asarray(o[6])[:, :2, 2] > 0
                    me |= sx[:, 0] & ~over; en |= sx[:, 1] & ~over
                    over |= np.asarray(o[3]) | np.asarray(o[4])
                for k, (e, i, *_r) in enumerate(J):
                    res.setdefault((e, i), []).append((me[k], en[k] and not me[k]))

        # first Mick's own move; the rest only if that can get him killed, or to look for a kill when close
        tryout([(e, 0, m[0], h) for e, (m, hs, d) in cand.items() for h in hs])
        more = []
        for e, (m, hs, d) in cand.items():
            risk = np.mean([x for x, _ in res[(e, 0)]]) > 0
            more += [(e, i, m[i], h) for i in range(1, len(m)) if risk or (mode == "guard" and d < 9 and MINE[i - 1] in ATT) for h in hs]
        tryout(more)
        for e in range(N):
            vec.v.load_state(e, S, e)
        for e in cand:
            sc = np.array([[np.mean([m for m, _ in res[(e, i)]]), np.mean([k for _, k in res[(e, i)]])] if (e, i) in res else [1., 0.] for i in range(len(MINE) + 1)])
            val = (sc[:, 1] if mode == "guard" else 0) - W * sc[:, 0]
            i = int(val.argmax())
            C["plans"] += 1; C["unsafe"] += bool(sc[:, 0].min() > 0); C["sure"] += bool(sc[:, 1].max() == 1)
            if i and val[i] > val[0] + .1:
                rel = env._raw277_next[e, 0][15:95].reshape(5, 16); rel = rel[rel[:, 4] > .5][0, :2] * sizes[int(ai[e])]
                cur[e] = (MINE[i - 1], rel / max(float(np.hypot(*rel)), 1e-6)); C["changed"] += 1

    def force(acts):
        w = tick[0] % EVERY
        if mode != "plain":
            if w == 0:
                plan(acts)
            for e in range(N):
                if cur[e] is not None and env.seat_alive[e, 0]:
                    acts[e, 0] = move(cur[e][0], w, cur[e][1], True)
        tick[0] += 1
        return acts

    def log(sx, fin):
        for e in np.nonzero(sx[:, 0, 2])[0]:
            dead_by.append("disc" if sx[e, 0, 5] else "slash" if sx[e, 0, 6] else "other")
        for e in np.nonzero(fin)[0]:
            cur[e] = None
    vec.force, vec.log = force, log
    I, t0, zero = [], time.time(), np.zeros((N, 4), np.int64)
    n = np.zeros(N, int)
    while time.time() - t0 < secs and n.min() < K:
        env.step(zero)
        for i in env.pop_infos():
            n[i["env"]] += 1
            if n[i["env"]] <= K:
                I.append(dict(win=i["win"], draw=i["draw"], ticks=i["ticks"], env=i["env"], arena=i["arena"]))
    pickle.dump(dict(opp=opp, mode=mode, seed=seed, I=I, C=C, dead_by=dead_by, T=tick[0]), open(out, "wb"))
    from collections import Counter
    print(f"{opp} {mode}: {len(I)} rounds, win {np.mean([i['win'] for i in I] or [np.nan]):.3f} draw {np.mean([i['draw'] for i in I] or [np.nan]):.3f} | {np.mean([i['ticks'] for i in I] or [np.nan]) / 60:.1f} s a round | deaths {dict(Counter(dead_by))}"
          f" | unfinished {int(np.maximum(K - n, 0).sum())} | {time.time() - t0:.0f} s, played {tick[0] / 60:.0f} s x {N} | {C}", flush=True)


if __name__ == "__main__":
    main()
