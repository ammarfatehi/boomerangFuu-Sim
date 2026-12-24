# D131: a net against other nets in the real match code: win, lose, draw and how we die. huntm.py NET ROUNDS OPP [OPP ..]  (names in runs/xs)
import sys, tempfile, numpy as np
from collections import Counter
def go(a):
    me, op, k0, n = a
    import torch; torch.set_num_threads(1)
    from allen_bot import field_eval as F
    from tournament.backends import SimBackend
    A, B = F._make(me, 1, False), F._make(op, 2, False); W = L = D = 0; C = Counter(); t = []
    be = {m: SimBackend(record_replays=False) for m in F.EVENT_DUEL_MAPS}
    for k in range(k0, k0 + n):
        ar = F.EVENT_DUEL_MAPS[(k // 2) % 6]; s = k % 2; b = be[ar]; A.seed = k
        if b._env is None: b.play_round([A, B], ar, 1)
        env = b._env
        if not hasattr(env, "_s0"): env._s0 = env.get_snapshot
        ev = []
        def snap(env=env): x = env._s0(); ev.extend(x.get("events", [])); return x
        env.get_snapshot = snap
        r = b.play_round([A, B] if s == 0 else [B, A], ar, 9000 + k); t.append(r.ticks / 60); W += r.winner_seat == s; D += r.winner_seat is None; L += r.winner_seat == 1 - s
        for e in ev:
            if e.get("type") == "kill" and e.get("victim_id") == s: C[str(e.get("cause")) + ("(self)" if e.get("killer_id") == s else "")] += 1
    return op, W, L, D, C, t
if __name__ == "__main__":
    from multiprocessing import get_context
    from allen_bot.submission_v2 import export
    d = tempfile.mkdtemp(); me = d + "/me.npz"; export(f"runs/xs/{sys.argv[1]}/final.pt", me); J = []; N = {}
    for n in sys.argv[3:]: p = f"{d}/{n}.npz"; export(f"runs/xs/{n}/final.pt", p); N[p] = n; J += [(me, p, k, 12) for k in range(0, int(sys.argv[2]), 12)]
    with get_context("spawn").Pool(6) as P: R = P.map(go, J, chunksize=1)
    for p, n in N.items():
        r = [x for x in R if x[0] == p]; T = sum((x[5] for x in r), []); C = sum((x[4] for x in r), Counter()); z = len(T)
        print(f"{sys.argv[1]} vs {n:9s} real match: win {sum(x[1] for x in r)/z:.2f} lose {sum(x[2] for x in r)/z:.2f} draw {sum(x[3] for x in r)/z:.2f} (n {z}) {np.mean(T):.1f} s | we die: " + " ".join(f"{k} {v/max(sum(C.values()),1):.0%}" for k, v in C.most_common(4)), flush=True)
