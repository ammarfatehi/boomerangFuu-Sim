"""D225: does a net know the exact scripts it trained against by heart? It plays Juker and Mick with one number of theirs changed; a net that only knows the originals drops against the neighbours on both sides.
  python -m allen_bot.scriptvar PROCS NAME=NET.pt ...        (144 whole rounds a pair, ended as the tournament does; Python scripts, so slow)"""
import os
import sys
from multiprocessing import get_context

V = {"juker": [dict(band=b) for b in (5.5, 7.0, 8.4, 9.8, 11.2)] + [dict(DASH_CD_FULL=.70), dict(EVADE_LATE=1)],
     "mickbot": [dict(), dict(STANDOFF=2.8), dict(STANDOFF=6.0), dict(KEEP_OUT=4.5), dict(KEEP_OUT=8.5), dict(SLAM_RANGE=5.0), dict(AIM_COS=.85)]}


def one(job):
    name, net, kind, k, seed = job; os.environ["ALLEN_RUST_BOTS"] = "0"; c = V[kind][k]
    import allen_bot.juker as J
    import allen_bot.mick_pool as P
    import allen_bot.mickbot as M
    from allen_bot.leagueloop import duel
    for m in (M, J):
        for a in ("STANDOFF", "KEEP_OUT", "SLAM_RANGE", "AIM_COS", "DASH_CD_FULL"):
            if hasattr(m, a): m.__dict__.setdefault("_was", {}).setdefault(a, getattr(m, a)); setattr(m, a, c.get(a, m._was[a]))
    P.SCRIPT_KINDS["juker"] = lambda: J.Juker(band=c.get("band", 8.4))
    return (name, kind, k), duel((name, net, kind, seed))[2:]


if __name__ == "__main__":
    V["juker"] = [x for x in V["juker"] if "EVADE_LATE" not in x]; nets = dict(x.split("=") for x in sys.argv[2:]); from allen_bot.leagueloop import SEEDS
    jobs = [(n, f, k, i, s) for n, f in nets.items() for k in V for i in range(len(V[k])) for s in SEEDS]
    with get_context("spawn").Pool(int(sys.argv[1])) as p: R = p.map(one, jobs, chunksize=1)
    for k in V:
        for i, c in enumerate(V[k]):
            t = []
            for n in nets: r = [x[1] for x in R if x[0] == (n, k, i)]; t.append(f"{n} {100 * sum(x[0] for x in r) / sum(x[2] for x in r):5.1f}% (drawn {100 * sum(x[1] for x in r) / sum(x[2] for x in r):4.1f})")
            print(f"{k:8s} {str(c or 'as it is'):24s} " + "   ".join(t), flush=True)
