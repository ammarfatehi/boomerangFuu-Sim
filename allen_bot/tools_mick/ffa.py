"""FFA pods on the frozen release sim, tournament rules (5 rounds a match, seats rotate, a point per kill)."""
import sys, json, numpy as np
from multiprocessing import Pool
from allen_bot.mick_loop import make_bot, ARENAS

def match(job):
    names, seed = job
    from tournament.backends import SimBackend
    be = SimBackend(record_replays=False)
    arena = ARENAS[seed % len(ARENAS)]
    bots = {n: make_bot(n.split("#")[0]) for n in names}
    n = len(names)
    out = {p: dict(kills=0, wins=0, place=0, rounds=0) for p in names}
    for r in range(5):
        seating = names[r % n:] + names[:r % n]
        res = be.play_round([bots[p] for p in seating], arena, seed * 7919 + 1009 * r)
        pl = res.placements(n)
        for s, p in enumerate(seating):
            out[p]["kills"] += res.kills[s]; out[p]["place"] += pl[s]; out[p]["rounds"] += 1
            out[p]["wins"] += int(res.winner_seat == s)
    top = max(v["kills"] for v in out.values())
    lead = [p for p in names if out[p]["kills"] == top]
    for p in names: out[p]["mwin"] = (1.0 / len(lead)) if p in lead else 0.0
    return out

if __name__ == "__main__":
    names = sys.argv[1].split(","); n = int(sys.argv[2]); start = int(sys.argv[3]) if len(sys.argv) > 3 else 500000
    # rotate the listing order so no bot always gets the same starting seat
    jobs = [(names[i % len(names):] + names[:i % len(names)], start + i) for i in range(n)]
    with Pool(8) as p:
        R = p.map(match, jobs, chunksize=1)
    print("pod", names, "matches", n)
    for nm in names:
        k = sum(r[nm]["kills"] for r in R); rd = sum(r[nm]["rounds"] for r in R)
        print(f"  {nm:8s} kills/round {k / rd:.2f}  round wins {sum(r[nm]['wins'] for r in R) / rd:.2f}  avg place {sum(r[nm]['place'] for r in R) / rd:.2f}  matches won (most kills) {sum(r[nm]['mwin'] for r in R):.1f}/{n}", flush=True)
