"""D136: tables from mickroot.py pickles.   python -m allen_bot.mickroot_show runs/mr/full-*.pkl"""
import pickle
import sys
from collections import Counter

import numpy as np

from allen_bot.mickroot import LAGS, OPTS

R = [pickle.load(open(f, "rb")) for f in sys.argv[1:]]
name = lambda o: f"{OPTS[o][0]} {int(round(np.degrees(OPTS[o][1])))}deg" + (f" +{OPTS[o][2]}t" if OPTS[o][2] else "")
for r in R + ([None] if len(R) > 1 else []):
    D = r["deaths"] if r else [d for x in R for d in x["deaths"]]
    print("\n==", (f"{r['opp']}: Mick wins {r['win']:.2f} of {r['rounds']} rounds; deaths by {dict(Counter(r['causes']))}") if r else "ALL OPPONENTS")
    print(" s before death | n | Mick plays on: lives | a move exists that saves him, first try | and works again (>=5 of 6) | also kills | share of the moves that save him")
    for lag in LAGS:
        d = [x for x in D if x["lag"] == lag]
        if not d:
            continue
        own = np.mean([np.mean([a for a, _ in x["again"].get(0, [(0, 0)])]) for x in d])
        some = np.mean([any(v for o, v in x["first"].items() if o) for x in d])
        rob = np.mean([any(np.mean([a for a, _ in v]) >= .8 for o, v in x["again"].items() if o) for x in d])
        kill = np.mean([any(np.mean([b for _, b in v]) >= .8 for o, v in x["again"].items() if o) for x in d])
        print(f" {lag:4.1f} | {len(d)} | {own:.2f} | {some:.2f} | {rob:.2f} | {kill:.2f} | {np.mean([np.mean([v for o, v in x['first'].items() if o]) for x in d]):.2f}")
    d = [x for x in D if x["lag"] == .3]
    c = Counter(OPTS[o][0] for x in d for o in {min((o for o, v in x["first"].items() if o and v), default=0)} if o)
    print(" 0.3 s before, saves by kind:", {k: round(np.mean([any(v for o, v in x["first"].items() if o and OPTS[o][0] == k) for x in d]), 2) for k in ("walk", "dash", "slash", "dash+slash", "stand", "throw")}, "armed", round(np.mean([x["info"]["me_armed"] for x in d]), 2))
T = [t for r in R for t in r["table"]]
for kind, sel in (("random moments", lambda t: t["kind"] == "random"), *((f"{l} s before a death", lambda t, l=l: t.get("lag") == l) for l in (.2, .5, 1.0)), *((f"CONTROL {l} s before Mick's own kill", lambda t, l=l: t.get("klag") == l) for l in (.1, .2, .5))):
    t = [x for x in T if sel(x)]
    if t:
        print(f"\n{kind}: n {len(t)} | certain kill for Mick {np.mean([x['sure_kill'] for x in t]):.2f} | certain kill for the enemy {np.mean([x['his_sure'] for x in t]):.2f}"
              f" | every single attack has an answer {np.mean([x['any_answer'] == 1 for x in t]):.2f} | one move safe against all {np.mean([x['one_safe'] for x in t]):.2f} (safest move survives {np.mean([x['safest'] for x in t]):.3f})")
print("\nrandom moments by distance: n | certain kill | best kill chance against random moves | one move safe | enemy unarmed or stunned share")
t = [x for x in T if x["kind"] == "random"]
for a, b in ((0, 3), (3, 5), (5, 8), (8, 12), (12, 99)):
    q = [x for x in t if a <= x["info"]["d"] < b]
    if q:
        print(f" {a:2d}-{b:2d} | {len(q)} | {np.mean([x['sure_kill'] for x in q]):.2f} | {np.mean([x['best_kill'] for x in q]):.2f} | {np.mean([x['one_safe'] for x in q]):.2f} | {np.mean([not x['info']['en_armed'] or x['info']['en_stun'] for x in q]):.2f}")
s = [x for x in T if x["sure_kill"]]
print("certain kills:", Counter(OPTS[o][0] for x in s for o in set(x["sure_kill_opts"][:1])), "| enemy armed", [int(x["info"]["en_armed"]) for x in s][:30], "| stunned", sum(x["info"]["en_stun"] for x in s), "| distance", [round(x["info"]["d"], 1) for x in s][:30])
