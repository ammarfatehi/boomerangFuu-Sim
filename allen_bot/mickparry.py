# How does MickBot die to each field bot, and does the lethal throw follow a parry? mickparry.py PROCS ROUNDS
import sys, numpy as np
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from allen_bot import field_eval as F
import os; FIELD = os.path.expanduser("~/bfu-field")
def go(a):
    on, opp, k, seed = a
    from tournament.backends import SimBackend
    be = F._C.setdefault("be", None) or SimBackend(record_replays=False); F._C["be"] = be
    ar = F.EVENT_DUEL_MAPS[(k // 2) % 6]; s = k % 2
    if ("o", opp) not in F._C: F._C[("o", opp)] = F._make(opp, seed + 101, True)
    if "m" not in F._C: F._C["m"] = F._make("mick", seed, False)
    A, B = F._C["m"], F._C[("o", opp)]
    if be._env is None: be.play_round([A, B], ar, 1)
    env = be._env; ev = []; cd = {}
    if not hasattr(env, "_snap0"): env._snap0 = env.get_snapshot
    def snap():
        x = env._snap0(); ev.extend(x.get("events", [])); q = x["players"]; cd[x.get("tick", -1)] = (q[s]["slash_cd"], q[1 - s]["boomerangs_held"], float(np.hypot(q[0]["x"] - q[1]["x"], q[0]["y"] - q[1]["y"]))); return x
    env.get_snapshot = snap
    r = be.play_round([A, B] if s == 0 else [B, A], ar, seed)
    return on, s, r.winner_seat, ev, cd
if __name__ == "__main__":
    from tournament.submissions import find_submissions
    O = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(FIELD))[0] if e["owner"] != "allen"}
    n = int(sys.argv[2]); J = [(on, p, k, 4242 + 7 * k) for on, p in O.items() for k in range(n)]; G = {}
    with get_context("spawn").Pool(int(sys.argv[1])) as P:
        for r in P.imap(go, J, chunksize=4): G.setdefault(r[0], []).append(r[1:])
    shown = 0
    for on, R in G.items():
        TH = []; PL = []; cause = Counter(); par = Counter(); gap = []; thr_gap = []; disc = 0
        for s, w, ev, cd in R:
            seen = set(); E = []
            for e in ev:
                key = (e["type"], e.get("tick"), e.get("killer_id"), e.get("victim_id"))
                if key not in seen: seen.add(key); E.append(e)
            pa = [e for e in E if e["type"] == "parry"]
            if pa and shown < 2: print("sample parry", pa[0]); shown += 1
            for e in pa: par["mick" if e.get("killer_id") == s else "enemy"] += 1
            dt = next((e["tick"] for e in E if e["type"] == "kill" and e.get("victim_id") == s and e.get("cause") == "boomerang" and e.get("killer_id") != s), None)
            tt = [e["tick"] for e in E if e["type"] == "throw" and e.get("killer_id") == 1 - s]; pt = [e["tick"] for e in pa if e.get("killer_id") == s]
            near = lambda t: min(cd, key=lambda q: abs(q - t))
            for i, t in enumerate(tt):
                if dt is not None and t > dt: break
                prev = [q for q in pt if q <= t]; leth = dt is not None and (i + 1 == len(tt) or tt[i + 1] > dt)
                c = cd[near(t)] if cd else (np.nan,) * 3
                TH.append(((t - prev[-1]) / 60 if prev else 99, leth, c[0], c[2], (dt - t) / 60 if leth else np.nan))
            for q in pt:
                nx = [t for t in tt if t > q]; PL.append(((nx[0] - q) / 60 if nx else 99, dt is not None and 0 <= dt - q <= 60))
            for e in E:
                if e["type"] == "kill" and e.get("victim_id") == s:
                    c = str(e.get("cause")) + ("(self)" if e.get("killer_id") == s else ""); cause[c] += 1
                    if c == "boomerang":
                        disc += 1; T = [x["tick"] for x in E if x["type"] == "throw" and x.get("killer_id") == 1 - s and x["tick"] <= e["tick"]]
                        Q = [x["tick"] for x in pa if x["tick"] <= e["tick"]]
                        if Q: gap.append((e["tick"] - Q[-1]) / 60)
                        if Q and T: thr_gap.append((T[-1] - Q[-1]) / 60)
                    break
        L = sum(cause.values()); g = np.array(gap); t = np.array(thr_gap)
        print(f"{on}: n{len(R)} mick wins {np.mean([w == s for s, w, *_ in R]):.2f} | deaths {L}: {dict(cause.most_common(5))} | parries a round mick {par['mick']/len(R):.2f} enemy {par['enemy']/len(R):.2f}")
        print(f"   disc deaths {disc}: any parry before {len(g)}, a parry in last 1 s {(g <= 1).sum()}, 2 s {(g <= 2).sum()} | lethal throw came within .5 s after a parry {((t >= 0) & (t <= .5)).sum()}, 1 s {((t >= 0) & (t <= 1)).sum()}, parry after the lethal throw {(t < 0).sum()}", flush=True)
        TH = np.array(TH, float).reshape(-1, 5); PL = np.array(PL, float).reshape(-1, 2)
        for lab, m in (("within .5 s after a Mick parry", TH[:, 0] <= .5), ("all others", TH[:, 0] > .5)):
            x = TH[m]; y = x[x[:, 1] == 1]
            if len(x): print(f"   enemy throws {lab}: {len(x)}, kill Mick {x[:, 1].mean():.0%} | Mick's slash still on cooldown at the throw {(x[:, 2] > 0).mean():.0%} | distance {np.median(x[:, 3]):.1f} | kill comes {np.median(y[:, 4]) if len(y) else np.nan:.2f} s later")
        if len(PL): print(f"   Mick parries {len(PL)}: enemy throws again within .5 s {(PL[:, 0] <= .5).mean():.0%} (median gap {np.median(PL[:, 0]):.2f} s), Mick dead to a disc within 1 s {PL[:, 1].mean():.0%}", flush=True)
