# D154: what does a net learn when its win rate against Mick jumps? How it kills, per checkpoint.  jumpwhy.py PROCS ROUNDS OPP net.npz [...]
# For each kill by disc: how it was thrown (distance, angle off the line, first throw or return, bounces, wall between) and what the enemy was doing at that moment.
import os, sys, numpy as np
from collections import Counter
from multiprocessing import get_context
from allen_bot import field_eval as F
from allen_bot.mickbot import MickBot
FIELD = os.environ.get("FLD", "")
def ang(a): return (a + np.pi) % (2 * np.pi) - np.pi
def go(a):
    v, opp, k, seed = a
    from tournament.backends import SimBackend
    be = F._C.setdefault("be", None) or SimBackend(record_replays=False); F._C["be"] = be; F.sd_backend(be)
    for key, spec, sd, g in ((("m", v), v, seed, False), (("o", opp), opp, seed + 101, True)):
        if key not in F._C: F._C[key] = MickBot(seed=sd) if spec == "mick" else F._make(spec, sd, g)
    A, B = F._C[("m", v)], F._C[("o", opp)]; A.seed = seed; ar = F.EVENT_DUEL_MAPS[(k // 2) % 6]; s = k % 2
    if be._env is None: be.play_round([A, B], ar, 1)
    env = be._env
    if not hasattr(env, "_snap0"): env._snap0 = env.get_snapshot
    T = []
    def snap():
        x = env._snap0(); T.append(x); return x
    env.get_snapshot = snap
    r = be.play_round([A, B] if s == 0 else [B, A], ar, seed)
    out = dict(v=v, win=r.winner_seat == s, ar=ar, sec=len(T) / 60 - 1.45, cause=None, died=None, throws=0, slashes=0, dashes=0)
    P = lambda t, i: next(p for p in T[t]["players"] if p["id"] == i)
    B_ = lambda t: [b for b in T[t]["boomerangs"] if b.get("owner_id", b.get("owner")) == s]
    held = [P(t, s)["boomerangs_held"] > 0 for t in range(len(T))]
    thr = [t for t in range(1, len(T)) if held[t - 1] and not held[t]]
    out["throws"] = len(thr)
    for q, n in (("slashing", "slashes"), ("dashing", "dashes")):
        z = [P(t, s)[q] for t in range(len(T))]; out[n] = sum(z[t] and not z[t - 1] for t in range(1, len(T)))
    # the first contact: the first tick one of us is stunned or dead, what I did in the 20 ticks before, whether he slashed, and how the round ended
    out["open"] = "no contact"
    for t in range(1, len(T)):
        m, h = P(t, s), P(t, 1 - s)
        if m["is_stunned"] or h["is_stunned"] or not (m["alive"] and h["alive"]):
            w = range(max(t - 20, 0), t + 1); did = lambda i, q: any(P(z, i)[q] for z in w)
            mine = "slash" if did(s, "slashing") else "dash" if did(s, "dashing") else "disc" if not held[t] else "walk"
            his = "slash" if did(1 - s, "slashing") else "dash" if did(1 - s, "dashing") else "-"
            res = "I die" if not m["alive"] else "he dies" if not h["alive"] else "both stunned" if m["is_stunned"] and h["is_stunned"] else "he is stunned" if h["is_stunned"] else "I am stunned"
            out["open"] = f"me {mine}, he {his}: {res}"; break
    for t, x in enumerate(T):
        for e in x.get("events", []):
            if e["type"] != "kill": continue
            if e["victim_id"] == s and out["cause"] is None and out["died"] is None: out["died"] = str(e["cause"])
            if e["victim_id"] == 1 - s and out["cause"] is None:
                out["cause"] = str(e["cause"]); me, he = P(max(t - 1, 0), s), P(max(t - 1, 0), 1 - s)
                if out["cause"] == "boomerang" and e.get("killer_id") == s and [q for q in thr if q <= t]:
                    q = max(q for q in thr if q <= t); m, h = P(q, s), P(q, 1 - s); d = np.hypot(h["x"] - m["x"], h["y"] - m["y"])
                    path = [b for w in range(q, t + 1) for b in B_(w)[:1]]; V = np.array([[b["vx"], b["vy"]] for b in path], float).reshape(-1, 2); go_ = np.hypot(*V.T) > 2
                    head = np.arctan2(V[:, 1], V[:, 0]); turn = np.abs(ang(np.diff(head)))
                    first = head[np.argmax(go_)] if go_.any() else np.nan
                    was = [P(w, 1 - s) for w in range(max(q - 12, 0), q + 1)]
                    out.update(flight=(t - q) / 60, dist=float(d), off=float(abs(ang(first - np.arctan2(h["y"] - m["y"], h["x"] - m["x"])))) * 57.3, bounce=int((turn[go_[1:]] > .5).sum()),
                        at=q / 60, nth=len([z for z in thr if z <= q]), e_slashcd=h["slash_cd"] > .02 or h["slashing"], e_dash=any(p["dashing"] for p in was), e_dashcd=h["dash_cd"] > .02, e_stun=h["is_stunned"], e_disc=h["boomerangs_held"] > 0, e_charge=h["charging"],
                        charge=max(P(w, s)["charge_level"] for w in range(max(q - 40, 0), q + 1)), kd=float(np.hypot(he["x"] - me["x"], he["y"] - me["y"])), k_slashcd=he["slash_cd"] > .02, k_dash=he["dashing"], k_stun=he["is_stunned"], k_disc=he["boomerangs_held"] > 0, m_dash=any(P(w, s)["dashing"] for w in range(max(q - 20, 0), q + 1)))
    return out
if __name__ == "__main__":
    opp = sys.argv[3]
    if opp not in ("mick", "juker"):
        from pathlib import Path
        from tournament.submissions import find_submissions
        opp = next(f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(FIELD))[0] if opp in e["name"].lower())
    J = [(v, opp, k, 33000000 + 7 * k) for k in range(int(sys.argv[2])) for v in sys.argv[4:]]; G = {}
    with get_context("spawn").Pool(int(sys.argv[1])) as Q:
        for r in Q.imap_unordered(go, J, chunksize=4): G.setdefault(r["v"], []).append(r)
    for v in sys.argv[4:]:
        R = G[v]; n = len(R); K = [r for r in R if "flight" in r]; mean = lambda k: np.mean([r[k] for r in R])
        print(f"\n{os.path.basename(v)} win {mean('win'):.2f} n{n} {mean('sec'):.1f}s | a round: {mean('throws'):.2f} throws {mean('slashes'):.2f} slashes {mean('dashes'):.2f} dashes | kills {dict(Counter(r['cause'] for r in R if r['cause']).most_common(3))} deaths {dict(Counter(r['died'] for r in R if r['died']).most_common(3))}")
        if len(K) > 5:
            md = lambda k: np.median([r[k] for r in K]); sh = lambda k: np.mean([float(r[k]) for r in K])
            print(f"  disc kills {len(K) / n:.2f}: median thrown at {md('at'):.1f}s from {md('dist'):.1f} units, {md('off'):.0f} deg off the line, flight {md('flight'):.2f}s, charge {sh('charge'):.2f}; bounced {np.mean([r['bounce'] > 0 for r in K]):.0%}, first throw {np.mean([r['nth'] == 1 for r in K]):.0%}, I had just dashed {sh('m_dash'):.0%}")
            print("  he, at the throw: " + ", ".join(f"{k[2:]} {sh(k):.0%}" for k in ("e_slashcd", "e_dash", "e_dashcd", "e_stun", "e_disc", "e_charge")) + " | at the hit: " + ", ".join(f"{k[2:]} {sh(k):.0%}" for k in ("k_slashcd", "k_dash", "k_stun", "k_disc")) + f", {md('kd'):.1f} units away")
        C = Counter(r["open"] for r in R)
        for c, m in C.most_common(8):
            if m >= .03 * n: print(f"    first contact {c:40s} {m / n:4.0%} of rounds, I win {np.mean([r['win'] for r in R if r['open'] == c]):.0%}")
