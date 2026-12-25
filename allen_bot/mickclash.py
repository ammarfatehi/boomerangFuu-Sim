# After two slashes clash: who throws, how soon, does it kill Mick?  clash.py PROCS ROUNDS OPP
import os, sys, numpy as np
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from allen_bot import field_eval as F
def go(a):
    opp, k, seed = a
    from tournament.backends import SimBackend
    be = F._C.setdefault("be", None) or SimBackend(record_replays=False); F._C["be"] = be
    ar = F.EVENT_DUEL_MAPS[(k // 2) % 6]; s = k % 2
    if "o" not in F._C: F._C["o"] = F._make(opp, seed + 101, True); F._C["m"] = F._make("mick", seed, False)
    A, B = F._C["m"], F._C["o"]
    if be._env is None: be.play_round([A, B], ar, 1)
    env = be._env; ev = []; st = {}
    if not hasattr(env, "_snap0"): env._snap0 = env.get_snapshot
    def snap():
        x = env._snap0(); ev.extend(x.get("events", [])); q = x["players"]
        st[x["tick"]] = tuple((q[i]["slash_cd"], q[i].get("stun_timer", 0) or 0, q[i]["boomerangs_held"]) for i in (s, 1 - s)); return x
    env.get_snapshot = snap
    r = be.play_round([A, B] if s == 0 else [B, A], ar, seed)
    return s, r.winner_seat, ev, st
if __name__ == "__main__":
    from tournament.submissions import find_submissions
    O = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path("C:/Users/Allen/src/bfu-release/submissions"))[0] if e["owner"] != "allen"}
    n = int(sys.argv[2])
    with get_context("spawn").Pool(int(sys.argv[1])) as P: R = P.map(go, [(O[sys.argv[3]], k, 4242 + 7 * k) for k in range(n)], chunksize=4)
    types = Counter(e["type"] for r in R for e in r[2]); nc = 0; gaps = []; mg = []; kill = Counter(); deaths = Counter(); discd = 0; after = []; cds = []; L = []
    for s, w, ev, st in R:
        cl = [e["tick"] for e in ev if e["type"] in ("clash", "slash_clash", "melee_clash", "sword_clash")]
        th = [e["tick"] for e in ev if e["type"] == "throw" and e.get("killer_id") == 1 - s]
        kd = next((e for e in ev if e["type"] == "kill" and e.get("victim_id") == s), None)
        if kd: deaths[str(kd.get("cause"))] += 1
        for c in sorted(set(cl)):
            nc += 1; t = next((x for x in th if x > c), None); gaps.append((t - c) / 60 if t else np.inf)
            z = st.get(c) or st.get(c + 1); 
            if z: cds.append((z[0][0], z[1][0], z[0][1], z[1][1]))
            if t is not None:
                z = st.get(t) or st.get(t + 1)
                if z and t - c <= 90: mg.append(z[0][0] > 0)
        if kd and kd.get("cause") == "boomerang":
            discd += 1; T = [x for x in th if x <= kd["tick"]]; C = [c for c in cl if T and c <= T[-1]]
            if C: after.append((T[-1] - C[-1]) / 60)
            if C and T[-1] - C[-1] <= 120:
                t0, c0 = T[-1], C[-1]; z = st.get(t0) or st.get(t0 + 1); I = lambda ty: [e["tick"] for e in ev if e["type"] == ty and e.get("killer_id") == s and c0 < e["tick"] <= t0]
                sl, da = I("slash"), I("dash"); L.append((bool(sl), (t0 - sl[-1]) / 60 if sl else np.nan, (sl[0] - c0) / 60 if sl else np.nan, z[0][0] > 0 if z else np.nan, bool(da) and (t0 - da[-1]) < 45, (kd["tick"] - t0) / 60, (t0 - c0) / 60, z[0][2] if z else np.nan))
    g, a = np.array(gaps), np.array(after)
    print(f"{sys.argv[3]} n{n} Mick wins {np.mean([r[0] == r[1] for r in R]):.2f} deaths {dict(deaths)} events {dict(types)}")
    if nc: print(f"  clashes {nc}: he throws within .85 s {(g <= .85).mean():.0%}, 1 s {(g <= 1).mean():.0%}, 1.5 s {(g <= 1.5).mean():.0%}; fastest {g.min():.2f} s; cooldown right after, Mick/enemy {np.round(np.median(cds, 0)[:2], 2) if cds else '-'}, stun {np.round(np.median(cds, 0)[2:], 2) if cds else '-'}; Mick's slash not back when he throws {np.mean(mg) if mg else np.nan:.0%}")
    print(f"  Mick's boomerang deaths {discd}: lethal throw within .85 s of a clash {(a <= .85).sum()}, 1 s {(a <= 1).sum()}, 1.5 s {(a <= 1.5).sum()}, 2 s {(a <= 2).sum()}")

    L = np.array(L, float)
    if len(L): print(f"  those {len(L)} deaths: Mick slashed again after the clash {L[:,0].mean():.0%}, first {np.nanmedian(L[:,2]):.2f} s after it, and {np.nanmedian(L[:,1]):.2f} s before the throw | slash not back at the throw {np.nanmean(L[:,3]):.0%} | dash spent {L[:,4].mean():.0%} | both spent {np.nanmean(L[:,3]*L[:,4]):.0%} | holds a disc {np.nanmean(L[:,7]>0):.0%} | throw {np.median(L[:,6]):.2f} s after the clash, death {np.median(L[:,5]):.2f} s after the throw")
