# D119: of the rounds we lose to a disc, how often was that disc being recalled? Simulator truth. recdeath.py ROUNDS CK [CK ..]
import sys, os, glob, numpy as np
from multiprocessing import get_context
def go(a):
    ck, opp, seed, n = a
    from allen_bot.field_eval import EVENT_DUEL_MAPS, _make
    from tournament.backends import SimBackend
    net = _make(ck, seed, False); foe = _make(opp, seed + 1, True); B = {m: SimBackend(record_replays=False) for m in EVENT_DUEL_MAPS}; out = []; S = {}
    act0, reset0 = net.act, net.reset
    def reset(): S.clear(); S.update(rec=0, ago=99, rows=0, r=0); reset0()
    def act(o):
        s = S["be"]._env._sim.get_snapshot(); p = {q["id"]: q for q in s["players"]}; me, he = p[0], p[1]
        S["rec"] = S["rec"] + 1 if he["retrieving"] else 0; S["ago"] = 0 if he["retrieving"] else S["ago"] + 1
        if me["alive"] and he["alive"]:
            S["rows"] += 1; S["r"] += he["retrieving"]
            S["out"] = S.get("out", 0) + any(b["owner_id"] == 1 for b in s["boomerangs"])
            d = [np.hypot(b["x"] - me["x"], b["y"] - me["y"]) for b in s["boomerangs"] if b.get("owner_id", b.get("owner")) == 1 and not b.get("held", False)]
            S["last"] = (S["rec"], S["ago"], min(d) if d else 99., he["slashing"], np.hypot(he["x"] - me["x"], he["y"] - me["y"]))
        return act0(o)
    net.act, net.reset = act, reset
    for k in range(n):
        m = EVENT_DUEL_MAPS[(seed + k) % 6]; S0 = B[m]
        def reset(be=S0): S.clear(); S.update(rec=0, ago=99, rows=0, r=0, be=be); reset0()
        net.reset = reset; reset(); S0.play_round([net, foe], m, seed * 1000 + k)
        p = {q["id"]: q for q in S0._env._sim.get_snapshot()["players"]}
        if "last" in S: out.append((p[0]["alive"], p[1]["alive"], S["rows"], S["r"], *S["last"]))
    return ck, opp, np.array(out, float)
if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    from allen_bot.submission_v2 import export
    from tournament.submissions import find_submissions
    O = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(os.path.expanduser("~/bfu-field")))[0] if e["owner"] != "allen"}
    n = int(sys.argv[1]); J = []; nm = {}
    for c in sys.argv[2:]:
        f = os.path.join(tempfile.mkdtemp(), "me.npz"); export(c, f); nm[f] = c.split("/")[-2]; J += [(f, s, k, n // 2) for s in O.values() for k in (1, 2)]
    ino = {v: k for k, v in O.items()}
    with get_context("spawn").Pool(5) as P: R = P.map(go, J, chunksize=1)
    for s in O.values():
        x = np.concatenate([r[2] for r in R if r[1] == s]); L = (x[:, 0] == 0) & (x[:, 1] == 1); disc = L & (x[:, 6] < 3) & ~((x[:, 7] > 0) & (x[:, 8] < 3)); W = (x[:, 0] == 1) & (x[:, 1] == 0)
        q = lambda v: "/".join(f"{a:.1f}" for a in np.percentile(v, [10, 50, 90])) if len(v) else "-"
        out = x[:, 6] < 99
        print(f"   check: losses {L.sum()}: its disc out {(L & out).sum()}, disc distance 10/50/90% {q(x[L & out, 6])}, player distance {q(x[L, 8])}, it was slashing {(L & (x[:, 7] > 0)).sum()}, draws/other {(~L & ~W).sum()}, disc out but not recalling {(L & out & (x[:, 5] > 3)).sum()}")
        rc = disc & (x[:, 5] <= 3); lg = disc & (x[:, 4] >= 13)
        print(f"{ino[s][:28]:28s} rounds {len(x)} we win {W.mean():.0%} lose {L.sum()} | enemy recalling {x[:, 3].sum() / x[:, 2].sum():.1%} of the time | losses with its disc within 3 units: {disc.sum()}, recalled in that last moment {rc.sum()} ({rc.sum() / max(1, L.sum()):.0%} of all losses), for over .22 s {lg.sum()}", flush=True)
    print("ALLDONE")
