"""Why is Mick behind at a slash death? For each loss: state at death + its last swing / dash before it."""
import sys, numpy as np, collections
from multiprocessing import Pool
from allen_bot.mick_loop import Round, layout, make_bot

def one(job):
    opp, seed = job
    arena, seat = layout(seed); m = make_bot("mick"); r = Round(seed, {seat: m, 1 - seat: make_bot(opp)})
    H = []
    while not r.done:
        a = r.acts()
        s = r.env.get_snapshot(); p, e = s["players"][seat], s["players"][1 - seat]
        H.append(dict(t=r.t, why=m.why, d=float(np.hypot(p["x"] - e["x"], p["y"] - e["y"])), a=a[seat].copy(), ea=a[1 - seat].copy(),
                      msl=p["slashing"], mcd=p["slash_cd"], mst=p["is_stunned"], mda=p["dashing"], mdcd=p["dash_cd"], held=p["boomerangs_held"],
                      esl=e["slashing"], ecd=e["slash_cd"], est=e["is_stunned"], eda=e["dashing"],
                      box=bool(s.get("boundary_shrinking")) or (s["live_bounds"][2] - s["live_bounds"][0]) < 0.9 * m.size[0],
                      oob=p.get("out_of_bounds")))
        r.step(a)
    death = next((k for k in r.kills if k[2] == seat), None)
    if r.outcome() != "loss" or death is None or death[3] != "slash":
        return dict(out=r.outcome(), cause=death[3] if death else None)
    D = death[0]; h = H[D - 1]; row = dict(out="loss", cause="slash", seed=seed, D=D, box=h["box"])
    # state when the killing swing started
    ks = next((i for i in range(D - 1, max(D - 20, 0), -1) if H[i]["esl"] and not H[i - 1]["esl"]), D - 1)
    k = H[ks]
    row["kill_d"] = round(k["d"], 1)
    if k["mst"]: st = "stunned"
    elif k["held"] == 0: st = "unarmed"
    elif k["mda"] or (k["mdcd"] > 0.18): st = "post-dash lock"
    elif k["msl"] and k["mcd"] > 0.3: st = "mid own swing"
    elif k["mcd"] > 0.02: st = "on cooldown"
    else: st = "ready"
    row["state"] = st
    # Mick's last swing before that
    ls = next((i for i in range(ks, 1, -1) if H[i]["msl"] and not H[i - 1]["msl"]), None)
    if ls is not None:
        w = H[ls - 1]["why"]; row["last_swing_rule"] = w; row["swing_age"] = ks - ls; row["swing_d"] = round(H[ls]["d"], 1)
        clash = any(H[i]["mst"] and H[i]["est"] for i in range(ls, min(ls + 12, D)))
        en_sw = any(H[i]["esl"] for i in range(max(ls - 8, 0), min(ls + 8, D)))
        row["swing_result"] = "clash" if clash else ("both swung, no clash" if en_sw else "whiff (they were not swinging)")
        row["en_cd_then"] = round(H[min(ls + 12, D - 1)]["ecd"], 2); row["me_cd_then"] = round(H[min(ls + 12, D - 1)]["mcd"], 2)
    if st == "post-dash lock":
        ld = next((i for i in range(ks, 1, -1) if H[i]["a"][3] > 0.5), None)
        if ld is not None: row["dash_rule"] = H[ld]["why"]; row["dash_age"] = ks - ld; row["oob_at_dash"] = bool(H[ld]["oob"])
    if st == "ready":
        row["ready_why"] = " > ".join(dict.fromkeys(x["why"] for x in H[ks - 2:D]))
        row["pressed"] = int(sum(x["a"][4] > 0.5 for x in H[ks - 2:D]))
    return row

if __name__ == "__main__":
    opp = sys.argv[1]; n = int(sys.argv[2])
    with Pool(8) as p: R = p.map(one, [(opp, 600000 + i) for i in range(n)], chunksize=1)
    L = [r for r in R if r.get("cause") == "slash" and r["out"] == "loss"]
    print(opp, "rounds", n, "slash losses", len(L), "in box", sum(r["box"] for r in L))
    for title, sel in (("IN BOX", [r for r in L if r["box"]]), ("BEFORE BOX", [r for r in L if not r["box"]])):
        print("--", title, len(sel))
        c = collections.Counter(r["state"] for r in sel); print("  state when the killing swing started:", dict(c))
        c = collections.Counter((r["state"], r.get("swing_result"), r.get("last_swing_rule")) for r in sel if r["state"] in ("on cooldown", "mid own swing", "stunned"))
        for k, v in c.most_common(12): print("   ", v, k)
        c = collections.Counter((r.get("dash_rule"), "age<=13" if r.get("dash_age",99)<=13 else "age 14-35") for r in sel if r["state"] == "post-dash lock")
        for k, v in c.most_common(8): print("    post-dash:", v, k)
        rd = [r for r in sel if r["state"] == "ready"]
        c = collections.Counter((r["ready_why"], "pressed" if r["pressed"] else "no press") for r in rd)
        for k, v in c.most_common(8): print("    ready:", v, k)
        cd = [r for r in sel if r["state"] in ("on cooldown", "mid own swing")]
        if cd: print("    swing age (ticks) median", np.median([r["swing_age"] for r in cd]), "swing d median", np.median([r["swing_d"] for r in cd]), "kill d median", np.median([r["kill_d"] for r in cd]),
                     "en cd after my swing median", np.median([r["en_cd_then"] for r in cd]), "mine", np.median([r["me_cd_then"] for r in cd]))
