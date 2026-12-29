"""D217: several nets against the same league: leaguecmp.py PROCS OUT.json NAME=NET.pt ...  Whole rounds of each net against main0, every league member and the outside bots (env OUTSIDE), as leagueloop.check plays them (same seeds, so the numbers can be laid side by side). Pairs already in OUT.json are skipped."""
import json, os, sys
from allen_bot import leagueloop as L
if __name__ == "__main__":
    procs, out = int(sys.argv[1]), sys.argv[2]; nets = [x.split("=") for x in sys.argv[3:]]; A = L.load()
    G = {"main0": [("main0", "past:" + A["mains"][0]["net"])], "members": [(m["name"], L.spec(m)) for m in A["members"]], "outside": [(n, "past:" + f) for n, f in (x.split("=") for x in os.environ["OUTSIDE"].split())]}
    R = json.load(open(out)) if os.path.exists(out) else {}; who = [(g, o, s) for g in G for o, s in G[g]]
    for n, f in nets:
        todo = [(o, s) for g, o, s in who if f"{n} {o}" not in R]
        M = L.matches(procs, [(n, f, s) for _, s in todo]) if todo else {}
        for o, s in todo: R[f"{n} {o}"] = [M[n, s][0], M[n, s][1], L.DRAWS[n, s]]
        json.dump(R, open(out, "w"))
        print(n, " ".join(f"{g} {sum(R[f'{n} {o}'][0] for o, _ in G[g]) / len(G[g]):.1f}" for g in G), "| members at 50 or more:", sum(R[f"{n} {o}"][0] >= 50 for o, _ in G["members"]), flush=True)
