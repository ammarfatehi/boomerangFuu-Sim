"""D213, Allen's loop: "we get all of these bots, and we get the original bot, and we just add them to the league, and then we have this bot train a bunch of steps against these to generalize and try to
beat all of these, and then from there we just repeat it again".   The shell part is loop.sh; league/league.json holds {"mains": [...], "members": [...]}; nobody ever leaves.
  python -m allen_bot.leagueloop start NET.pt                    the original bot
  python -m allen_bot.leagueloop join PROCS ROUND NAME=NET.pt .. every bot plays the newest main; 60% over 100 rounds or more = it joins
  python -m allen_bot.leagueloop pool                            POOL and weights for xs.sh: practice bots, all mains, all members
  python -m allen_bot.leagueloop check PROCS ROUND NEW.pt        new and old main against everybody in the league and against bots nobody trained against (OUTSIDE); the new one takes over if it does better in the league
The exam (Ammar, Chiraag, Ian) is not in here: it is written down after a round and decides nothing (Allen)."""
import json
import os
import shutil
import sys
from pathlib import Path

HOME = Path(os.environ.get("LEAGUE", "league"))
BAR, ENOUGH, STEPS, SEEDS = 60.0, int(os.environ.get("LL_ENOUGH", 100)), int(os.environ.get("LL_STEPS", 2000)), (11, 12, 13)  # the two in the environment are for a short try of the whole loop
X = os.environ.get("BFU_TRAIN", os.path.expanduser("~/src/bfu-train"))
PRACTICE = ["mickbot", "juker", f"{X}/runs/xs/ns_s2/final.pt", f"{X}/runs/xs/hot_s1/final.pt", f"{X}/runs/xs/mid_s1/final.pt", f"{X}/ckpt/d73.pt", "aimbot:1.0"]
FLOOR = 0.05


def load() -> dict:
    return json.loads((HOME / "league.json").read_text())


def save(L: dict) -> None:
    HOME.mkdir(parents=True, exist_ok=True); t = HOME / "league.tmp"; t.write_text(json.dumps(L, indent=1)); t.replace(HOME / "league.json")


def keep_copy(name: str, net: str) -> str:
    """The league has its own copy: a run folder may be cleaned up."""
    d = HOME / "nets"; d.mkdir(parents=True, exist_ok=True); f = d / f"{name}.pt"
    if not f.exists(): shutil.copyfile(net, f)
    return str(f.resolve())


def joins(win: float, rounds: float) -> bool:
    return win >= BAR and rounds >= ENOUGH


def pool(L: dict) -> tuple[list[str], list[float]]:
    """Who is played how much: (1 - win rate)^2, measured on while training (--pool-live), so whoever beats us most is played most and nobody less than the floor. These are only the first guesses."""
    names = PRACTICE + ["past:" + m["net"] for m in L["mains"]] + ["past:" + m["net"] for m in L["members"]]
    first = [.75] * len(PRACTICE) + [.5] * len(L["mains"]) + [1 - m["win"] / 100 for m in L["members"]]
    return names, [round(max(FLOOR, (1 - p) ** 2), 4) for p in first]


def matches(procs: int, pairs: list[tuple[str, str, str]]) -> dict[tuple[str, str], tuple[float, float]]:
    """(name, net, opponent) -> {(name, opponent): (win %, rounds)}"""
    from multiprocessing import get_context
    from allen_bot.playstyle import FEATS, play
    w = FEATS.index("win %"); out = {}
    with get_context("spawn").Pool(procs) as P: R = P.map(play, [(n, f, o, s, STEPS) for n, f, o in pairs for s in SEEDS], chunksize=1)
    for n, _, o in pairs:
        r = [x for x in R if x[0] == n and x[1] == o]; t = sum(x[5] for x in r); out[n, o] = (sum(x[5] * x[3][w] for x in r) / max(t, 1), t)
    return out


def join(procs: int, rnd: int, nets: dict[str, str]) -> int:
    L = load(); main = L["mains"][-1]; have = {m["name"] for m in L["members"]}; nets = {n: f for n, f in nets.items() if n not in have}
    M = matches(procs, [(n, f, "past:" + main["net"]) for n, f in nets.items()]); new = 0
    for n, f in nets.items():
        w, t = M[n, "past:" + main["net"]]; ok = joins(w, t); new += ok; print(f"{'JOINS' if ok else '     '} {n:9s} beats {main['name']} in {w:5.1f}% of {t:.0f} rounds", flush=True)
        if ok: L["members"].append({"name": n, "net": keep_copy(n, f), "round": rnd, "win": round(w, 1), "against": main["name"]})
    save(L); print(f"round {rnd}: {new} new, {len(L['members'])} members, {len(L['mains'])} mains"); return new


def takes_over(new: list[float], old: list[float]) -> bool:
    return sum(new) > sum(old)


def check(procs: int, rnd: int, net: str) -> None:
    L = load(); old = L["mains"][-1]; name = f"main{rnd}"; groups = [("practice", [(Path(p).parent.name if p.endswith("final.pt") else Path(p).stem, p) for p in PRACTICE]),
        ("mains", [(m["name"], "past:" + m["net"]) for m in L["mains"]]), ("members", [(m["name"], "past:" + m["net"]) for m in L["members"]]),
        ("outside", [(n, "past:" + f) for n, f in (x.split("=") for x in os.environ.get("OUTSIDE", "").split())])]
    M = matches(procs, [(n, f, o) for n, f in ((name, net), (old["name"], old["net"])) for _, g in groups for _, o in g if not (n == old["name"] and o == "past:" + old["net"])]); M[old["name"], "past:" + old["net"]] = (50.0, 0)
    a, b = {}, {}
    for t, g in groups:
        for who, o in g: print(f"{t:9s} {who:12s} {name} {M[name, o][0]:5.1f}% of {M[name, o][1]:4.0f}   {old['name']} {M[old['name'], o][0]:5.1f}% of {M[old['name'], o][1]:4.0f}")
        a[t], b[t] = ([M[n, o][0] for _, o in g] for n in (name, old["name"]))
        if g: print(f"MEAN {t:9s} {name} {sum(a[t]) / len(g):5.1f}%   {old['name']} {sum(b[t]) / len(g):5.1f}%", flush=True)
    league = lambda x: [v for t in ("practice", "mains", "members") for v in x[t]]; ok = takes_over(league(a), league(b))
    if ok: L["mains"].append({"name": name, "net": keep_copy(name, net), "round": rnd}); save(L)
    print(f"VERDICT round {rnd}: {name if ok else old['name']} is the main; it beats {sum(v >= 50 for v in a['members'])} of {len(a['members'])} members (before {sum(v >= 50 for v in b['members'])})")


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "start": save({"mains": [{"name": "main0", "net": keep_copy("main0", a[0]), "round": 0}], "members": []})
    elif c == "join": sys.exit(0 if join(int(a[0]), int(a[1]), dict(x.split("=") for x in a[2:])) else 9)
    elif c == "pool": n, w = pool(load()); print(" ".join(n)); print("--pool-weights " + " ".join(map(str, w)))
    elif c == "main": print(load()["mains"][-1]["net"])
    elif c == "check": check(int(a[0]), int(a[1]), a[2])
    else: raise SystemExit(__doc__)
