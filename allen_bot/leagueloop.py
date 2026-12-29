"""D213, Allen's loop: "we get all of these bots, and we get the original bot, and we just add them to the league, and then we have this bot train a bunch of steps against these to generalize and try to
beat all of these, and then from there we just repeat it again".   The shell part is loop.sh; league/league.json holds {"mains": [...], "members": [...]}; nobody ever leaves.
  python -m allen_bot.leagueloop start NET.pt                    the original bot
  python -m allen_bot.leagueloop join PROCS ROUND NAME=NET.pt .. every bot plays the newest main; 60% over 100 rounds or more = it joins
                                                                 (D216) or 60% in its own circumstances, out/rw/NAME.json; then our net meets it there
  python -m allen_bot.leagueloop pool                            POOL and weights for xs.sh: practice bots, all mains, all members
  python -m allen_bot.leagueloop check PROCS ROUND NEW.pt        new and old main against everybody in the league and against bots nobody trained against (OUTSIDE); the new one takes over if it does better in the league and has not forgotten the practice bots (HOLD)
The exam (Ammar, Chiraag, Ian) is not in here: it is written down after a round and decides nothing (Allen)."""
import json
import os
import shutil
import sys
from pathlib import Path

HOME = Path(os.environ.get("LEAGUE", "league"))
BAR, ENOUGH, STEPS, SEEDS = 60.0, int(os.environ.get("LL_ENOUGH", 100)), int(os.environ.get("LL_STEPS", 4500)), (11, 12, 13)  # the two in the environment are for a short try of the whole loop
X = os.environ.get("BFU_TRAIN", os.path.expanduser("~/src/bfu-train"))
PRACTICE = ["mickbot", "juker", f"{X}/runs/xs/ns_s2/final.pt", f"{X}/runs/xs/hot_s1/final.pt", f"{X}/runs/xs/mid_s1/final.pt", f"{X}/ckpt/d73.pt", "aimbot:1.0"]
FLOOR = 0.05
EDGE_PTS = 10.0  # D216: this many points better than our own net does from the same start
SHARE = 0.8  # D218, D223: the practice bots keep this much of the time together (half of it for the league cost 6 points against the tournament bots, a fifth nothing). With all by (1 - win rate)^2 fifteen members, all of our own family, took 84%, the practice bots got 11% and our net forgot them, and strangers with them
RECIPE = [2, 2, .5, .5, .5, 2, 2]  # D222: how they share it, as in the recipe; by (1 - win rate)^2 the three weak ones got a third of it
HOLD = 3.0  # and a net that lost more points than this against them, compared with the best main so far, is no new main however well it does in the league
FIRST = 2  # rounds per place: 24 places, 3 seeds = 144 rounds a pair
DRAWS = {}  # (name, opponent) -> % of rounds in which both killed each other or died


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


def spec(m: dict) -> str:
    """A member as an enemy; one that only beats us in its own circumstances is met in them (snapshot.where_of)."""
    return "past:" + m["net"] + (m.get("where") or "")


def where(name: str) -> str:
    """"@MAPS@START" of a bot of a sweep, "" when it has no circumstances of its own"""
    f = Path("out/rw") / f"{name}.json"; c = json.loads(f.read_text())["setup"] if f.exists() else {}
    return f"@{c['maps'] or 'all'}@{c['start'] or 'any'}" if c.get("maps") or c.get("start") else ""


def pool(L: dict) -> tuple[list[str], list[float]]:
    """Who is played how much: (1 - win rate)^2, measured on while training (--pool-live), so whoever beats us most is played most and nobody less than the floor. These are only the first guesses."""
    names = PRACTICE + ["past:" + m["net"] for m in L["mains"]] + [spec(m) for m in L["members"]]
    first = [.75] * len(PRACTICE) + [.5] * len(L["mains"]) + [1 - m["win"] / 100 for m in L["members"]]
    return names, [round(max(FLOOR, (1 - p) ** 2), 4) for p in first]


def duel(job):
    """FIRST rounds of every one of 24 places, each to its end -> (name, opponent, wins, draws, rounds). Counting whatever ends in a fixed time instead counts quick rounds too often: RW_4 seemed to
    win 70% and won 3 of 11 whole rounds, the others were stand-offs in which both died in the end."""
    name, net, opp, seed = job
    import numpy as np
    import torch
    from allen_bot.fastnet import attach_all
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.snapshot import where_of
    maps, before = where_of(opp)[0], os.environ.get("ALLEN_ARENAS")
    if maps: os.environ["ALLEN_ARENAS"] = ",".join(maps)  # this process plays other pairs after this one
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False); N = 24
    try: env, p = _duel(net, opp, N, seed, early=False)  # D220: a win of the league is a win of the tournament; in sudden death the winner often dies too
    finally:
        if before is not None: os.environ["ALLEN_ARENAS"] = before
    attach_all(env, p); run = Runner(p, N); n = np.zeros(N, int); w = d = 0
    with torch.no_grad():
        for _ in range(STEPS):
            env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1)); run.reset(env.ended)
            for x in env.pop_infos():
                if x.get("mid") == "wild_early": continue  # over before the random play of its start was
                if n[x["env"]] < FIRST: n[x["env"]] += 1; w += x["win"] > 0; d += x["draw"] > 0
            if (n >= FIRST).all(): break
    return name, opp, int(w), int(d), int(n.sum())


def matches(procs: int, pairs: list[tuple[str, str, str]]) -> dict[tuple[str, str], tuple[float, float]]:
    """(name, net, opponent) -> {(name, opponent): (won % of all rounds, a draw is not won; rounds)}"""
    from multiprocessing import get_context
    out = {}
    with get_context("spawn").Pool(procs) as P: R = P.map(duel, [(n, f, o, s) for n, f, o in pairs for s in SEEDS], chunksize=1)
    for n, _, o in pairs:
        r = [x for x in R if x[0] == n and x[1] == o]; t = sum(x[4] for x in r); out[n, o] = (100 * sum(x[2] for x in r) / max(t, 1), t); DRAWS[n, o] = 100 * sum(x[3] for x in r) / max(t, 1)
    return out


def join(procs: int, rnd: int, nets: dict[str, str]) -> int:
    L = load(); main = L["mains"][-1]; have = {m["name"] for m in L["members"]}; nets = {n: f for n, f in nets.items() if n not in have}
    # D216, "beats ours overall or just in its own circumstances": there it is our net that plays, against the bot in its circumstances. Some starts are a gift (the enemy is stunned), so our own net gets the same start too
    W = {n: where(n) for n in nets}; me, mine = main["name"], "past:" + main["net"]; starts = sorted({w for w in W.values() if w and not w.endswith("@any")})
    M = matches(procs, [(n, f, mine) for n, f in nets.items()] + [(me, main["net"], f"past:{f}{W[n]}") for n, f in nets.items() if W[n]] + [(me, main["net"], mine + w) for w in starts]); new = 0
    his = lambda o: (100 - M[me, o][0] - DRAWS.get((me, o), 0), M[me, o][1])
    for n, f in nets.items():
        w, t = M[n, mine]; ok = joins(w, t); at, gift = "", 0.0; every = f"{w:5.1f}% of {t:.0f} rounds, {DRAWS.get((n, mine), 0):.0f}% drawn"  # RW_68: its 81% on its own map was printed as its score everywhere
        if W[n]:
            v, k = his(f"past:{f}{W[n]}"); ours = his(mine + W[n])[0] if W[n] in starts else 50.0; there = joins(v, k) and v >= ours + EDGE_PTS
            print(f"      {n:9s} in its own circumstances {W[n]}: {v:5.1f}% of {k:.0f} rounds (our own net from the same start {ours:.1f}%){'  BEATS US THERE' if there else ''}")
            if there and not ok: w, t, at, ok, gift = v, k, W[n], True, round(ours - 50, 1)
        new += ok; print(f"{'JOINS' if ok else '     '} {n:9s} beats {main['name']} in {every}{', joins for ' + at if at else ''}", flush=True)
        if ok: L["members"].append({"name": n, "net": keep_copy(n, f), "round": rnd, "win": round(w, 1), "against": main["name"], "where": at + (f"@{gift}" if at and gift else "")})
    save(L); print(f"round {rnd}: {new} new, {len(L['members'])} members, {len(L['mains'])} mains"); return new


def takes_over(new: list[float], old: list[float], practice: float = 100.0, best: float = 0.0) -> bool:
    return sum(new) > sum(old) and practice >= best - HOLD


def check(procs: int, rnd: int, net: str) -> None:
    L = load(); old = L["mains"][-1]; name = f"main{rnd}"; groups = [("practice", [(Path(p).parent.name if p.endswith("final.pt") else Path(p).stem, p) for p in PRACTICE]),
        ("mains", [(m["name"], "past:" + m["net"]) for m in L["mains"]]), ("members", [(m["name"], spec(m)) for m in L["members"]]),
        ("outside", [(n, "past:" + f) for n, f in (x.split("=") for x in os.environ.get("OUTSIDE", "").split())])]
    M = matches(procs, [(n, f, o) for n, f in ((name, net), (old["name"], old["net"])) for _, g in groups for _, o in g if not (n == old["name"] and o == "past:" + old["net"])]); M[old["name"], "past:" + old["net"]] = (50.0, 0)
    a, b = {}, {}
    for t, g in groups:
        for who, o in g: print(f"{t:9s} {who:12s} {name} {M[name, o][0]:5.1f}% of {M[name, o][1]:4.0f}   {old['name']} {M[old['name'], o][0]:5.1f}% of {M[old['name'], o][1]:4.0f}")
        a[t], b[t] = ([M[n, o][0] for _, o in g] for n in (name, old["name"]))
        if g: print(f"MEAN {t:9s} {name} {sum(a[t]) / len(g):5.1f}%   {old['name']} {sum(b[t]) / len(g):5.1f}%", flush=True)
    league = lambda x: [v for t in ("practice", "mains", "members") for v in x[t]]; mean = lambda x: round(sum(x) / len(x), 1); now, best = mean(a["practice"]), max([mean(b["practice"])] + [m["practice"] for m in L["mains"] if "practice" in m])
    ok = takes_over(league(a), league(b), now, best); held = now >= best - HOLD; print(f"PRACTICE {now} against {best} of the best main: {'held' if held else 'FORGOTTEN, no new main'}"); old["practice"] = mean(b["practice"])
    if ok: L["mains"].append({"name": name, "net": keep_copy(name, net), "round": rnd, "practice": now})
    save(L)
    print(f"VERDICT round {rnd}: {name if ok else old['name']} is the main; it beats {sum(v >= 50 for v in a['members'])} of {len(a['members'])} members (before {sum(v >= 50 for v in b['members'])})")


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "start": save({"mains": [{"name": "main0", "net": keep_copy("main0", a[0]), "round": 0}], "members": []})
    elif c == "join": sys.exit(0 if join(int(a[0]), int(a[1]), dict(x.split("=") for x in a[2:])) else 9)
    elif c == "pool": n, w = pool(load()); print(" ".join(n)); print("--pool-weights " + " ".join(map(str, w)) + f" --pool-keep {len(PRACTICE)} {SHARE} --pool-keep-as " + " ".join(map(str, RECIPE)))
    elif c == "main": print(load()["mains"][-1]["net"])
    elif c == "check": check(int(a[0]), int(a[1]), a[2])
    else: raise SystemExit(__doc__)
