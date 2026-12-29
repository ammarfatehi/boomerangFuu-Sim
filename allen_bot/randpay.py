"""Random pay for practice bots (reward randomization, RPG, arXiv 2103.04564): every bot gets its own mix of pay for simple events (events.py). No event is a trick ("a disc kill on a stunned
enemy" is not on the list): what comes of it is the bot's business. Never for our own net.   python -m allen_bot.randpay SEED  -> the train_ppo options
D208 drew every sign on its own, from seven events. D210: eighteen events and the walk to the enemy, and every odd bot draws a temperament first, because signs that have to fit together (a dash
costs, walking up costs, the enemy's misses pay, a wall is home) come together by chance in 1 of 149 bots. The even ones stay free. Nothing brings more than CAP kills in a round (env.py),
and all of it but kill and death fades out (--shaping-anneal, --shaping-floor 0): what is left at the end is winning (Allen: "its only goal is to have a higher win rate against the frozen version")."""
import json
import shlex
import sys
from pathlib import Path

import numpy as np

from allen_bot.situations import GRID, GRID2, HE, ME, RATE, SPACE, TIME, WHAT, WHAT2, valid
from allen_bot.wildstart import STARTS

# event: (smallest, biggest) size of the pay; events.RATES and near and far per second
S, L = (.02, .1), (.05, .3)
EVENTS = {"stun": (.1, .5), "parry": L, "throw": S, "dash": (.01, .05), "slash": (.01, .05), "near": S, "far": S, "wall": S, "edge": S, "centre": S, "hide": S, "still": S, "time": S,
          "empty": S, "charge": S, "whiff": L, "graze": L, "recall": S}
COST = {"dash": (.1, .3)}  # the price when it costs. Two nets that dash dodge each other for ever (0.5 rounds a minute); one that does not is attacked at once (29) and first loses 99%: a small price never gets across
KILL, DEATH, CAP, WALK = (.3, 1.5), (0.0, 1.0), .4, .1  # a kill always pays and dying never does
LEAN = {"patient": {"dash": -1, "whiff": 1, "time": 1, "walk": -1}, "pushy": {"dash": 1, "near": 1, "time": -1, "walk": 1}, "wall": {"wall": 1, "hide": 1}, "open": {"wall": -1, "centre": 1},
        "thrower": {"throw": 1, "charge": 1, "slash": -1}, "fencer": {"slash": 1, "throw": -1, "empty": -1}}
DECK = ("patient wall", "pushy thrower", "patient fencer", "open thrower", "pushy open", "wall fencer", "patient thrower", "pushy wall", "open fencer", "patient open", "wall thrower", "pushy fencer")
GRID_FROM = 26  # D211: from this seed on the terms come from the whole grid of situations.py: anything that can happen, in any situation
# What sets the three rounds Allen won against K2 apart from K2 in them and from the rounds Allen lost (demo.py, true in all three), and what Allen said: "using the wall to bait to slash and then punishing it"
ALLEN = {"kill@after_his": 1, "slash@after_his": 1, "kill@wall": 1, "whiff@wall": 1, "time@wall": 1, "time@after_mine": -1, "his_slash@near": 1, "miss": -1}
FREE, EXTRA = 5, 2  # events of a free bot; of one with a temperament, on top of it


# D216, sweeps of 30 from seed 56 on. Pay: the even seeds take that of a bot that beat us and change it a little, the odd ones draw anew from the bigger GRID2 (Allen: "I think the half and half style makes
# sense"); a third of the odd ones is like Allen. Circumstances (Allen: "let's do the random circumstances"), dealt like cards so that every sweep has them all: the maps, how a round begins, who else it meets.
NEW_FROM, SWEEP = 56, 30
MAPS = ("rooms", "maze", "enclosed", "square", "temple", "pinball")
MAP_DECK, START_DECK, ENEMY_DECK = [""] * 12 + list(MAPS) * 3, [""] * 8 + list(STARTS) * 2, [False] * 20 + [True] * 10
WATER = ("rooms", "square")  # the only maps with water in reach before sudden death: a start at the water is on one of them
OTHER = .25  # the share of its time against the second enemy, a practice bot or one of the league; the rest is our net, for that is whom it has to beat


def temper(seed: int) -> str:
    if seed >= NEW_FROM:
        return "near" if seed % 2 == 0 else "like Allen" if seed % 3 == 2 else "grid"
    if seed >= GRID_FROM:
        return "like Allen" if seed % 3 == 2 else "grid"
    return DECK[seed // 2 % len(DECK)] if seed % 2 else "free"


def _size(r, term: str, sign: int) -> float:
    a = term.partition("@")[0]; lo, hi = (.1, .3) if a == "dash" and sign < 0 else (.2, .6) if a == "kill" else S if a in (*RATE, "throw", "slash", "dash", "recall", "catch") else L
    return round(float(r.uniform(lo, hi)) * sign, 3)


def draw_grid(seed: int) -> tuple[dict, dict]:
    """Two terms for what happens at all, and one each for a situation in space, in time and of the enemy, and one more of any kind; half of them pay, half cost, by chance. The ones like Allen
    pay for dashes and draw five of the eight terms of ALLEN."""
    r = np.random.default_rng(21100 + seed); pick = lambda xs, n=1: [str(x) for x in r.choice(sorted(xs), n, replace=False)]
    base = {"kill": round(float(r.uniform(*KILL)), 2), "death": -round(float(r.uniform(*DEATH)), 2), "walk": WALK * int(r.integers(-1, 2))}
    if temper(seed) == "like Allen":
        base["walk"] = -WALK * int(r.integers(0, 2)); sign = {"dash": -1, **{k: ALLEN[k] for k in pick(ALLEN, 5)}}
    else:  # what happens in a tenth of the rounds of somebody (our net, Mick, Juker, aimbot, Allen, random play), and every way to kill, also those nobody uses yet
        seen = json.loads((Path(__file__).parent / "terms_seen.json").read_text()); combos = [g for g in GRID if "@" in g and (g in seen or g.startswith("kill@"))]; t = pick([w for w in WHAT if w not in ("kill", "time")], 2)
        for group in (SPACE, TIME, HE, (*SPACE, *TIME, *HE, *ME)):
            t += pick([g for g in combos if g.partition("@")[2] in group and g not in t])
        sign = {k: int(r.choice((-1, 1))) for k in t}
    return base, {**{k: _size(r, k, v) for k, v in sign.items()}, "cap": round(CAP * base["kill"], 3), "fade": 1, "grid": 1}


def setup(seed: int, others: list[str] = ()) -> dict:
    """D216: the circumstances of a bot: {"maps": one map or "" for all, "start": how its rounds begin or "", "other": a second enemy or ""}"""
    sweep, i = divmod(seed - NEW_FROM, SWEEP); r = np.random.default_rng(21700 + sweep); m, s, e = (r.permutation(SWEEP)[i] for _ in range(3)); r = np.random.default_rng(21800 + seed)
    maps, start = MAP_DECK[m], START_DECK[s]
    if start.endswith("edge") and maps not in WATER: maps = WATER[s % 2]
    return {"maps": maps, "start": start, "other": str(r.choice(sorted(others))) if ENEMY_DECK[e] and others else ""}


def new_terms(r, n1: int, n2: int, n3: int, have=()) -> dict:
    """Random terms with none, one and two situations, half paying, half costing. Only what happens in a tenth of somebody's rounds, and every way to kill."""
    seen = set(json.loads((Path(__file__).parent / "terms_seen2.json").read_text())); one = [g for g in GRID2 if "@" in g and (g in seen or g.startswith("kill@"))]; t = list(have)
    pick = lambda xs: t.append(str(r.choice(sorted(set(xs) - set(t)))))
    for _ in range(n1): pick([w for w in WHAT2 if w not in ("kill", "time") and w in seen])
    for _ in range(n2): pick(one)
    for _ in range(n3):  # two at once: both have to happen with this event
        a = str(r.choice([g for g in one if sum(h.partition("@")[0] == g.partition("@")[0] for h in one) > 1])); w, _, x = a.partition("@"); pick([f"{a}@{y}" for v, _, y in (g.partition("@") for g in one) if v == w and y != x])
    return {k: _size(r, k, int(r.choice((-1, 1)))) for k in t[len(have):]}


def draw_new(seed: int, parents: dict[str, tuple[dict, dict]]) -> tuple[dict, dict, str]:
    """-> (kill, death and walking pay, pay of the other events, name of the bot it comes from). parents: name -> (base, pay) of bots that beat us"""
    r = np.random.default_rng(21600 + seed); t = temper(seed); clip = lambda v, lim: round(float(np.clip(v, *lim)), 2)
    if t == "near" and parents:
        names = sorted(parents); who = names[(seed // 2) % len(names)]; base, pay = parents[who]  # each of them equally often
        base = {"kill": clip(base["kill"] * r.uniform(.8, 1.25), KILL), "death": -clip(-base["death"] * r.uniform(.8, 1.25), DEATH), "walk": base["walk"]}
        pay = {k: round(v * float(r.uniform(.7, 1.4)), 3) for k, v in pay.items() if k not in ("cap", "fade", "grid")}
        for k in r.choice(sorted(pay), min(2, len(pay) - 1), replace=False): del pay[str(k)]
        pay.update(new_terms(r, *[(1, 1, 0), (0, 1, 1), (1, 0, 1)][int(r.integers(3))], have=pay))
    elif t == "like Allen":
        base, pay = draw_grid(seed); pay = {k: v for k, v in pay.items() if k not in ("cap", "fade", "grid")}; who = ""
    else:
        base = {"kill": round(float(r.uniform(*KILL)), 2), "death": -round(float(r.uniform(*DEATH)), 2), "walk": WALK * int(r.integers(-1, 2))}; pay, who = new_terms(r, 2, 2, 2), ""
    assert all(valid(k) for k in pay), pay
    return base, {**pay, "cap": round(CAP * base["kill"], 3), "fade": 1, "grid": 1}, who


def winners() -> dict[str, tuple[dict, dict]]:
    """Every bot of the league that a sweep made -> its pay (out/rw/NAME.json from seed 56 on). The events of seeds 1 to 25 have other names in the grid: "wall" paid for the time at a wall."""
    from allen_bot import leagueloop as ll
    out = {}
    for m in ll.load()["members"] if (ll.HOME / "league.json").exists() else []:
        k = m["name"].removeprefix("RW_")
        if m["name"].startswith("RW_") and k.isdigit() :
            f = Path("out/rw") / f"{m['name']}.json"; d = json.loads(f.read_text()) if f.exists() else None; base, pay = (d["base"], d["pay"]) if d else draw(int(k))
            out[m["name"]] = base, {f"time@{x}" if x in SPACE else x: v for x, v in pay.items()}
    return out


def enemies() -> list[str]:
    from allen_bot import leagueloop as ll
    L = ll.load() if (ll.HOME / "league.json").exists() else {"mains": [], "members": []}
    return ll.PRACTICE + ["past:" + m["net"] for m in L["mains"][:-1]] + [ll.spec(m) for m in L["members"]]


def text(base: dict, b: dict) -> str:
    s = f"--reward kill={base['kill']} win=0 death={base['death']} unarmed_death=0 throw_cost=0 parry=0 w_armed=0 w_aim=0 w_danger=0 w_nav={base['walk']}"
    return s + " --bias " + " ".join(f"{k}={v}" for k, v in b.items())


def shell(seed: int, main: str) -> str:
    """What rwq.sh needs to know, as shell assignments. From seed 56 on the draw is also kept in out/rw/RW_n.json: it depends on who was in the league by then."""
    if seed >= NEW_FROM:
        f = Path("out/rw") / f"RW_{seed}.json"
        if f.exists():
            d = json.loads(f.read_text())
        else:
            base, pay, who = draw_new(seed, winners()); d = {"seed": seed, "temper": temper(seed) + (f" {who}" if who else ""), "base": base, "pay": pay, "setup": setup(seed, enemies())}
            f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(d, indent=1))
        o, t, c = text(d["base"], d["pay"]), d["temper"], d["setup"]; dash = d["pay"].get("dash", 0) < 0
    else:
        o, t, c = options(seed), temper(seed), {"maps": "", "start": "", "other": ""}; dash = " dash=-" in o
    v = {"O": o, "T": t, "kind": "long" if dash else "normal", "steps": 6_000_000 if dash else 2_000_000, "share": 1.0 if c["start"] else .35 if dash else .8, "WHEN": c["start"], "GOOD": 2 if c["start"] else .65,
         "MAPS": c["maps"] or ",".join(MAPS), "ENEMY": f"past:{main}" + (f" {c['other']}" if c["other"] else ""), "WEIGHTS": f"{1 - OTHER} {OTHER}" if c["other"] else "1"}
    return "\n".join(f"{k}={shlex.quote(str(x))}" for k, x in v.items())


def draw(seed: int) -> tuple[dict, dict]:
    """-> (kill, death and walking pay, pay of the other events)"""
    if seed >= GRID_FROM:
        return draw_grid(seed)
    r = np.random.default_rng(21000 + seed); t = temper(seed); sign = {k: v for x in t.split() if x != "free" for k, v in LEAN[x].items()}
    base = {"kill": round(float(r.uniform(*KILL)), 2), "death": -round(float(r.uniform(*DEATH)), 2), "walk": WALK * sign.pop("walk", int(r.integers(-1, 2)))}
    left = [k for k in EVENTS if k not in sign]
    for k in r.choice(left, FREE if t == "free" else EXTRA, replace=False):
        sign[str(k)] = int(r.choice((-1, 1)))
    b = {k: round(float(r.uniform(*(COST.get(k, EVENTS[k]) if v < 0 else EVENTS[k]))) * v, 3) for k, v in sign.items()}
    return base, {**b, "cap": round(CAP * base["kill"], 3), "fade": 1}


def options(seed: int) -> str:
    return text(*draw(seed))


if __name__ == "__main__":
    print(shell(int(sys.argv[2]), sys.argv[3]) if sys.argv[1] == "shell" else options(int(sys.argv[1])))
