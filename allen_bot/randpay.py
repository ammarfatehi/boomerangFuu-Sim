"""Random pay for practice bots (reward randomization, RPG, arXiv 2103.04564): every bot gets its own mix of pay for simple events (events.py). No event is a trick ("a disc kill on a stunned
enemy" is not on the list): what comes of it is the bot's business. Never for our own net.   python -m allen_bot.randpay SEED  -> the train_ppo options
D208 drew every sign on its own, from seven events. D210: eighteen events and the walk to the enemy, and every odd bot draws a temperament first, because signs that have to fit together (a dash
costs, walking up costs, the enemy's misses pay, a wall is home) come together by chance in 1 of 149 bots. The even ones stay free. Nothing brings more than CAP kills in a round (env.py),
and all of it but kill and death fades out (--shaping-anneal, --shaping-floor 0): what is left at the end is winning (Allen: "its only goal is to have a higher win rate against the frozen version")."""
import sys

import numpy as np

# event: (smallest, biggest) size of the pay; events.RATES and near and far per second
S, L = (.02, .1), (.05, .3)
EVENTS = {"stun": (.1, .5), "parry": L, "throw": S, "dash": (.01, .05), "slash": (.01, .05), "near": S, "far": S, "wall": S, "edge": S, "centre": S, "hide": S, "still": S, "time": S,
          "empty": S, "charge": S, "whiff": L, "graze": L, "recall": S}
COST = {"dash": (.1, .3)}  # the price when it costs. Two nets that dash dodge each other for ever (0.5 rounds a minute); one that does not is attacked at once (29) and first loses 99%: a small price never gets across
KILL, DEATH, CAP, WALK = (.3, 1.5), (0.0, 1.0), .4, .1  # a kill always pays and dying never does
LEAN = {"patient": {"dash": -1, "whiff": 1, "time": 1, "walk": -1}, "pushy": {"dash": 1, "near": 1, "time": -1, "walk": 1}, "wall": {"wall": 1, "hide": 1}, "open": {"wall": -1, "centre": 1},
        "thrower": {"throw": 1, "charge": 1, "slash": -1}, "fencer": {"slash": 1, "throw": -1, "empty": -1}}
DECK = ("patient wall", "pushy thrower", "patient fencer", "open thrower", "pushy open", "wall fencer", "patient thrower", "pushy wall", "open fencer", "patient open", "wall thrower", "pushy fencer")
MISS, SINCE = (.05, .3), 26  # from this seed on every bot also pays for a slash that hits nothing (Allen: "do we have one for like penalizing a bot that misses slashes?")
FREE, EXTRA = 5, 2  # events of a free bot; of one with a temperament, on top of it


def temper(seed: int) -> str:
    return DECK[seed // 2 % len(DECK)] if seed % 2 else "free"


def draw(seed: int) -> tuple[dict, dict]:
    """-> (kill, death and walking pay, pay of the other events)"""
    r = np.random.default_rng(21000 + seed); t = temper(seed); sign = {k: v for x in t.split() if x != "free" for k, v in LEAN[x].items()}
    base = {"kill": round(float(r.uniform(*KILL)), 2), "death": -round(float(r.uniform(*DEATH)), 2), "walk": WALK * sign.pop("walk", int(r.integers(-1, 2)))}
    left = [k for k in EVENTS if k not in sign]
    for k in r.choice(left, FREE if t == "free" else EXTRA, replace=False):
        sign[str(k)] = int(r.choice((-1, 1)))
    b = {k: round(float(r.uniform(*(COST.get(k, EVENTS[k]) if v < 0 else EVENTS[k]))) * v, 3) for k, v in sign.items()}
    if seed >= SINCE:
        b["miss"] = -round(float(r.uniform(*MISS)), 3)
    return base, {**b, "cap": round(CAP * base["kill"], 3), "fade": 1}


def options(seed: int) -> str:
    base, b = draw(seed)
    s = f"--reward kill={base['kill']} win=0 death={base['death']} unarmed_death=0 throw_cost=0 parry=0 w_armed=0 w_aim=0 w_danger=0 w_nav={base['walk']}"
    return s + " --bias " + " ".join(f"{k}={v}" for k, v in b.items())


if __name__ == "__main__":
    print(options(int(sys.argv[1])))
