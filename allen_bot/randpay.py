"""D208: random pay for practice bots (reward randomization, RPG, arXiv 2103.04564): every bot gets its own random mix of pay for simple events. No event is a trick ("a disc kill on a
stunned enemy" is not on the list): what comes of it is the bot's business. Never for our own net.   python -m allen_bot.randpay SEED  -> the train_ppo options"""
import sys

import numpy as np

# event: (smallest, biggest) size of the pay. Per event, near and far per second.
EVENTS = {"stun": (.1, .5), "parry": (.05, .3), "throw": (.02, .1), "dash": (.01, .05), "slash": (.01, .05), "near": (.02, .1), "far": (.02, .1)}
KILL, DEATH = (.3, 1.5), (0.0, 1.0)  # a kill always pays and dying never does
SIGNS = (1, 1, -1, -1, 0, 0, 0, 0)  # of every eight bots two are paid for an event, two pay for it and four don't care, in random order. Free coin flips made all of the first six dislike throwing


def draw(seed: int) -> tuple[dict, dict]:
    """-> (kill and death pay, pay of the other events)"""
    r = np.random.default_rng(20800 + seed); deal = np.random.default_rng(208 + (seed - 1) // 8)
    sign = {k: int(deal.permutation(SIGNS)[(seed - 1) % 8]) for k in EVENTS}
    base = {"kill": round(float(r.uniform(*KILL)), 2), "death": -round(float(r.uniform(*DEATH)), 2)}
    return base, {k: round(float(r.uniform(lo, hi)) * sign[k], 3) for k, (lo, hi) in EVENTS.items() if sign[k]}


def options(seed: int) -> str:
    base, b = draw(seed)
    s = f"--reward kill={base['kill']} win=0 death={base['death']} unarmed_death=0 throw_cost=0 parry=0 w_armed=0 w_aim=0 w_danger=0 w_nav=0.1"
    return s + (" --bias " + " ".join(f"{k}={v}" for k, v in b.items()) if b else "")


if __name__ == "__main__":
    print(options(int(sys.argv[1])))
