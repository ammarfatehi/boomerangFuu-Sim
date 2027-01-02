"""Row 226 (Allen: "It does not seem like the bot is aware that I'm across the portal"): how often is the portal of Maze the shorter way to the enemy, and who goes through it?
   python -m allen_bot.probes.portals [ALLEN_PORTAL=0 ..] NET.pt FOE.pt[,FOE.pt ..] [SECONDS a match=90]      (a foe may be mickbot)"""
import os
import sys
from pathlib import Path

import numpy as np

EACH = 12


def count(net: str, foe: str, seconds: int = 90, seed: int = 7) -> dict:
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    env, p = _duel(net, [foe], EACH, seed, each=EACH); run = Runner(p, EACH)
    T = env.sims[0].get_map_info()["teleportals"] if hasattr(env, "sims") else MOUTHS
    A, B = (np.array([t["shape"]["cx"], t["shape"]["cy"]], np.float32) for t in T); n = lambda v: np.linalg.norm(v, axis=-1)
    look = far = mine = his = rounds = 0; was = None; wins = 0.0
    for t in range(seconds * 30):
        with torch.no_grad():
            L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
        a = np.stack([torch.multinomial(torch.softmax(y, -1), 1)[:, 0].numpy() for y in L], -1)
        half = env.arena_wh[env.get_arena_indices()][:, None] * .5; P = env.obs[:, :2, :2] * half; live = env.alive[:, :2].all(1)
        if was is not None:
            j = (n(P - was) > 5) & (live & alive & ~env.ended)[:, None]; mine += j[:, 0].sum(); his += j[:, 1].sum()
        d = n(P[:, 0] - P[:, 1]); via = np.minimum(n(P[:, 0] - A) + n(P[:, 1] - B), n(P[:, 0] - B) + n(P[:, 1] - A)); look += live.sum(); far += (live & (via < d - 3)).sum(); was, alive = P.copy(), live.copy()
        env.step(a); run.reset(env.ended)
        for i in env.pop_infos():
            rounds += 1; wins += i["win"] + .5 * i["draw"] * (not i["win"])
    return dict(net=Path(net).stem, foe=Path(foe).stem, rounds=rounds, won=wins / max(rounds, 1), shorter=far / max(look, 1), mine=int(mine), his=int(his))


MOUTHS = [dict(shape=dict(cx=12.987, cy=1.994)), dict(shape=dict(cx=-10.139, cy=-5.126))]  # Maze

if __name__ == "__main__":
    os.environ["ALLEN_ARENAS"] = "maze"; os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    said = [x for x in sys.argv[1:] if x.startswith("ALLEN_")]; os.environ.update(x.split("=") for x in said); sys.argv = [x for x in sys.argv if x not in said]; print(*said)
    for foe in sys.argv[2].split(","):
        r = count(sys.argv[1], foe, int(sys.argv[3]) if len(sys.argv) > 3 else 90)
        print(f"{r['net']} against {r['foe']}: {r['rounds']} rounds, won {r['won']:.0%}; the portal is 3 or more shorter in {r['shorter']:.0%} of the time; trips through it: he {r['mine']}, the other {r['his']}", flush=True)
