"""Row 223 (Allen: "if our bot punches another bot and makes them drop their boomerang ... we've taught it to pick it up?"): a disc knocked out of a hand is nobody's, whoever walks there first has it.
How often does that happen, who gets it, how fast, and who wins the round then?
   python -m allen_bot.probes.loosedisc NET.pt FOE.pt[,FOE.pt ..] [SECONDS a match=150] [OUT.json] [free | own]
   free (as it is now), own: does the router's place "my disc" take in such a disc, or only his own? (ALLEN_LOOSE, goals.py)"""
import json
import os
import sys
from pathlib import Path

import numpy as np

EACH = 12


def count(net: str, foes: list, seconds: int = 150, seed: int = 7) -> dict:
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot.features import DISC_FEAT_DIM as W, DISC_SLICE_START as D, N_DISC, OPP_SLICE_START as O
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    N = EACH * len(foes); env, p = _duel(net, foes, N, seed, each=EACH); run = Runner(p, N)
    was = np.zeros(N, bool); now, done, here, rounds, wins, asked, there, foes_ = [{} for _ in range(N)], [], [[] for _ in range(N)], 0, 0.0, 0, 0, np.zeros((len(foes), 2))
    for t in range(seconds * 30):
        with torch.no_grad():
            x = np.array(env.learner_obs()); L = run.logits(torch.from_numpy(x))
        a = np.stack([torch.multinomial(torch.softmax(y, -1), 1)[:, 0].numpy() for y in L], -1)
        wh = env.arena_wh[env.get_arena_indices()][:N]; q = x[:, D:D + N_DISC * W].reshape(N, N_DISC, W); tag = env.fe.fix.tag[:N]
        loose = (q[..., 6] > .5) & (abs(q[..., 7] - .5) < .1); foe = x[:, O:O + 2] * wh
        for e in range(N):
            me = {float(tag[e, j]): (q[e, j, :2] * wh[e]) for j in np.nonzero(loose[e])[0]}
            for k, v in me.items():
                if k not in now[e]: now[e][k] = dict(t0=t, mine=bool(was[e] and x[e, 6] < .5), d0=float(np.hypot(*v)), f0=float(np.hypot(*(v - foe[e]))), i_armed=bool(x[e, 6] > .5), he_armed=bool(x[e, O + 7] > .5))
                now[e][k].update(me=float(np.hypot(*v)), he=float(np.hypot(*(v - foe[e]))), t1=t)
            for k in [k for k in now[e] if k not in me]:
                z = now[e].pop(k); z["who"] = "me" if z["me"] < min(z["he"], 3.0) else "he" if z["he"] < 3.0 else "nobody"; here[e].append(z)
        was = x[:, 6] > .5
        if getattr(env, "navigator", None) is not None:  # without a disc of his own out and none in the hand: is he sent to the free one?
            k = loose.any(1) & ~was & ~((q[..., 6] > .5) & (q[..., 7] > .9)).any(1); asked += k.sum(); there += (k & (env.navigator.goals.seen[:N] == 1)).sum()
        env.step(a); run.reset(env.ended)
        for i in env.pop_infos():
            e = i["env"]; rounds += 1; w = i["win"] + .5 * i["draw"] * (not i["win"]); wins += w; foes_[e // EACH] += 1, w
            for k in list(now[e]): z = now[e].pop(k); z["who"] = "nobody"; here[e].append(z)
            done += [{**z, "won": w, "foe": Path(foes[e // EACH]).stem} for z in here[e]]; here[e] = []
    return dict(net=Path(net).stem, rounds=rounds, won=wins / max(rounds, 1), sent=there / max(asked, 1), by_foe={Path(f).stem: list(map(float, v)) for f, v in zip(foes, foes_)}, events=done)


def show(r: dict) -> None:
    E = r["events"]; f = lambda z: f"{np.mean(z):.0%}" if len(z) else "-"
    print(f"{r['net']}: {r['rounds']} rounds, won {r['won']:.0%}; a disc knocked out of a hand {len(E)} times, {100 * len(E) / max(r['rounds'], 1):.0f} in 100 rounds; the router sends him to a free one in {r['sent']:.0%} of the time there is one (and none of his own)")
    for say, S in (("mine, knocked out by him", [z for z in E if z["mine"]]), ("his, knocked out by me", [z for z in E if not z["mine"]])):
        if not S: continue
        print(f"   {say}: {len(S)}. Who had it next: " + ", ".join(f"{w} {f([z['who'] == w for z in S])}" + (f" (after {np.mean([z['t1'] - z['t0'] for z in S if z['who'] == w]) / 30:.1f} s, rounds won {f([z['won'] for z in S if z['who'] == w])})" if any(z["who"] == w for z in S) else "") for w in ("me", "he", "nobody"))
              + f" | I was nearer at the start in {f([z['d0'] < z['f0'] for z in S])}, and then had it {f([z['who'] == 'me' for z in S if z['d0'] < z['f0']])}")


if __name__ == "__main__":
    from allen_bot.boxes import MAPS
    os.environ.setdefault("ALLEN_ARENAS", MAPS); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    if len(sys.argv) > 5: os.environ["ALLEN_LOOSE"] = {"free": "1", "own": "0"}[sys.argv[5]]
    r = count(sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 150); show(r)
    if len(sys.argv) > 4: json.dump(r, open(sys.argv[4], "w"))
