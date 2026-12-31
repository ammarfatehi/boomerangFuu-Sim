"""How does a net fight, and is it still the bot it was? The five-column grid of D266 (weapon, dashes, distance, walls), counted by the training's own `box_` rewards, so that the count and the pay cannot disagree.
   python -m allen_bot.boxes PROCS OUT.json PARENT.pt NET.pt [NET.pt ..] [--foes past:NET.pt ..] [--steps 1200] [--seeds 11]
The parent comes first. For every other net: its box, how strong it is, and whether it KEEPS its parent's style. `bfu style PLAN` calls this.
Four foes that fight unlike each other, not PC_s55 alone, whom the boxes in league.toml are measured against (that box is shown too): Edge bot 2 killed PC_s55 with the map in 49% of its kills and ten others in 28% (D269)."""
import argparse
import json
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np

WEAPONS = ("slash", "direct", "bounce", "recall", "map")
FOES = tuple(f"past:~/.bfu/league/{n}.pt" for n in ("PC_s55", "ALW_1", "SA_118", "GP_far"))  # the first one is the one of league.toml
MAPS = "rooms,maze,enclosed,square,temple,pinball"
# side of the line, and how far it has to be across to count as another style: about three standard errors of 100 kills
LINES = dict(dashes=(25.0, 5.0), close=(50.0, 15.0), wall=(45.0, 15.0))
HALF = 0.5  # it keeps at least this much of its parent's main weapon: Edge bot 2 went from 82% map kills to 37% and the map was still first (D269)


def play(job) -> dict:
    net, foe, steps, seed, n = job
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    from allen_bot import env as E
    from allen_bot import preflight as F
    from allen_bot.lstm import Runner
    old = E.AllenVecEnv.__init__

    def init(self, *a, **k):
        old(self, *a, **{**k, "bias": dict.fromkeys(E.BOXES, 1.0)})
    E.AllenVecEnv.__init__ = init
    try:
        env, p = F._duel(net, foe, n, seed)
    finally:
        E.AllenVecEnv.__init__ = old
    was = [np.zeros(n, bool)]
    run, real, q = Runner(p, n), env._bias_pay, dict(net=net, foe=foe, seed=seed, rounds=0, won=0, drawn=0, ticks=0, dashes=0, game_kills=0, kills=[])

    def spy(stats, obs2, up, alive_now, live, wh, fin):
        env.kill_box = None
        pay = real(stats, obs2, up, alive_now, live, wh, fin)
        kill = (stats[:, 0, 0] > 0) & live
        q["ticks"] += int(live.sum())
        on = obs2[:, 0, 9] > 0.5
        q["dashes"] += int((live & (~fin & on & ~was[0] | fin & (stats[:, 0, 13] > 0))).sum())  # when a round ends, obs2 is of the next one
        was[0] = on & ~fin
        q["game_kills"] += int(kill.sum())
        if kill.any() and env.kill_box is not None:
            how, far, wall = env.kill_box
            for w in WEAPONS:
                q["kills"] += [(w, round(float(far[e]), 2), round(float(wall[e]), 2)) for e in np.nonzero(how[w] & kill)[0]]
        return pay
    env._bias_pay = spy
    with torch.no_grad():
        for _ in range(steps):
            env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1))
            run.reset(env.ended)
            for x in env.pop_infos():
                q["rounds"] += 1
                q["won"] += int(x["win"])
                q["drawn"] += int(x["draw"])
    return q


def summed(rows: list[dict]) -> dict:
    """the box of one net, from all its rounds"""
    q = {k: sum((r[k] for r in rows), [] if k == "kills" else 0) for k in ("rounds", "won", "drawn", "ticks", "dashes", "kills")}
    n = len(q["kills"])
    c = {w: sum(k[0] == w for k in q["kills"]) for w in WEAPONS}
    main = max(WEAPONS, key=lambda w: c[w])
    own = [k for k in q["kills"] if k[0] == main]
    pct = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else 0.0
    r = dict(weapon=main, kills=n, own=len(own), share={w: round(100 * c[w] / max(n, 1), 1) for w in WEAPONS}, dashes=round(q["dashes"] / max(q["ticks"] / 3600, 1e-9), 1),
             close=pct([k[1] <= 4.5 for k in own]), wall=pct([k[2] >= 0.5 for k in own]), rounds=q["rounds"], win=round(100 * (q["won"] + 0.5 * q["drawn"]) / max(q["rounds"], 1), 1))
    return {**r, "box": box(r)}


def box(r: dict) -> str:
    side = {k: r[k] >= line for k, (line, _) in LINES.items()}
    return f"{r['weapon']} {'many' if side['dashes'] else 'few'} {'close' if side['close'] else 'far'} {'wall' if side['wall'] else 'open'}"


def lost(parent: dict, r: dict) -> list[str]:
    """what of its parent's style a net has lost; empty: it keeps it"""
    out = [] if r["own"] >= 10 else [f"only {r['own']} kills of its main kind"]
    if r["share"][parent["weapon"]] < max(r["share"].values()):
        out.append(f"kills mostly by {r['weapon']}, no longer by {parent['weapon']} ({parent['share'][parent['weapon']]:.0f}% -> {r['share'][parent['weapon']]:.0f}%)")
    elif r["share"][parent["weapon"]] < HALF * parent["share"][parent["weapon"]]:
        out.append(f"kills by {parent['weapon']} less than half as much as its parent ({parent['share'][parent['weapon']]:.0f}% -> {r['share'][parent['weapon']]:.0f}%)")
    for k, (line, slack) in LINES.items():
        a, b = parent[k] >= line, r[k] >= line
        if a != b and abs(r[k] - line) > slack:
            out.append(f"{k} {parent[k]:.0f} -> {r[k]:.0f}")
    return out


def pick(parent: dict, kids: dict[str, dict]) -> str | None:
    """the strongest net that keeps the style, if one of them is stronger than the parent"""
    ok = {n: r for n, r in kids.items() if not lost(parent, r)}
    best = max(ok, key=lambda n: ok[n]["win"], default=None)
    return best if best is not None and ok[best]["win"] > parent["win"] else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("procs", type=int); ap.add_argument("out"); ap.add_argument("nets", nargs="+")
    ap.add_argument("--foes", nargs="+", default=FOES); ap.add_argument("--steps", type=int, default=1200); ap.add_argument("--seeds", type=int, nargs="+", default=[11]); ap.add_argument("--envs", type=int, default=32)
    a = ap.parse_args()
    os.environ.setdefault("ALLEN_ARENAS", MAPS); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    foes = [f.replace("~", str(Path.home()), 1) for f in a.foes]
    nets = [os.path.expanduser(x) for x in a.nets]
    jobs = [(n, foe, a.steps, s, a.envs) for s in a.seeds for n in nets for foe in foes]
    with get_context("spawn").Pool(a.procs) as p:
        rows = p.map(play, jobs, chunksize=1)
    R = {n: {**summed([r for r in rows if r["net"] == n]), "first": box(summed([r for r in rows if r["net"] == n and r["foe"] == foes[0]]))} for n in nets}
    parent = R[nets[0]]
    kids = {n: R[n] for n in nets[1:]}
    best = pick(parent, kids)
    print(f"{'net':24s} {'wins':>5s}  {'box':26s} slash direct bounce recall map | dashes close wall | rounds | box against {Path(foes[0]).stem} alone")
    for n, r in R.items():
        gone = lost(parent, r) if n in kids else []
        name = f"{Path(n).parent.name}/{Path(n).stem}"[-24:]
        print(f"{name:24s} {r['win']:4.0f}%  {r['box']:26s} " + " ".join(f"{r['share'][w]:5.0f}" for w in WEAPONS) + f" | {r['dashes']:5.0f} {r['close']:5.0f} {r['wall']:4.0f} | {r['rounds']:4d}   | {r['first']:24s} "
              + ("parent" if n not in kids else "LOST: " + "; ".join(gone) if gone else "keeps its style" + ("  <- THE ONE" if n == best else "")))
    if kids:
        print(f"PICK {best}" if best else "PICK none: the parent stays")
    Path(a.out).write_text(json.dumps(dict(parent=nets[0], pick=best, nets=R), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
