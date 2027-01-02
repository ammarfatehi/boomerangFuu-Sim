"""How does a net fight, and is it still the bot it was? The five-column grid of D266 (weapon, dashes, distance, walls), counted by the training's own `box_` rewards, so that the count and the pay cannot disagree.
   python -m allen_bot.boxes PROCS OUT.json PARENT.pt NET.pt [NET.pt ..] [--foes past:NET.pt ..] [--steps 1200] [--seeds 11] [--maps rooms,maze,enclosed] [--style "bounce many far open"]
The parent comes first. For every other net: its box, how strong it is, and whether it KEEPS its parent's style. `bfu style PLAN` calls this.
Four foes that fight unlike each other, not PC_s55 alone, whom the boxes in league.toml are measured against (that box is shown too): Edge bot 2 killed PC_s55 with the map in 49% of its kills and ten others in 28% (D269)."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

WEAPONS = ("slash", "direct", "bounce", "recall", "map", "squish")  # squish (row 227, Allen: "a new kill type [...] killing somebody by squishing them"): by a wall of a switch he hit, a "map" kill until 2027-01-02
# Row 217 (Allen, 2027-01-01: "one for killing on boomerangs coming back, and then one for actually recalling and controlling that"): a kill with the boomerang on its way back is a "recall" if the
# button pulled it, as box_recall_* pays, else a "return". Who kills most with those two together is a recaller if he calls in at least CALLED % of all his kills: the league had 18 to 31% or under 9%
KINDS = ("slash", "direct", "bounce", "recall", "return", "map", "squish")
CALLED = (15.0, 5.0)  # and how far across it has to be to count as another style, as LINES
FOES = tuple(f"past:~/.bfu/league/{n}.pt" for n in ("PC_s55", "ALW_1", "SA_118", "GP_far"))  # the first one is the one of league.toml
MAPS = "rooms,maze,enclosed,square,temple,pinball"
# side of the line, and how far it has to be across to count as another style: about three standard errors of 100 kills
LINES = dict(dashes=(25.0, 5.0), close=(50.0, 15.0), wall=(45.0, 15.0))
HALF = 0.5  # it keeps at least this much of its parent's main weapon: Edge bot 2 went from 82% map kills to 37% and the map was still first (D269)


def play(job) -> list[dict]:
    """One net against all foes side by side, n matches each that are its own to the end -> the counts against each.
    One world of 128 matches takes less than half the time of four of 32 (Speed 27)."""
    net, foes, steps, seed, n = job
    N, who = n * len(foes), np.repeat(np.arange(len(foes)), n)
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    from allen_bot import env as E
    from allen_bot import preflight as F
    from allen_bot.cardplay import light
    from allen_bot.lstm import Runner
    old = E.AllenVecEnv.__init__

    def init(self, *a, **k):
        old(self, *a, **{**k, "bias": dict.fromkeys(E.BOXES, 1.0)})
    E.AllenVecEnv.__init__ = init
    try:
        env, p = F._duel(net, foes, N, seed, each=n)
    finally:
        E.AllenVecEnv.__init__ = old
    for x in env.pool.nets:
        light(x)
    was = [np.zeros(N, bool)]
    run, real = Runner(p, N), env._bias_pay
    Q = [dict(net=net, foe=foe, seed=seed, rounds=0, won=0, drawn=0, ticks=0, dashes=0, game_kills=0, kills=[]) for foe in foes]

    def count(k: str, on: np.ndarray) -> None:
        for q, m in zip(Q, np.bincount(who[on], minlength=len(foes))):
            q[k] += int(m)

    def spy(stats, obs2, up, alive_now, live, wh, fin):
        env.kill_box = None
        pay = real(stats, obs2, up, alive_now, live, wh, fin)
        kill = (stats[:, 0, 0] > 0) & live
        count("ticks", live)
        on = obs2[:, 0, 9] > 0.5
        count("dashes", live & (~fin & on & ~was[0] | fin & (stats[:, 0, 13] > 0)))  # when a round ends, obs2 is of the next one
        was[0] = on & ~fin
        count("game_kills", kill)
        if kill.any() and env.kill_box is not None:
            how, far, wall = env.kill_box
            for w in WEAPONS:
                for e in np.nonzero(how[w] & kill)[0]:
                    Q[who[e]]["kills"].append((w, round(float(far[e]), 2), round(float(wall[e]), 2), bool(env.by_button[e])))
        return pay
    env._bias_pay = spy
    with torch.no_grad():
        for _ in range(steps):
            env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1))
            run.reset(env.ended)
            for x in env.pop_infos():
                q = Q[who[x["env"]]]
                q["rounds"] += 1
                q["won"] += int(x["win"])
                q["drawn"] += int(x["draw"])
    return Q


def inside(f: str):
    """What a saved net holds, whatever its file is called (torch writes the name into it): the last save of a run is its final.pt once more"""
    import zipfile
    try:
        with zipfile.ZipFile(f) as z:
            return tuple(sorted((i.filename.partition("/")[2], i.file_size, i.CRC) for i in z.infolist() if "/.data/" not in i.filename))
    except (OSError, zipfile.BadZipFile):
        return f


def summed(rows: list[dict]) -> dict:
    """the box of one net, from all its rounds"""
    q = {k: sum((r[k] for r in rows), [] if k == "kills" else 0) for k in ("rounds", "won", "drawn", "ticks", "dashes", "kills")}
    n = len(q["kills"])
    c = {w: sum(k[0] == w for k in q["kills"]) for w in WEAPONS}
    kind = lambda k: "return" if k[0] == "recall" and not k[3] else k[0]
    called = 100 * sum(kind(k) == "recall" for k in q["kills"]) / max(n, 1)
    main = max(WEAPONS, key=lambda w: c[w])
    if main == "recall" and called < CALLED[0]:
        main = "return"
    own = [k for k in q["kills"] if kind(k) == main]
    pct = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else 0.0
    r = dict(weapon=main, kills=n, own=len(own), share={w: round(100 * c[w] / max(n, 1), 1) for w in WEAPONS}, dashes=round(q["dashes"] / max(q["ticks"] / 3600, 1e-9), 1),
             close=pct([k[1] <= 4.5 for k in own]), wall=pct([k[2] >= 0.5 for k in own]), rounds=q["rounds"], win=round(100 * (q["won"] + 0.5 * q["drawn"]) / max(q["rounds"], 1), 1))
    r["button"] = pct([k[3] for k in q["kills"] if k[0] == "recall"])  # how many of the "recall" kills he called back himself. A disc also flies back by itself, and the column counts both, as ever (D297)
    kinds = {w: [k for k in q["kills"] if kind(k) == w] for w in KINDS}
    r["kinds"] = {w: dict(n=len(x), share=round(100 * len(x) / max(n, 1), 1), close=pct([k[1] <= 4.5 for k in x]), wall=pct([k[2] >= 0.5 for k in x])) for w, x in kinds.items()}
    return {**r, "box": box(r)}


def box(r: dict) -> str:
    side = {k: r[k] >= line for k, (line, _) in LINES.items()}
    return f"{r['weapon']} {'many' if side['dashes'] else 'few'} {'close' if side['close'] else 'far'} {'wall' if side['wall'] else 'open'}"


def lost(parent: dict, r: dict) -> list[str]:
    """what of its parent's style a net has lost; empty: it keeps it"""
    out = [] if r["own"] >= 10 else [f"only {r['own']} kills of its main kind"]
    was = parent["weapon"]
    w = "recall" if was == "return" else was  # "share" has the two together
    if r["share"][w] < max(r["share"].values()):
        out.append(f"kills mostly by {r['weapon']}, no longer by {was} ({parent['share'][w]:.0f}% -> {r['share'][w]:.0f}%)")
    elif r["share"][w] < HALF * parent["share"][w]:
        out.append(f"kills by {was} less than half as much as its parent ({parent['share'][w]:.0f}% -> {r['share'][w]:.0f}%)")
    elif w == "recall" and r["weapon"] != was and abs(r["kinds"]["recall"]["share"] - CALLED[0]) > CALLED[1]:
        out.append(f"calls its boomerang back in {r['kinds']['recall']['share']:.0f}% of its kills, was {parent['kinds']['recall']['share']:.0f}%")
    for k, (line, slack) in LINES.items():
        a, b = parent[k] >= line, r[k] >= line
        if a != b and abs(r[k] - line) > slack:
            out.append(f"{k} {parent[k]:.0f} -> {r[k]:.0f}")
    return out


def strays(style: str, parent: dict, r: dict) -> list[str]:
    """Row 225: what a net has lost of the style it is paid for; empty: it keeps it. Not `lost`, which asks for the parent's own first weapon: a bounce thrower whose parent killed more by straight
    throws would be lost the moment it bounces most. What the parent did not have either is not lost."""
    w, dashes, far, wall = style.split()
    a, b = parent["kinds"][w], r["kinds"][w]
    top = lambda x: max(x["kinds"], key=lambda k: x["kinds"][k]["share"])
    out = [] if b["n"] >= 10 else [f"only {b['n']} kills by {w}"]
    if top(parent) == w != top(r):
        out.append(f"kills mostly by {top(r)}, no longer by {w} ({a['share']:.0f}% -> {b['share']:.0f}%)")
    elif b["share"] < HALF * a["share"]:
        out.append(f"kills by {w} less than half as much as its parent ({a['share']:.0f}% -> {b['share']:.0f}%)")
    for k, high, x, y in (("dashes", dashes == "many", parent["dashes"], r["dashes"]), ("close", far == "close", a["close"], b["close"]), ("wall", wall == "wall", a["wall"], b["wall"])):
        line, slack = LINES[k]
        if (x >= line) == high != (y >= line) and abs(y - line) > slack:
            out.append(f"{k} {x:.0f} -> {y:.0f}")
    return out


def pick(parent: dict, kids: dict[str, dict]) -> str | None:
    """the strongest net that keeps the style, if one of them is stronger than the parent"""
    ok = {n: r for n, r in kids.items() if not lost(parent, r)}
    best = max(ok, key=lambda n: ok[n]["win"], default=None)
    return best if best is not None and ok[best]["win"] > parent["win"] else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("procs", type=int); ap.add_argument("out"); ap.add_argument("nets", nargs="+")
    ap.add_argument("--foes", nargs="+", default=FOES); ap.add_argument("--steps", type=int, default=1200); ap.add_argument("--seeds", type=int, nargs="+", default=[11]); ap.add_argument("--envs", type=int, default=32); ap.add_argument("--maps", help="instead of the six that the boxes of league.toml are counted on"); ap.add_argument("--style", help="what the nets are paid for: says in OUT.json what each has lost of it (strays)")
    a = ap.parse_args()
    os.environ["ALLEN_ARENAS"] = a.maps or os.environ.get("ALLEN_ARENAS", MAPS); os.environ.setdefault("ALLEN_MENU_OPEN", "0"); os.environ.setdefault("ALLEN_RUST_BOTS", "1")
    foes = [f.replace("~", str(Path.home()), 1) for f in a.foes]
    nets = [os.path.expanduser(x) for x in a.nets]
    what, one = {n: inside(n) for n in nets}, {}
    for n in nets:
        one.setdefault(what[n], n)  # each net once: the same dice would give the same numbers again
    jobs = [(n, foes, a.steps, s, a.envs) for s in a.seeds for n in one.values()]
    from allen_bot.cores import CHECKS, crew
    with crew(*CHECKS).Pool(min(a.procs, len(jobs))) as p:
        rows = [r for rs in p.map(play, jobs, chunksize=1) for r in rs]
    of = {n: [r for r in rows if r["net"] == one[what[n]]] for n in nets}
    R = {n: {**summed(of[n]), "first": box(summed([r for r in of[n] if r["foe"] == foes[0]]))} for n in nets}
    parent = R[nets[0]]
    kids = {n: R[n] for n in nets[1:]}
    best = pick(parent, kids)
    print(f"{'net':24s} {'wins':>5s}  {'box':26s} slash direct bounce recall (button) map squish | dashes close wall | rounds | box against {Path(foes[0]).stem} alone")
    for n, r in R.items():
        gone = lost(parent, r) if n in kids else []
        name = f"{Path(n).parent.name}/{Path(n).stem}"[-24:]
        print(f"{name:24s} {r['win']:4.0f}%  {r['box']:26s} " + " ".join(f"{r['share'][w]:5.0f}" + f"   ({r['button']:3.0f}%)" * (w == "recall") for w in WEAPONS) + f" | {r['dashes']:5.0f} {r['close']:5.0f} {r['wall']:4.0f} | {r['rounds']:4d}   | {r['first']:24s} "
              + ("parent" if n not in kids else "LOST: " + "; ".join(gone) if gone else "keeps its style" + ("  <- THE ONE" if n == best else "")))
    if a.style:
        for n in kids:
            R[n]["strays"] = strays(a.style, parent, R[n])
            print(f"{Path(n).stem}: {'LOST: ' + '; '.join(R[n]['strays']) if R[n]['strays'] else 'keeps'} {a.style}")
    if kids:
        print(f"PICK {best}" if best else "PICK none: the parent stays")
    Path(a.out).expanduser().write_text(json.dumps(dict(parent=nets[0], pick=best, nets=R), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
