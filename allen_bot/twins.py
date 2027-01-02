"""Are two bots of the league the same bot? (D296) Allen, 2027-01-01: "make them play against basically the rest of the league, see their win rates against each other bot, and compare it with the similarly
grouped bots. [...] if the win rates are different, then we should assume they're different bots. [...] we got to figure this boundary out."

  bfu run allen_bot/twins.py play OUT.json SEED,SEED PROCS MATCHES                  everybody against everybody, each pair once (the rounds count for both), in two runs
  bfu run allen_bot/twins.py play OUT.json SEED,SEED PROCS MATCHES A,B,C X,Y,Z      only A, B and C, each against X, Y and Z. A name with a / in it is a file (~/x/K5_1.pt, called K5_1); "league" for X,Y,Z: everybody.
                                        After these may come the decisions (1200) and the maps (rooms,maze,enclosed)
                                        If OUT.json is there already it goes on from it, with the bots that it names, whatever the league has become
  python allen_bot/twins.py tell OUT.json STYLES.npz                                what comes out

How far apart two bots are = the root of the mean square difference of their win rates (points, a draw half) over all the others. Luck alone would make that large, so the difference in run A is
multiplied with the one in run B: luck is another one in each and falls out on average. Two copies of one bot come out at 0."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def league() -> list[str]:
    import tomllib

    import allen_bot
    d = tomllib.loads((Path(allen_bot.__path__[0]) / "league.toml").read_text(encoding="utf-8"))  # `bfu run` puts this script beside the package
    return [*d["flagship"], *d["meta"]]


def foes(n: int, i: int) -> list[int]:
    """In a ring each plays the half that comes after it: every pair once, equal work for all"""
    return [(i + k) % n for k in range(1, (n - 1) // 2 + 1)] + ([i + n // 2] if n % 2 == 0 and i < n // 2 else [])


def net(x: str) -> str:
    """A bot of the league by its name, or any file by its path"""
    return os.path.expanduser(x) if "/" in x else str(Path.home() / f".bfu/league/{x}.pt")


def left(jobs: list, run: dict, rows: list) -> list:
    """The jobs whose games are not in rows yet"""
    have = {(r["run"], r["a"]) for r in rows}
    return [j for j in jobs if (run[j[3]], Path(j[0]).stem) not in have]


def play(out: str, seeds: str, procs: int, matches: int = 8, bots: str = "", panel: str = "", steps: int = 1200, maps: str = "") -> None:
    for k, v in dict(ALLEN_KEPT="1", ALLEN_RUST_BOTS="1", ALLEN_MENU_OPEN="0", OMP_NUM_THREADS="1").items():
        os.environ.setdefault(k, v)
    os.nice(19)  # the trainings come first
    from allen_bot import boxes as B
    os.environ["ALLEN_ARENAS"] = maps or os.environ.get("ALLEN_ARENAS", B.MAPS)
    from allen_bot.cores import CHECKS, crew
    out = os.path.expanduser(out)
    old = json.loads(Path(out).read_text()) if Path(out).exists() else dict(names=[], rows=[])
    N, t, rows = old["names"] or league(), time.time(), old["rows"]
    who = {a: [x for x in (league() if panel == "league" else panel.split(",")) if x != a] for a in bots.split(",")} if bots else {n: [N[j] for j in foes(len(N), i)] for i, n in enumerate(N)}
    jobs = [(net(a), [f"past:{net(x)}" for x in f], int(s) + i, int(steps), matches) for s in seeds.split(",") for i, (a, f) in enumerate(who.items())]
    jobs, run = [(a, f, st, s, m) for a, f, s, st, m in jobs], {int(s) + i: k for k, s in enumerate(seeds.split(",")) for i in range(len(who))}
    names = [Path(net(a)).stem for a in who]
    assert len(set(names)) == len(names), "two files with one name"
    assert not rows or old["names"] == names, f"{out} is about other bots"
    jobs = left(jobs, run, rows)
    print(f"{len(jobs)} parts to play, {sum(r['rounds'] for r in rows):,} rounds are there", flush=True)
    with crew(*CHECKS).Pool(procs, maxtasksperchild=1) as p:  # a worker keeps every net it has met: 1 GB and more after a few parts
        for k, rs in enumerate(p.imap_unordered(B.play, jobs, chunksize=1), 1):
            rows += [dict(run=run[r["seed"]], a=Path(r["net"]).stem, b=Path(r["foe"]).stem, rounds=r["rounds"], won=r["won"], drawn=r["drawn"]) for r in rs]
            Path(out).write_text(json.dumps(dict(names=names, rows=rows)))
            if k in (1, procs, len(jobs)) or k % 20 == 0:
                print(f"{k} of {len(jobs)} parts, {sum(r['rounds'] for r in rows):,} rounds, {time.time() - t:.0f} s", flush=True)


FEW = 10


def table(f: str, run: int) -> tuple[list[str], np.ndarray]:
    """win[i, j]: % of the rounds i wins against j, a draw half; nobody plays himself, and a pair with hardly a finished round is left out. First those the question is about, then the others"""
    d = json.loads(Path(f).read_text())
    N = list(dict.fromkeys([*d["names"], *(r["b"] for r in d["rows"])]))
    w = np.full((len(N), len(N)), np.nan)
    for r in d["rows"]:
        if r["run"] == run and r["rounds"] >= FEW:
            i, j = N.index(r["a"]), N.index(r["b"])
            w[i, j] = 100 * (r["won"] + .5 * r["drawn"]) / r["rounds"]
            w[j, i] = 100 - w[i, j]
    return d["names"], w[:len(d["names"])]


def apart(a: np.ndarray, b: np.ndarray, pick=None) -> tuple[np.ndarray, np.ndarray]:
    """(points between every two bots, the same without the difference in strength). a, b: two runs. pick: weights of the opponents, for the margin"""
    n = len(a)
    who = np.ones(a.shape[1]) if pick is None else pick
    M, S = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            w = who * ~np.isnan(a[i] + a[j] + b[i] + b[j])  # neither of the two themselves
            w = w / w.sum()
            da, db = np.nan_to_num(a[i] - a[j]), np.nan_to_num(b[i] - b[j])
            sq = (w * da * db).sum()
            M[i, j] = M[j, i] = sq
            S[i, j] = S[j, i] = sq - (w * da).sum() * (w * db).sum()
    return tuple(np.sign(x) * np.sqrt(np.abs(x)) for x in (M, S))


def rank(x) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(float)


def tell(f: str, styles: str) -> dict:
    (N, a), (_, b) = table(f, 0), table(f, 1)
    M, S = apart(a, b)
    rng = np.random.default_rng(0)
    boot = np.array([apart(a, b, np.bincount(rng.integers(0, a.shape[1], a.shape[1]), minlength=a.shape[1]).astype(float))[0] for _ in range(40)])
    z = np.load(styles)
    v = z["v"][:, :, :-1].mean(1)
    at = {str(n): k for k, n in enumerate(z["name"])}
    K = [i for i, n in enumerate(N) if n in at]
    H = np.full(M.shape, np.nan)
    for i in K:
        for j in K:
            H[i, j] = np.sqrt(((v[at[N[i]]] - v[at[N[j]]]) ** 2).mean())
    return dict(N=N, M=M, S=S, lo=np.quantile(boot, .05, 0), hi=np.quantile(boot, .95, 0), H=H, win=(a + b) / 2)


if __name__ == "__main__":
    if sys.argv[1] == "play":
        play(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), *sys.argv[6:])
    else:
        R = tell(*sys.argv[2:4])
        N, M, S, H = R["N"], R["M"], R["S"], R["H"]
        u = [(i, j) for i in range(len(N)) for j in range(i + 1, len(N)) if not np.isnan(H[i, j])]
        h, m, s = (np.array([X[p] for p in u]) for X in (H, M, S))
        print(f"{len(u)} pairs. Order by habits against order by results: {np.corrcoef(rank(h), rank(m))[0, 1]:.2f}; without strength {np.corrcoef(rank(h), rank(s))[0, 1]:.2f}")
        for lo, hi in ((0, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .7), (.7, 1), (1, 1.5), (1.5, 9)):
            on = (h >= lo) & (h < hi)
            if on.any():
                print(f"habits {lo:.1f} to {hi:.1f} apart: {on.sum():4d} pairs, results apart {np.median(m[on]):5.1f} in the middle (10 to 90%: {np.quantile(m[on], .1):.1f} to {np.quantile(m[on], .9):.1f}), within 5 points {100 * (m[on] <= 5).mean():.0f}%, 10 or more {100 * (m[on] >= 10).mean():.0f}%")
        for i, j in sorted(((i, j) for i in range(len(N)) for j in range(i + 1, len(N))), key=lambda p: M[p])[:25]:
            print(f"{N[i]:11s} {N[j]:11s} results {M[i, j]:5.1f} ({R['lo'][i, j]:.1f} to {R['hi'][i, j]:.1f}), without strength {S[i, j]:5.1f}, habits {H[i, j]:.2f}")
