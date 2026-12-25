"""D151 (Allen): "if I slash right now, it is a kill unless he reacts within X seconds": X. 0 = nothing saves him, .3 = no kill even if he never
reacts. For every waiting time in WAITS the formula gives the chance that an answer starting then comes too late; X follows from those. A small formula fitted to rewound rounds between our own bots (surekill.py makes the truth, `fit` below), from what the
bot sees. features.py works it out for the nets and for MickBot alike."""
from __future__ import annotations

from pathlib import Path

import numpy as np

FILE = Path(__file__).with_name("killsense.npz")
NEAR = 4.6  # units: farther off it never was one
LINE_R, BODY = 0.1, 0.3 + 0.1 + 0.05  # the sight line ends at the enemy's body
_W = None
WAITS, NEVER = (0, 1, 2, 3, 4, 6, 8, 10, 13), 18  # ticks, as in surekill.py
TENTH = WAITS.index(6)  # the column for .1 s


def inputs(d, u, me, my_dash, my_slash_t, e, e_dash, e_slash) -> np.ndarray:
    """All (K,) or (K, w). d, u: distance and direction to him; me: my raw block (13); e: his raw block (relative position 0:2, velocity 2:4,
    facing 5:7, armed 7, aiming 8, dashing 10, slashing 11, stunned 12); the clocks as in features.py (1 = just used, 0 = ready)."""
    w = np.stack([-u[:, 1], u[:, 0]], -1)
    dot = lambda a, b: (a * b).sum(-1)
    return np.stack([d / 5, (d / 5) ** 2, dot(e[:, 2:4], u), np.abs(dot(e[:, 2:4], w)), dot(me[:, 2:4], u), np.abs(dot(me[:, 2:4], w)), dot(me[:, 4:6], u), me[:, 9], my_dash,
                     my_slash_t, e[:, 10], e_dash, e_slash, e[:, 11], e[:, 12], e[:, 7], e[:, 8], dot(e[:, 5:7], u)], -1).astype(np.float32)


def ticks_left(p: np.ndarray) -> np.ndarray:
    """(K, 9) chances -> how many ticks he has on average (0 .. 18)."""
    return ((1.0 - p) * np.diff((*WAITS, NEVER))).sum(-1).astype(np.float32)


def chance(x: np.ndarray) -> np.ndarray:
    """(K, 18) -> (K, 9): the chance that it is a kill if he only starts to answer after WAITS[j] ticks."""
    global _W
    if _W is None:
        z = np.load(FILE)
        _W = [z[f"w{i}"] for i in range(6)]  # (N, in, 32), (N, 32), (N, 32, 32), (N, 32), (N, 32, 9), (N, 9)
    a, b, c, d, e, f = _W
    h = np.tanh(np.einsum("ki,nij->nkj", x, a) + b[:, None])
    h = np.tanh(np.einsum("nki,nij->nkj", h, c) + d[:, None])
    p = (1.0 / (1.0 + np.exp(-(np.einsum("nki,nij->nkj", h, e) + f[:, None])))).mean(0)
    return np.maximum.accumulate(p, -1).astype(np.float32)  # more time to wait never makes it less of a kill


def _rows(a):
    """The formula's inputs at the moments of surekill.py, seen the way the bot sees them (a look every T ticks); all rounds of a part at once."""
    import pickle

    from allen_bot.features import FeatureExtractor, adapt_obs_277, oob_side_277
    from allen_bot.livemap import LiveMap
    from allen_bot.mapgrid import MapGrid
    from allen_bot.recall import RecallTracker
    file, part, of, T = a
    G = [(i, g) for i, g in enumerate(pickle.load(open(file, "rb"))) if i % of == part]
    M = len(G)
    names = sorted({g["arena"] for _, g in G})
    infos = [next(g["mi"] for _, g in G if g["arena"] == n) for n in names]
    ai = np.array([names.index(g["arena"]) for _, g in G])
    grid, live = MapGrid(infos), LiveMap(infos, M)
    wh, mid = np.array([infos[k]["size"] for k in ai], np.float32), np.array([infos[k]["center"] for k in ai], np.float32)
    fe, rec = FeatureExtractor(M, frame_skip=T, oob=True, fix=True), RecallTracker(M, T / 60)
    fe.want_kill = True
    at = [{r["t"]: r for r in g["rows"]} for _, g in G]
    raw, held, dyn, out = np.zeros((M, 277), np.float32), np.zeros(M, bool), [None] * M, []
    for t in range(0, max(len(g["O"]) for _, g in G), T):
        on = np.array([t < len(g["O"]) for _, g in G])
        for m in np.nonzero(on)[0]:
            g = G[m][1]
            raw[m], held[m], dyn[m] = g["O"][t], t > 0 and g["A"][t - 1][g["s"]][2] > 0.5, grid.dyn_from_map_state(int(ai[m]), g["MS"][t])
        o = np.clip(np.nan_to_num(adapt_obs_277(raw), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        fe.transform(o, wh, alive_mask=on, arena_walls=live.sync(ai, np.stack([d[0] for d in dyn]), np.stack([d[2] for d in dyn])), arena_indices=ai,
                     arena_centers=mid, oob_side=np.nan_to_num(oob_side_277(raw)), recall=rec, held=held)
        x = {} if fe.kill_x is None else {int(m): v for m, v in zip(fe.kill_x[0], fe.kill_x[2])}
        for m in np.nonzero(on)[0]:
            if t in at[m]:
                out.append((file, G[m][0], T, at[m][t].get("x", NEVER), x.get(int(m)), G[m][1]["won"], t))
    return out


def fit(files, check) -> None:
    from multiprocessing import get_context

    import torch
    with get_context("spawn").Pool(6) as P:
        R = [r for q in P.map(_rows, [(f, p, 6, T) for f in files + check for p in range(6) for T in (1, 2)], chunksize=1) for r in q]
    seen = np.array([r[4] is not None for r in R])
    X = np.array([r[4] if r[4] is not None else np.zeros(18, np.float32) for r in R], np.float32)
    ticks, T = np.array([r[3] for r in R]), np.array([r[2] for r in R])
    y = ticks[:, None] <= np.array(WAITS)
    own, hold = np.array([r[0] in files for r in R]), np.array([r[1] % 4 == 0 for r in R])

    def train(tr, seeds):
        W = []
        a, b = torch.from_numpy(X[tr]), torch.from_numpy(y[tr].astype(np.float32))
        for sd in range(seeds):
            torch.manual_seed(sd)
            n = torch.nn.Sequential(torch.nn.Linear(18, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, len(WAITS)))
            o = torch.optim.AdamW(n.parameters(), 3e-3, weight_decay=3e-2)
            for i in range(1500):
                for q in o.param_groups:
                    q["lr"] = 3e-3 * (1 - i / 1500)
                z = torch.randint(len(a), (512,))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(n(a[z]), b[z])
                o.zero_grad()
                loss.backward()
                o.step()
            W.append([v.detach().numpy() for m in (n[0], n[2], n[4]) for v in (m.weight.T, m.bias)])
        return [np.stack(w).astype(np.float32) for w in zip(*W)]

    global _W

    def show(name, m):
        q = chance(X[m]) * seen[m][:, None]
        print(f"  {name}: {len(q)} moments")
        for w in (0, 3, 6, 13):
            k = WAITS.index(w)
            p, t = q[:, k], y[m][:, k]
            print(f"     answers after {w / 60:.2f} s: a kill {t.sum():4} |", " ".join(f">{c}: right {t[p > c].mean() if (p > c).any() else 0:.2f} finds {t[p > c].sum() / max(t.sum(), 1):.2f} |" for c in (0.5, 0.8)),
                  "said->true", " ".join(f"{p[z].mean():.2f}->{t[z].mean():.2f}" for lo in (0.05, 0.25, 0.45, 0.65, 0.85) for z in [(p >= lo) & (p < lo + 0.2)] if z.sum() > 10))
        e, t = ticks_left(q), ticks[m]
        print("     seconds, said -> true:", " ".join(f"{e[z].mean() / 60:.3f}->{t[z].mean() / 60:.3f}" for lo in (0, 3, 6, 9, 12, 15) for z in [(e >= lo) & (e < lo + 3)] if z.sum() > 10))
    _W = train(own & seen & ~hold, 5)
    for t in (1, 2):
        show(f"our bots, unseen rounds, a look every {t}", own & hold & (T == t))
        if check:
            show(f"the field (never fitted), a look every {t}", ~own & (T == t))
    _W = train(own & seen, 5)
    np.savez(FILE, **{f"w{i}": w for i, w in enumerate(_W)})


if __name__ == "__main__":
    import glob
    import sys
    fit(sorted(glob.glob(sys.argv[1])), sorted(glob.glob(sys.argv[2])) if len(sys.argv) > 2 else [])
