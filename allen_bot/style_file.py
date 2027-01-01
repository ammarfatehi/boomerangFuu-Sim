"""D255: from recorded games to the file of playstyles --opp-style reads (stylein.Bank).

    python -m allen_bot.style_file OUT.npz --rec DIR --train LIST [--more LIST]

LIST: lines "POOL_SPELLING EXAM_NAME RECORDING" (%20 = a space). DIR/RECORDING_11.npz: 48 matches of 30 s, seat 1 is the bot. One draw = MIN minutes of play: 10 of the 48 matches, all of their time.
(D254 counted finished rounds only. That leaves out most of a bot whose rounds are long: main0 had 6 finished ones, his short ones.)
The scale comes from the bots of --train; those of --more (never trained on) are measured with the same one. OUT.npz: --train, in that order. OUT_all.npz: both."""
from __future__ import annotations

import argparse

import numpy as np

from allen_bot.stylein import STYLE_W

NAMES = ["throws/min", "dashes/min", "slashes/min", "disc out", "disc coming back", "distance", "near share", "stands", "charges", "stunned", "he closes in", "dashes/min near", "slashes/min within .5 s of his dash",
         "rounds/min", "his disc kills a round", "his slash kills a round"]
assert len(NAMES) + 1 == STYLE_W
MATCHES, DRAWS, CLIP = 10, 64, 4.0


def counts(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> sums per match (48, 13), frames per match, (ends, disc kills, slash kills) per match"""
    z = np.load(path)
    fr, rn, ev = z["fr"].astype(np.float32), z["rn"], z["ev"].astype(np.float32)
    T, N = rn.shape
    me, he = fr[..., :7], fr[..., 7:14]
    d = np.hypot(me[..., 0] - he[..., 0], me[..., 1] - he[..., 1])
    same = np.zeros((T, N), bool)
    same[1:] = (rn[1:] == rn[:-1]) & (rn[1:] >= 0)
    v = np.zeros((T, N, 2), np.float32)
    v[1:] = (he[1:, :, :2] - he[:-1, :, :2]) * 30 * same[1:, :, None]
    u = (me[..., :2] - he[..., :2]) / np.maximum(d, 1e-3)[..., None]
    closes, near = np.clip((v * u).sum(-1), -30, 30), d < 5
    dash, slash, after, c = ev[:, :, 1, 1] > 0, ev[:, :, 1, 2] > 0, np.zeros((T, N), bool), np.full(N, 99)
    for t in range(T):
        c = np.where(dash[t], 0, np.where(same[t], c + 1, 99))
        after[t] = slash[t] & (c <= 15)
    ok = rn >= 0
    X = np.stack([ev[:, :, 1, 0], dash, slash, fr[..., 18], fr[..., 18] * fr[..., 21], d, near, np.hypot(v[..., 0], v[..., 1]) < .5, he[..., 5], he[..., 4], closes, dash & near, after], -1).astype(np.float64)
    ends = np.zeros((N, 3))
    ends[:, 0] = [max(0, len(np.unique(rn[ok[:, e], e])) - 1) for e in range(N)]
    for _, e, _, s, why in z["kills"]:
        if s == 1 and why in (5, 6):
            ends[int(e), int(why) - 4] += 1
    return (X * ok[..., None]).sum(0), ok.sum(0), ends


def feat(S, L, E, i) -> np.ndarray:
    s, n, e = S[i].sum(0), max(L[i].sum(), 1), E[i].sum(0)
    x = s / n
    x[:3] *= 1800
    x[11] = 1800 * s[11] / max(s[6], 15)
    x[12] *= 1800
    return np.r_[x, 1800 * e[0] / n, e[1:] / max(e[0], 1)]


def draws(path: str, seed: int) -> np.ndarray:
    S, L, E = counts(path)
    g = np.random.default_rng(seed)
    return np.stack([feat(S, L, E, g.choice(len(L), MATCHES, replace=False)) for _ in range(DRAWS)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--rec", required=True); ap.add_argument("--train", required=True); ap.add_argument("--more")
    a = ap.parse_args()
    read = lambda f: [[x.replace("%20", " ") for x in line.split()] for line in open(f) if line.strip()]
    train, more = read(a.train), read(a.more) if a.more else []
    rows = train + more
    assert len({r[0] for r in rows}) == len(rows) and len({r[1] for r in rows}) == len(rows), "a bot twice"
    X = np.stack([draws(f"{a.rec}/{r[2]}_11.npz", k) for k, r in enumerate(rows)])
    t = X[:len(train)]
    mu, sd = t.mean((0, 1)), t.mean(1).std(0) + 1e-6
    Z = np.clip((X - mu) / sd, -CLIP, CLIP)
    V = np.concatenate([Z, np.ones((*Z.shape[:2], 1))], -1).astype(np.float32)
    save = lambda f, n: np.savez(f, v=V[:n], pool=np.array([r[0] for r in rows[:n]]), name=np.array([r[1] for r in rows[:n]]), mu=mu, sd=sd, what=np.array(NAMES))
    save(a.out, len(train)); save(a.out.replace(".npz", "_all.npz"), len(rows))
    if flat := [n for n, s in zip(NAMES, t.mean(1).std(0)) if s < 1e-6]:  # D294: a recorder that wrote the causes of death in other numbers gave two counts that were 0 for everybody
        raise SystemExit(f"the same for every bot, so the recordings are wrong: {', '.join(flat)}")
    own = Z.std(1).mean(0)
    print(f"{len(train)} to train against, {len(more)} more; {DRAWS} draws each. wobble of one draw against the spread between bots (1 = no use):")
    print("  " + "  ".join(f"{n} {o:.2f}" for n, o in zip(NAMES, own)))
    m = Z.mean(1); near = [int(np.argsort(((m - z) ** 2).sum(-1))[0]) for z in Z.reshape(-1, Z.shape[-1])]
    print(f"a draw is nearest to its own bot in {100 * np.mean(np.array(near) == np.repeat(np.arange(len(Z)), DRAWS)):.0f}% | cut at {CLIP}: {100 * (np.abs(Z) >= CLIP).mean():.1f}% of the numbers"
          + (f", of the new bots {100 * (np.abs(Z[len(train):]) >= CLIP).mean():.1f}%" if more else ""))


if __name__ == "__main__":
    main()
