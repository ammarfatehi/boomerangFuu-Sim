"""D156: is a league varied? python -m allen_bot.leaguecheck PROCS ROUNDS LEAGUE_DIR [REF=net.pt ...] [--gen 5]
Every bot against every other and against the REFs, in the training env (its opponents press what the match bot presses, test_league.py).
Prints what each bot does, who beats whom, and the three bars of D156 (1a, 1b, 1c)."""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ENVS = 64
NEAR, FAR = 4.5, 8.0
# bot -> (what it was paid for, +1 = more of it, -1 = less)
PAID = {"thrower": ("disc kills per slash kill", 1), "slasher": ("disc kills per slash kill", -1), "spammer": ("throws a minute", 1),
        "keeper": ("time further than 8", 1), "rusher": ("time closer than 4.5", 1), "counter": ("parries a minute", 1),
        "careful": ("deaths per kill", -1), "walker": ("dashes a minute", -1)}
SHOWN = ("throws a minute", "slashes a minute", "dashes a minute", "parries a minute", "disc kills per slash kill", "time closer than 4.5",
         "time further than 8", "deaths per kill", "seconds a round")
RAW = ("rounds", "ticks", "kills", "deaths", "disc_kills", "slash_kills", "parries", "throws", "dashes", "slashes", "near", "far")


def duel(job):
    """a against b: (a, b, score of a per round, what each did)."""
    (na, a), (nb, b), rounds, seed = job
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot import preflight as F
    env, p = F._duel(a, f"past:{b}", ENVS, seed=seed)
    did, tick, per_env, need = np.zeros((2, len(RAW))), env._tick, [[] for _ in range(ENVS)], -(-rounds // ENVS)

    def ticked(acts, wh, held=None):
        on = env.seat_alive[:, :2].all(1) & (np.ones(ENVS, bool) if held is None else ~held) & np.array([len(x) < need for x in per_env])
        d = np.linalg.norm((env.obs[:, 0, :2] - env.obs[:, 1, :2]) * wh * 0.5, axis=-1)
        out = tick(acts, wh, held)
        s = out[6][:, :2].astype(np.float64)
        for me in (0, 1):
            k = (s[:, me, 0] > 0) & on
            did[me] += (0, on.sum(), k.sum(), (s[on, me, 2] > 0).sum(), (k & (s[:, 1 - me, 5] > 0)).sum(), (k & (s[:, 1 - me, 6] > 0)).sum(),
                        s[on, me, 8].sum(), s[on, me, 12].sum(), s[on, me, 13].sum(), s[on, me, 14].sum(), (on & (d < NEAR)).sum(), (on & (d > FAR)).sum())
        return out

    env._tick = ticked
    with torch.no_grad():
        for _ in range(20000):
            P = [torch.softmax(x, -1) for x in p.actor_logits(torch.from_numpy(np.array(env.learner_obs())))]
            env.step(np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1))
            for i in env.pop_infos():
                per_env[i["env"]].append(i["win"] + 0.5 * i["draw"])
            if min(map(len, per_env)) >= need:  # the first rounds of every match: short rounds don't count more
                break
        else:
            raise RuntimeError(f"{na} v {nb}: rounds never end")
    did[:, 0] = need * ENVS
    return na, nb, [x for e in per_env for x in e[:need]], did


def rates(c: np.ndarray) -> dict:
    c = dict(zip(RAW, c))
    m = c["ticks"] / 3600
    return {"throws a minute": c["throws"] / m, "slashes a minute": c["slashes"] / m, "dashes a minute": c["dashes"] / m, "parries a minute": c["parries"] / m,
            "disc kills per slash kill": (c["disc_kills"] + 1) / (c["slash_kills"] + 1), "deaths per kill": (c["deaths"] + 1) / (c["kills"] + 1),
            "time closer than 4.5": c["near"] / c["ticks"], "time further than 8": c["far"] / c["ticks"],
            "seconds a round": c["ticks"] / 60 / c["rounds"]}


def strength_only(score: np.ndarray, n: np.ndarray) -> np.ndarray:
    """What one strength per bot predicts (Bradley-Terry): (K, K) scores. score[i, j] = mean of i against j over n[i, j] rounds."""
    K = len(score)
    r = np.zeros(K)
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(r[:, None] - r[None])))
        g = (n * (np.nan_to_num(score) - p)).sum(1)
        step = g / (n * p * (1 - p)).sum(1) * 0.5
        r += step
        r -= r.mean()
        if np.abs(step).max() < 1e-7:
            break
    return 1 / (1 + np.exp(-(r[:, None] - r[None])))


def odd(score: np.ndarray, var: np.ndarray, n: np.ndarray, rng, draws: int = 2000) -> tuple[float, float, float]:
    """Misfit of the strength-only table, how often chance alone gives as much, and the real spread around it (chance taken off)."""
    iu = np.triu_indices(len(score), 1)

    def chi(s):
        return (((s - strength_only(s, n))[iu]) ** 2 / var[iu]).sum()
    fit, x = strength_only(score, n), chi(score)
    sims = []
    for _ in range(draws // 10):
        s = fit.copy()
        s[iu] = np.clip(fit[iu] + rng.normal(size=len(iu[0])) * np.sqrt(var[iu]), 0.001, 0.999)
        s.T[iu] = 1 - s[iu]
        sims.append(chi(s))
    spread = max(0.0, float((((score - fit)[iu]) ** 2 - var[iu]).mean())) ** 0.5
    return float(x), float(np.mean(np.array(sims) >= x)), spread


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("procs", type=int); ap.add_argument("rounds", type=int); ap.add_argument("league"); ap.add_argument("refs", nargs="*")
    ap.add_argument("--gen", type=int, default=5); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    bots = {b: str(Path(a.league) / b / f"gen_{a.gen}.pt") for b in PAID if (Path(a.league) / b / f"gen_{a.gen}.pt").exists()}
    refs = dict(x.split("=", 1) for x in a.refs)
    names = list(bots)
    jobs = [((x, bots[x]), (y, bots[y]), a.rounds, 11 + 97 * i + j) for i, x in enumerate(names) for j, y in enumerate(names) if i < j]
    jobs += [((x, bots[x]), (r, refs[r]), a.rounds, 5011 + 97 * i + j) for i, x in enumerate(names) for j, r in enumerate(refs)]
    did, res = {n: np.zeros(len(RAW)) for n in [*names, *refs]}, {}
    with get_context("spawn").Pool(a.procs) as P:
        for x, y, s, d in P.imap_unordered(duel, jobs):
            did[x] += d[0]; did[y] += d[1]
            res[x, y] = s
    K = len(names)
    S, V, N = np.full((K, K), np.nan), np.ones((K, K)), np.zeros((K, K))
    for i, x in enumerate(names):
        for j, y in enumerate(names):
            if (x, y) in res:
                s = np.array(res[x, y])
                S[i, j], S[j, i], V[i, j] = s.mean(), 1 - s.mean(), max(s.var(ddof=1), 0.01) / len(s)
                V[j, i], N[i, j], N[j, i] = V[i, j], len(s), len(s)
    R = {n: rates(did[n]) for n in did}
    print("What they do".ljust(28) + "".join(n[:9].rjust(10) for n in R))
    for k in SHOWN:
        print(k.ljust(28) + "".join(f"{R[n][k]:10.2f}" for n in R))
    print("\nRow against column (draw = half)".ljust(12)); print(" " * 10 + "".join(n[:9].rjust(10) for n in [*names, *refs]))
    for i, x in enumerate(names):
        print(x.ljust(10) + "".join(("-" if x == y else f"{S[i, j]:.2f}").rjust(10) for j, y in enumerate(names)) + "".join(f"{np.mean(res[x, r]):.2f}".rjust(10) for r in refs))
    ok = 0
    for b in names:
        k, sign = PAID[b]
        x = (R[b][k] / max(np.median([R[n][k] for n in names]), 1e-6)) ** sign
        ok += x >= 1.5
        print(f"1a {b}: {k} {R[b][k]:.2f}, {x:.2f} times as far as the median {'ok' if x >= 1.5 else 'NO'}")
    best = {b: max((np.mean(res[b, r]) for r in refs), default=0.0) for b in names}
    strong = [b for b in names if best[b] >= 0.45]
    x, p, spread = odd(S, V, N, np.random.default_rng(0))
    print(f"BAR 1a {'PASS' if ok >= 5 else 'FAIL'}: {ok} of {K} do what they were paid for (needs 5)")
    print(f"BAR 1b {'PASS' if len(strong) >= 3 else 'FAIL'}: {len(strong)} beat a strong net of ours 45% or more {strong} (needs 3)")
    print(f"BAR 1c {'PASS' if p < 0.01 else 'FAIL'}: misfit of 'one strength per bot' {x:.0f}, by chance {p:.3f} of the time; real spread around it {spread:.3f}")
    if a.json:
        Path(a.json).write_text(json.dumps({"rates": R, "score": S.tolist(), "names": names, "refs": {f"{x} v {r}": float(np.mean(res[x, r])) for x in names for r in refs}}, indent=1))


if __name__ == "__main__":
    main()
