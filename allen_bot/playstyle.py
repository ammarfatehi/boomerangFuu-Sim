"""D209 (Allen: "even if a bot has similar win rates, they might not have the same playstyle"): how do bots play, and how far apart are they? Two ways, on the same bots:
  profile   every bot plays the same control bots; per control: how often it throws, recalls, dashes, slashes, how it moves, how it gets its kills. Everything is played with two seeds, so the
            distance between two bots comes in units of what the same bot differs from itself (about 1 = the same style).
  JS        Jensen-Shannon distance (KL to the average of the two, 0 = same choice always, 1 bit = never the same) of what two bots would press in the SAME situations, over all moves
            and over the seven kinds of move. The situations are a bit of everybody's rounds.
The field is not among the controls, for these numbers pick practice bots.   python -m allen_bot.playstyle PROCS NAME=NET.pt,NAME=NET.pt CONTROL,CONTROL [STEPS=600] [OUT.json]"""
import json
import sys
from multiprocessing import get_context

import numpy as np

N, KEEP, STILL = 24, 4, 16
FEATS = ("throws/min", "recalls/min", "dashes/min", "slashes/min", "stands %", "recalling % of disc out", "close % (<4.5)", "distance", "round s", "kills: returning %", "kills: thrown %", "kills: slash %", "win %")
SHOW = ("throws/min", "recalls/min", "dashes/min", "slashes/min", "stands %", "close % (<4.5)", "kills: returning %", "kills: thrown %", "kills: slash %", "win %")


def play(job):
    name, net, opp, seed, steps = job
    import torch
    from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W
    from allen_bot.lstm import Runner
    from allen_bot.menu import KIND, RECALL
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); run = Runner(p, N); prev = None; c = dict.fromkeys(("t", "throw", "recall", "dash", "slash", "still", "out", "recout", "close", "dist", "n", "win", "secs", "ret", "thr", "sla", "k"), 0.0)
    was_rec = np.zeros(N, bool); O, E, back = [], [], []
    with torch.no_grad():
        for _ in range(steps):
            o = np.nan_to_num(env.obs[:, 0].copy()); D = o[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(N, N_DISC, V2_DISC_W); mine = (D[:, :, 6] > .5) & (D[:, :, 7] > .5)
            s = np.stack([o[:, 6] > .5, o[:, 9] > .5, o[:, 10] > .5, (mine & (D[:, :, 9] > .5)).any(1), (mine & (D[:, :, 9] <= .5) & (D[:, :, 10] <= .5)).any(1), mine.any(1)], 1)  # armed, dashing, slashing, my disc: comes back, flies, is out
            back = (back + [s[:, 3:5]])[-3:]
            if prev is not None:
                c["dash"] += (s[:, 1] & ~prev[:, 1] & same).sum(); c["slash"] += (s[:, 2] & ~prev[:, 2] & same).sum(); c["throw"] += (prev[:, 0] & ~s[:, 0] & s[:, 4] & same).sum()
            f = env.learner_obs(); O.append(np.array(f[:KEEP], np.float32)); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(f)))], -1)
            rec = KIND[a[:, 0]] == RECALL; d = np.hypot(*(o[:, 14:16] * env.arena_wh[env.get_arena_indices()]).T)
            c["t"] += N; c["recall"] += (rec & ~was_rec).sum(); c["still"] += (a[:, 0] == STILL).sum(); c["out"] += s[:, 5].sum(); c["recout"] += (rec & s[:, 5]).sum(); c["close"] += (d < 4.5).sum(); c["dist"] += np.minimum(d, 30).sum()
            env.step(a); run.reset(env.ended); E.append(env.ended[:KEEP].copy()); same = ~env.ended; prev, was_rec = s, rec & same
            for x in env.pop_infos():
                c["n"] += 1; c["win"] += x["win"]; c["secs"] += x["ticks"] / 60
                if x["win"] > 0 and x["kills"] > 0:
                    h = np.stack([b[x["env"]] for b in back]).any(0); c["k"] += 1; c["ret" if h[0] else "thr" if h[1] else "sla"] += 1
    m, n, k, u = c["t"] / 1800, max(c["n"], 1), max(c["k"], 1), c["t"]
    v = (c["throw"] / m, c["recall"] / m, c["dash"] / m, c["slash"] / m, 100 * c["still"] / u, 100 * c["recout"] / max(c["out"], 1), 100 * c["close"] / u, c["dist"] / u, c["secs"] / n, 100 * c["ret"] / k, 100 * c["thr"] / k, 100 * c["sla"] / k, 100 * c["win"] / n)
    return name, opp, seed, [float(x) for x in v], (np.stack(O), np.stack(E)) if seed == 1 else None, c["n"]


def press(job):
    """What this net would press in everybody's situations: (states, 53)."""
    name, net, obs, ended = job
    import torch
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); _, p = _duel(net, "juker", 2); run = Runner(p, obs.shape[1]); out = []
    with torch.no_grad():
        for t in range(len(obs)):
            q = torch.softmax(run.logits(torch.from_numpy(obs[t]))[0], -1).numpy(); run.reset(ended[t])
            if t % 5 == 0: out.append(q)
    return name, np.concatenate(out)


def js(p, q):
    m = (p + q) / 2
    kl = lambda a: np.where(a > 0, a * np.log2(np.maximum(a, 1e-12) / np.maximum(m, 1e-12)), 0).sum(-1)
    return float(((kl(p) + kl(q)) / 2).mean())


def table(title, names, M, fmt):
    w = max(map(len, names)) + 1; print(f"\n{title}\n{'':{w}}" + "".join(f"{n:>8s}" for n in names))
    for i, a in enumerate(names): print(f"{a:{w}}" + "".join(f"{'-' if i == j else format(M[i][j], fmt):>8s}" for j in range(len(names))))


def main():
    procs = int(sys.argv[1]); nets = dict(x.split("=") for x in sys.argv[2].split(",")); opps = sys.argv[3].split(","); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 600; names = list(nets)
    from allen_bot.menu import KIND
    with get_context("spawn").Pool(procs) as P:
        V, S = {}, []
        for name, opp, seed, v, st, n in P.imap_unordered(play, [(a, f, o, s, steps) for o in opps for s in (1, 2) for a, f in nets.items()]):
            V[name, opp, seed] = v
            if st: S.append((name, opp, st))
        S.sort(key=lambda x: x[:2]); obs, end = (np.concatenate([x[2][i] for x in S], 1) for i in (0, 1))
        Q = dict(P.imap_unordered(press, [(a, f, obs, end) for a, f in nets.items()]))
    A = np.array([[[V[a, o, s] for s in (1, 2)] for o in opps] for a in names])  # bot, control, seed, feature
    print("average over the controls " + ", ".join(opps)); print(f"{'':10s}" + "".join(f"{f:>20s}" for f in SHOW))
    for i, a in enumerate(names): print(f"{a:10s}" + "".join(f"{A[i, :, :, FEATS.index(f)].mean():20.1f}" for f in SHOW))
    noise = np.sqrt(((A[:, :, 0] - A[:, :, 1]) ** 2).mean(0) / 2) + 0.02 * np.abs(A).mean((0, 2)) + 1e-6  # sd of one seed, per control and feature
    X = A.mean(2); prof = np.sqrt((((X[:, None] - X[None]) / noise) ** 2).mean((2, 3)))  # two means of two seeds: their difference has the sd of one seed
    K = {a: np.stack([q[:, KIND == k].sum(1) for k in range(7)], 1) for a, q in Q.items()}
    full, kind = ([[js(q[a], q[b]) for b in names] for a in names] for q in (Q, K))
    table("PROFILE distance (1 = like the same bot twice)", names, prof, ".1f"); table("JS, all 53 moves (bits)", names, full, ".3f"); table("JS, only the kind of move (bits)", names, kind, ".3f")
    iu = np.triu_indices(len(names), 1); r = lambda M: np.argsort(np.argsort(np.asarray(M)[iu])); print(f"\n{len(next(iter(Q.values())))} situations; rank correlation over the pairs: profile with JS all {np.corrcoef(r(prof), r(full))[0, 1]:.2f}, with JS kind {np.corrcoef(r(prof), r(kind))[0, 1]:.2f}")
    if len(sys.argv) > 5: json.dump({"names": names, "opps": opps, "feats": FEATS, "A": A.tolist(), "noise": noise.tolist(), "profile": prof.tolist(), "js": full, "js_kind": kind}, open(sys.argv[5], "w"))


if __name__ == "__main__":
    main()
