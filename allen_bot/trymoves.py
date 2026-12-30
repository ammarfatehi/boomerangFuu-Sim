"""D163 (Allen: "if we know which moments are good, shouldn't we know what moves are?"): freeze N running duels, copy the whole process once per
move (os.fork: the simulator, both bots, their memories, everything), make that move, let both real bots go on for SHORT decisions and rate the
moment it led to. Cheap, because no round has to be played out. The check: play the best-rated move against the net's own play and see who really wins.
  python -m allen_bot.trymoves check OUT.npz NET.pt SCORER.pt.moment OPP SEED [PAUSES=2] [N=64]     python -m allen_bot.trymoves collect OUT.npz NET.pt SCORER.pt.moment OPP SEED SECONDS
  python -m allen_bot.trymoves show OUT.npz ..."""
import os
import sys
import time

import numpy as np
import torch

from allen_bot.features import OPP_SLICE_START
from allen_bot.menu import KIND, MOVES, N_MOVES

torch.set_num_threads(1)
SHORT, LONG, OWN = 15, 240, -1  # decisions: half a second; 8 seconds
HOLD = np.array([{"walk": 4, "stand": 4, "charge": 4, "recall": 4}.get(k, 1) for k, _ in MOVES])  # how long a move is forced, then the net plays


_AIM = [next(i for i, (k, a) in enumerate(MOVES) if k == "throw" and abs(a - x) < 1e-6) for x in (0., .14, -.14, .39, -.39)]
_C, _R = (next(i for i, (k, _) in enumerate(MOVES) if k == x) for x in ("charge", "recall"))


def plans() -> tuple[list[str], np.ndarray]:
    """Every menu move as a list of choices, one per decision (-1 = the net plays), then what takes many equal choices in a row (D164)."""
    P = [(f"{k} {a:.2f}", [m] * HOLD[m]) for m, (k, a) in enumerate(MOVES)]
    P += [(f"charge {n / 30:.1f} s, throw {MOVES[m][1]:.2f}", [_C] * n + [m]) for n in (15, 30) for m in _AIM]
    P += [("recall 0.5 s", [_R] * 15), ("recall 1.0 s", [_R] * 30), ("recall until it is back", [_R] * 48)]  # a pull takes 1 to 1.3 s
    P += [(f"throw {MOVES[m][1]:.2f}, recall after .2 s", [m] + [OWN] * 5 + [_R] * 48) for m in _AIM]
    n = max(len(x) for _, x in P); return [k for k, _ in P], np.array([list(x) + [OWN] * (n - len(x)) for _, x in P] + [[OWN] * n])  # the last one, [-1], is the net's own play


class Duels:
    def __init__(self, net, scorer, opp, N, seed):
        from allen_bot.lstm import Runner
        from allen_bot.movescore import Scorer
        from allen_bot.preflight import _duel
        torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
        self.env, self.p = _duel(net, opp, N, seed=seed, flip=0); self.N, self.run, self.hid = N, Runner(self.p, N), {}
        self.p.actor_heads[0].register_forward_hook(lambda m, i, o: self.hid.__setitem__("h", i[0]))
        sd = torch.load(scorer, weights_only=True); self.s = Scorer(len(sd["mu"]), "move.weight" in sd).eval(); self.s.load_state_dict(sd)

    @torch.no_grad()
    def think(self):
        """-> logits of the net now; moves its memory on."""
        self.o = torch.from_numpy(np.array(self.env.learner_obs())); return self.run.logits(self.o)

    def step(self, L, force=None):
        """force (N,): this move where it is open, -1 = the net's own choice. -> [(match, 1 won / 0 lost / .5 draw)] of rounds that ended"""
        a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)
        if force is not None:
            i = np.nonzero(force >= 0)[0]; i = i[L[0].numpy()[i, force[i]] > -1e6]; a[i, 0] = force[i]
        self.env.step(a); self.run.reset(self.env.ended)
        return [(i["env"], .5 if i["draw"] else float(i["win"])) for i in self.env.pop_infos()]

    @torch.no_grad()
    def rate(self):
        """chance to kill minus chance to die within a second of now, each match"""
        from allen_bot.movescore import sees
        was = self.run.state; self.think(); self.run.state = was
        return (torch.sigmoid(self.s(torch.cat([sees(self.o), self.hid["h"]], -1))[0]) * torch.tensor([1., -1.])).sum(1).numpy()

    def go_on(self, L, move, steps, seed, rate, marks=()):
        """Every match makes its move, then plays on. -> (N,) rating (-1..1) after `steps`, or share won (0..1; not over = .5). marks: also the ratings after so many decisions, first."""
        torch.manual_seed(seed); end = np.full(self.N, np.nan); mid = []; now_ = lambda: np.where(np.isnan(end), self.rate(), 2 * np.nan_to_num(end) - 1)
        for t in range(steps):
            if move.ndim == 2:  # a plan ends with its round, or when what it was holding stops working (caught, stunned): then the net plays on
                f = move[:, t] if t < move.shape[1] else np.full(self.N, OWN)
                if t == 0: done, was = np.zeros(self.N, bool), np.full(self.N, OWN)
                blocked = (f >= 0) & (L[0].numpy()[np.arange(self.N), np.maximum(f, 0)] <= -1e6)
                done |= ~np.isnan(end) | (blocked & (f == was)) | (blocked & (was == _C)); now = np.where(done | blocked, OWN, f); was = now
            else: now = np.where((move >= 0) & (t < HOLD[move]), move, OWN)
            for e, w in self.step(L, now):
                if np.isnan(end[e]): end[e] = w
            if t + 1 in marks: mid.append(now_())
            if not np.isnan(end).any() or t + 1 == steps: break  # rate() looks at the last frame itself; the net's memory must see it once
            L = self.think()
        if rate:
            last = now_(); return np.concatenate(mid + [last] * (len(marks) - len(mid)) + [last]) if marks else last
        return np.where(np.isnan(end), .5, end)

    def copies(self, jobs, L, steps, rate, marks=()):
        """jobs: [(moves (N,), seed)], each in a copy of this process -> (jobs, N), with marks (jobs, marks + 1, N)"""
        out = []
        for move, seed in jobs:
            r, w = os.pipe(); pid = os.fork()
            if not pid:
                try:
                    os.close(r); x = self.go_on(L, move, steps, seed, rate, marks).astype(np.float64).tobytes()
                    while x: x = x[os.write(w, x):]
                    os._exit(0)
                finally:
                    os._exit(1)
            os.close(w); b = b""
            while c := os.read(r, 65536): b += c
            os.close(r); assert os.waitpid(pid, 0)[1] == 0 and len(b) == 8 * self.N * (len(marks) + 1), "a copy failed"
            out.append(np.frombuffer(b).reshape(-1, self.N) if marks else np.frombuffer(b))
        return np.stack(out)

    def close_by(self):
        wh = np.stack([np.asarray(i["size"], np.float32) for i in self.env.arena_infos])[np.asarray(self.env.get_arena_indices())]
        r = self.o[:, OPP_SLICE_START:OPP_SLICE_START + 5].numpy()
        return self.env.alive[:, 0] & (r[:, 4] > .5) & (np.hypot(*(r[:, :2] * wh).T) < 12)


def check(out, net, scorer, opp, seed, pauses=2, N=64, reps=4, rounds=12):
    d = Duels(net, scorer, opp, N, seed); rng = np.random.default_rng(seed); R = []
    for pause in range(pauses):
        for _ in range(75): d.step(d.think())
        L = d.think(); ok = d.close_by(); t0 = time.time()
        open_ = L[0].numpy() > -1e6
        T = np.stack([d.copies([(np.full(N, m), 1000 * pause + r) for r in range(reps)], L, SHORT, True) for m in [OWN, *range(N_MOVES)]], 1)  # reps, 1 + moves, N
        T[:, 1:][:, ~open_.T] = np.nan; t1 = time.time()
        mean = np.nanmean(T, 0) if reps > 1 else T[0]; pick = np.nanargmax(mean[1:], 0)
        other = np.array([rng.choice(np.nonzero(o)[0]) for o in open_])
        long = np.stack([d.copies([(mv, 50000 + 1000 * pause + r) for r in range(rounds)], L, LONG, False) for mv in (np.full(N, OWN), pick, other)], 1)  # rounds, 3, N
        for e in np.nonzero(ok)[0]: R.append(dict(T=T[:, :, e], pick=pick[e], long=long[:, :, e], p=float(torch.softmax(L[0][e], -1)[pick[e]])))
        print(f"{opp[-26:]} pause {pause}: {ok.sum()} moments, table {t1 - t0:.0f} s, played out {time.time() - t1:.0f} s", flush=True)
        np.savez(out, T=np.stack([x["T"] for x in R]), pick=[x["pick"] for x in R], long=np.stack([x["long"] for x in R]), p=[x["p"] for x in R])


def check_plans(out, net, scorer, opp, seed, N=64, reps=3, rounds=8, short=60):
    """D164: do charged throws and held recalls win more than the best single choice? Everything is rated 2 s after the moment, when the longest plan is done."""
    names, P = plans(); d = Duels(net, scorer, opp, N, seed); t0 = time.time()
    for _ in range(75): d.step(d.think())
    L = d.think(); ok = d.close_by(); open_ = L[0].numpy() > -1e6; n, old = len(names), N_MOVES
    T = np.stack([d.copies([(np.repeat(P[k][None], N, 0), r) for r in range(reps)], L, short, True) for k in [OWN, *range(n)]], 1)
    T[:, 1:][:, ~open_[:, P[:n, 0]].T] = np.nan; m = T.mean(0); m = np.where(np.isnan(m), -9., m); t1 = time.time()
    a, b = m[1:old + 1].argmax(0), m[old + 1:].argmax(0) + old; b = np.where(m[1 + b, np.arange(N)] < -5, a, b)
    long = np.stack([d.copies([(P[k], 50000 + r) for r in range(rounds)], L, LONG, False) for k in (np.full(N, OWN), a, b)], 1)
    np.savez(out, T=T[:, :, ok], old=a[ok], new=b[ok], long=long[:, :, ok], names=names)
    print(f"{opp[-26:]} seed {seed}: {ok.sum()} moments, table {t1 - t0:.0f} s, played out {time.time() - t1:.0f} s", flush=True)


def show_plans(files):
    ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    D = [np.load(f) for f in files]; names = D[0]["names"]
    print("opponent | moments | own play | best single choice | best long plan | long plan promises .1 more than any single choice: share, promised, real gain over it, over own play")
    for name, S in [(os.path.basename(f), [d]) for f, d in zip(files, D)] + [("ALL", D)]:
        m = np.concatenate([d["T"].mean(0) for d in S], 1); a, b = (np.concatenate([d[k] for d in S]) for k in ("old", "new")); w = np.concatenate([d["long"].mean(0) for d in S], 1); i = np.arange(len(a))
        g = np.where(a == b, 0., m[1 + b, i] - m[1 + a, i]); u = g > .1
        print(f"{name} | {len(a)} | {w[0].mean():.3f} | {w[1].mean():.3f} | {w[2].mean():.3f} | {u.mean():.0%}, {g[u].mean():+.2f}, {(w[2] - w[1])[u].mean():+.3f} +- {ci((w[2] - w[1])[u]):.3f}, {(w[2] - w[0])[u].mean():+.3f} +- {ci((w[2] - w[0])[u]):.3f}")
    for k in sorted(set(b[u])): print("  ", names[k], int((b[u] == k).sum()), f"real gain over own play {(w[2] - w[0])[u & (b == k)].mean():+.2f}")


MARKS, FAR = (15, 30), 60  # rated half a second, 1 s and 2 s after the moment
EXTRA = ("charge 0.5 s, throw 0.00", "charge 1.0 s, throw 0.00", "recall until it is back")


def collect(out, net, scorer, opp, seed, secs, N=64):
    """Rated moments to learn from: what the net saw (inputs, hidden layer, its logits) and T (moments, 3 times, own play + 53 moves + EXTRA), one try each: more moments teach more than more tries."""
    from allen_bot.movescore import sees
    names, P = plans(); keep = [OWN, *range(N_MOVES), *map(names.index, EXTRA)]
    d = Duels(net, scorer, opp, N, seed); R, t0, k = {n: [] for n in ("x", "h", "l", "T", "env", "k")}, time.time(), 0
    while time.time() - t0 < secs:
        for _ in range(45): d.step(d.think())
        L = d.think(); ok = d.close_by(); h = d.hid["h"].numpy().copy(); x = sees(d.o).numpy(); l = L[0].numpy().copy()
        T = d.copies([(np.repeat(P[m][None], N, 0), 1000 * k + i) for i, m in enumerate(keep)], L, FAR, True, MARKS).transpose(2, 1, 0).copy()  # N, times, 1 + moves
        T.transpose(0, 2, 1)[:, 1:][l[:, P[keep[1:], 0]] <= -1e6] = np.nan; k += 1
        for n, v in (("x", x), ("h", h), ("l", l.clip(-1e4)), ("T", T), ("env", np.arange(N)), ("k", np.full(N, k))): R[n].append(v[ok].astype(np.float32))
        np.savez(out + ".tmp.npz", **{n: np.concatenate(v) for n, v in R.items()}); os.replace(out + ".tmp.npz", out)
    print(f"{opp[-26:]} seed {seed}: {sum(map(len, R['T']))} moments, {time.time() - t0:.0f} s", flush=True)


def show(files):
    ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(len(v))
    D = [(f, np.load(f)) for f in files]
    print("opponent | moments | halves of the table agree | own | pick | random | pick - own | where the rating promises .1 more: share, promised, real gain | net gives the pick under 1%")
    for name, S in [(f, [d]) for f, d in D] + [("ALL", [d for _, d in D])]:
        T, L, P = (np.concatenate([d[k] for d in S]) for k in ("T", "long", "p")); pick = np.concatenate([d["pick"] for d in S])
        h = [np.nanmean(T[:, i::2], 1)[:, 1:] for i in (0, 1)]; ok = ~np.isnan(h[0]); c = [x - np.nanmean(x, 1, keepdims=True) for x in h]
        rho = np.corrcoef(c[0][ok], c[1][ok])[0, 1]; m = np.nanmean(T, 1); promise = m[np.arange(len(m)), 1 + pick] - m[:, 0]
        w = L.mean(1); g = w[:, 1] - w[:, 0]; b = promise > .1
        print(f"{os.path.basename(name)} | {len(T)} | {rho:.2f} | {w[:, 0].mean():.3f} | {w[:, 1].mean():.3f} | {w[:, 2].mean():.3f} | {g.mean():+.3f} +- {ci(g):.3f} | {b.mean():.0%}, {promise[b].mean():+.2f}, {g[b].mean():+.3f} +- {ci(g[b]):.3f} | {(P[b] < .01).mean():.0%}"
              + " | picks " + str({k: int((KIND[pick[b]] == i).sum()) for i, k in enumerate(("walk", "stand", "dash", "slash", "throw", "charge", "recall"))}))


if __name__ == "__main__":
    a = sys.argv[1:]
    show(a[1:]) if a[0] == "show" else show_plans(a[1:]) if a[0] == "show_plans" else check_plans(*a[1:5], int(a[5])) if a[0] == "plans" else collect(*a[1:5], int(a[5]), float(a[6])) if a[0] == "collect" else check(*a[1:5], int(a[5]), *map(int, a[6:]))
