"""Row 152 (Allen): how likely is it that he wins this round from here? A net of its own, taught on the saved play of many bots, against the judge
(the critic) of the net that plays. Offline: nothing here goes into a match or a training.

  python -m allen_bot.winchance collect NET.pt OPP OUT.npz STEPS SEED   new rounds: what he sees, what his judge says, who won
  python -m allen_bot.winchance gather OUT_DIR PLAY_DIR PER_RUN         saved play (seer.Saver) -> every 4th decision and who won that round
  python -m allen_bot.winchance fit DIR OUT.pt SECONDS gru|mlp          learns; stops where runs of their own say so
  python -m allen_bot.winchance judge GRU.pt,MLP.pt NET__OPP.npz...    both on the same moments (plan and marks: notes, win-chance.md)
"""
from __future__ import annotations

import glob
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from allen_bot.seer import COLS, D

EVERY = 4  # decisions between two looks: 7.5 a second
SHAPING = 0.1  # what the critic was told at the end of its training (train_ppo --shaping-floor)
OUT = re.compile(r"^(OV_s5|AF_\d+|GA_.*|GC_.*|GO_.*|GP_.*|SC_[fw]|SM_.*|SP_.*|SB_.*|RW_60|SMK_.*|sm_.*|SMOKE|TRY1|T[AW]F_1|LP_s6|CK_.*)$")
OWN = ("RL_2", "SK_119", "NF_2")  # decide when to stop
SCRATCH = re.compile(r"^(AL_s\d|K2_s6|NN_\d|NP_\d|OV_s\d|SA_\d+|SK_\d+|ST_.*|TH_s6|TS_s6)$")


def rounds_of(fresh: np.ndarray):
    """fresh (T,) first row of a round -> (first, last + 1) of every round that is there from its start to its end"""
    at = np.nonzero(fresh)[0]
    return list(zip(at[:-1], at[1:]))


def collect(net: str, opp: str, out: str, steps: int = 1300, seed: int = 1, N: int = 48) -> None:
    from allen_bot.lstm import Runner
    from allen_bot.policy import AllenPolicy
    from allen_bot.preflight import _duel
    torch.distributions.Distribution.set_default_validate_args(False), torch.manual_seed(seed), torch.set_num_threads(1)
    env, p = _duel(net, opp, N, seed=seed)
    env.shaping_scale = SHAPING
    sd = torch.load(net, map_location="cpu", weights_only=True)
    J = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, device="cpu").eval()
    have = J.state_dict()
    assert all(torch.equal(have[k], v) for k, v in sd.items() if k.startswith("critic_")), "the judge of this net was not loaded"
    run, fresh, rows, wins = Runner(p, N), np.ones(N, bool), [], []
    with torch.no_grad():
        for t in range(steps):
            o, v = np.array(env.learner_obs()), np.array(env.privileged_obs())
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(o))], -1)
            says = J.get_value(torch.from_numpy(o), torch.from_numpy(v)).numpy()
            he = o[:, _he()]
            _, _, _, _, mask = env.step(a)
            rows.append((o[:, COLS].astype(np.float16), says, np.asarray(mask, bool).copy(), he > 0.5, fresh.copy(), env.died[:, 0].copy()))
            for i in env.pop_infos():
                wins.append((t, i["env"], i["win"], i["draw"], i["arena"]))
            fresh = env.ended.copy()
            run.reset(fresh)
    x, says, live, he, fresh, died = (np.stack(c) for c in zip(*rows))
    np.savez(out, x=x, v=says, live=live, he=he, fresh=fresh, died=died, wins=np.array(wins, np.float32), who=net, opp=opp)
    w = np.array(wins)
    print(os.path.basename(net), opp[-24:], x.shape, "rounds", len(w), "won %.3f, both dead %.3f" % (w[:, 2].mean(), w[:, 3].mean()), flush=True)


def _he() -> int:
    from allen_bot.features import OPP_SLICE_START
    return OPP_SLICE_START + 4  # he is there and alive


def gather(out: str, play: str, per_run: int = 6, seed: int = 0) -> None:
    """Won = he did not die in the round. (The pay is not used: some runs were paid for other things.)"""
    g = np.random.default_rng(seed)
    runs: dict[str, list[str]] = {}
    for f in sorted(glob.glob(os.path.join(play, "*.npz"))):
        runs.setdefault(re.sub(r"_\d{4}\.npz$", "", os.path.basename(f)), []).append(f)
    os.makedirs(out, exist_ok=True)
    X, L, R, n = open(os.path.join(out, "x.bin"), "wb"), [], [], 0
    for r, fs in runs.items():
        if OUT.match(r) and r not in OWN:
            continue
        if SCRATCH.match(r):
            fs = fs[int(len(fs) * .3):]
        for f in sorted(g.choice(fs, min(per_run, len(fs)), replace=False)):
            try:
                d = np.load(f, allow_pickle=False)
                x, q = d["x"], d["f"]
            except Exception as why:  # a file that is being written
                print("left out", f, why)
                continue
            for b in range(x.shape[1]):
                for s, e in rounds_of(q[:, b, 11] > .5):
                    if e - s < 40:
                        continue
                    at = np.arange(s + g.integers(EVERY), e, EVERY)
                    X.write(x[at, b].tobytes())
                    L.append((q[at, b, 10] > .5) & (q[at, b, 12] > .5))
                    R.append((n, len(at), not (q[s:e, b, 8] > .5).any(), list(runs).index(r)))
                    n += len(at)
        print(r, len(R), "rounds", n, "looks", flush=True)
    X.close()
    np.savez(os.path.join(out, "rounds.npz"), live=np.concatenate(L), rounds=np.array(R, np.int64), runs=np.array(list(runs)))


class W(nn.Module):
    def __init__(self, kind: str = "gru", w: int = 192, m: int = 128):
        super().__init__()
        self.kind = kind
        self.register_buffer("mu", torch.zeros(D)), self.register_buffer("sd", torch.ones(D))
        self.enc = nn.Sequential(nn.Linear(D, w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, w), nn.GELU())
        self.gru = nn.GRU(w, m) if kind == "gru" else None
        self.out = nn.Sequential(nn.Dropout(.1), nn.Linear(w + (m if self.gru else 0), 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, x):
        """(T, B, D) whole rounds from their first look -> (T, B) log odds that he wins"""
        h = self.enc(((x - self.mu) / self.sd).clamp(-8, 8))
        if self.gru is not None:
            h = torch.cat([h, self.gru(h)[0]], -1)
        return self.out(h)[..., 0]


def _pad(X, live, rows):
    T = max(r[1] for r in rows)
    x, k = np.zeros((T, len(rows), D), np.float32), np.zeros((T, len(rows)), np.float32)
    for j, (s, n, *_) in enumerate(rows):
        x[:n, j], k[:n, j] = X[s:s + n], live[s:s + n]
    return torch.from_numpy(np.nan_to_num(x)), torch.from_numpy(k / np.maximum(k.sum(0), 1)), torch.tensor([float(r[2]) for r in rows])


def fit(folder: str, out: str, seconds: float, kind: str = "gru", seed: int = 0, threads: int = 3, batch: int = 96) -> None:
    torch.manual_seed(seed), torch.set_num_threads(threads)
    g, d = np.random.default_rng(seed), np.load(os.path.join(folder, "rounds.npz"))
    X = np.memmap(os.path.join(folder, "x.bin"), np.float16, "r").reshape(-1, D)
    live, R, runs = d["live"], d["rounds"], list(d["runs"])
    R = R[(R[:, 1] <= 400)]
    own = np.isin(R[:, 3], [runs.index(r) for r in OWN if r in runs])
    tr, va = R[~own], R[own][g.permutation(int(own.sum()))[:3000]]
    print(f"{len(tr):,} rounds to learn from ({tr[:, 2].mean():.3f} won), {len(va):,} of runs of their own ({va[:, 2].mean():.3f} won)", flush=True)
    m = W(kind)
    s = X[np.sort(g.choice(len(X), min(60000, len(X)), replace=False))].astype(np.float32)
    m.mu[:], m.sd[:] = torch.from_numpy(s.mean(0)), torch.from_numpy(s.std(0) + .05)
    opt, t0, n, best = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.01), time.time(), 0, 9.0
    va = va[np.argsort(va[:, 1])]
    while (gone := (time.time() - t0) / seconds) < 1:
        big = tr[g.choice(len(tr), batch * 16)]
        big = big[np.argsort(big[:, 1])]  # rounds of like length together
        for k in g.permutation(16):
            for q in opt.param_groups:
                q["lr"] = 1e-3 * min(1, (n + 1) / 200, 2 * (1 - gone)) + 1e-5
            x, w, y = _pad(X, live, big[k * batch:(k + 1) * batch])
            z = m.train()(x)
            loss = (F.binary_cross_entropy_with_logits(z, y.expand_as(z), reduction="none") * w).sum() / len(y)
            opt.zero_grad(), loss.backward(), nn.utils.clip_grad_norm_(m.parameters(), 1.0), opt.step()
            n += 1
        if n % 160 == 0 or (time.time() - t0) >= seconds:
            m.eval()
            with torch.no_grad():
                L = E = 0.0
                for k in range(0, len(va), 250):
                    x, w, y = _pad(X, live, va[k:k + 250])
                    p = torch.sigmoid(m(x))
                    L += float(((p - y) ** 2 * w).sum())
                    E += float(((float(va[:, 2].mean()) - y) ** 2 * (w.sum(0) > 0)).sum())
            print(f"{time.time() - t0:5.0f} s, {n} steps, {n * batch / len(tr):.1f} passes: loss {loss.item():.3f}, own runs explained {1 - L / E:.3f}", flush=True)
            if L / E < best:
                best = L / E
                torch.save(dict(net=m.state_dict(), kind=kind, folder=folder, passes=n * batch / len(tr)), out)
    print("kept:", round(1 - best, 3), flush=True)


def looks(file: str, m: list) -> list[dict]:
    """A file of new rounds -> its rounds: both answers at every look where both live, seconds to the end, won or not"""
    d = np.load(file)
    x, out, won = d["x"], [], {(int(t), int(e)): w for t, e, w, *_ in d["wins"]}
    for b in range(x.shape[1]):
        for s, e in rounds_of(d["fresh"][:, b]):
            at = np.arange(s, e, EVERY)
            ok = d["live"][at, b] & d["he"][at, b]
            if ok.any():
                with torch.no_grad():
                    z = [n(torch.from_numpy(np.nan_to_num(x[at, b].astype(np.float32)))[:, None])[:, 0].numpy()[ok] for n in m]
                out.append(dict(won=float(won[e - 1, b]), v=d["v"][at, b][ok], z=z, left=((e - at) / 30.0)[ok], env=b, died=bool(d["died"][s:e, b].any())))
    return out


def _curve(cols: list) -> np.ndarray:
    return np.stack([np.ones(len(cols[0])), *(c ** k for c in cols for k in (1, 2))], 1)


def smooth(cols: list, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """chance = sigmoid(a + b z + c z^2 ..), fitted (Newton)"""
    A, th = _curve(cols), np.zeros(1 + 2 * len(cols))
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(A @ th, -30, 30)))
        g, H = A.T @ (w * (p - y)) + 1e-3 * th, (A * (w * p * (1 - p))[:, None]).T @ A + 1e-3 * np.eye(len(th))
        th -= (step := np.linalg.solve(H, g))
        if np.abs(step).max() < 1e-7:
            break
    return th


def chance(th, cols):
    return 1 / (1 + np.exp(-np.clip(_curve(cols) @ th, -30, 30)))


KNOWN, NEW = ("mickbot", "juker", "d73", "aimbot"), ("GA_walk", "RW_60", "SB_117")
BINS = ((0, .5), (.5, 1), (1, 2), (2, 4), (4, 99))


def compare(cells: dict, names: tuple = ("judge", "W", "W, no memory", "judge + W"), draws: int = 1000, seed: int = 0) -> dict:
    """cells {(net, opponent): [rounds of looks()]} -> group -> name -> share of the result explained, and the differences to the judge with 95% intervals.
    Even matches of the known opponents fit the smooth map from an answer to a chance; it is used on the odd ones and on every new opponent."""
    use = {"judge": lambda r: [r["v"]], "W": lambda r: [r["z"][0] / 3], "W, no memory": lambda r: [r["z"][1] / 3], "judge + W": lambda r: [r["v"], r["z"][0] / 3]}
    nets, res = sorted({n for n, _ in cells}), {}
    for net in nets:
        fit_ = [r for (n, o), R in cells.items() if n == net and o in KNOWN for r in R if r["env"] % 2 == 0]
        y = np.concatenate([np.full(len(r["v"]), r["won"]) for r in fit_])
        w = np.concatenate([np.full(len(r["v"]), 1 / len(r["v"])) for r in fit_])
        th = {k: smooth([np.concatenate(c) for c in zip(*(use[k](r) for r in fit_))], y, w) for k in names}
        for (n, o), R in cells.items():
            if n == net:
                R = [r for r in R if r["env"] % 2 or o not in KNOWN]
                base = np.mean([r["won"] for r in R])
                res[net, o] = dict(base=base, err={k: np.array([np.mean((chance(th[k], use[k](r)) - r["won"]) ** 2) for r in R]) for k in names}, all=np.array([(base - r["won"]) ** 2 for r in R]),
                                   rounds=R, p={k: [chance(th[k], use[k](r)) for r in R] for k in names})
    g, out = np.random.default_rng(seed), {}
    groups = {f"{who} {what}": [c for c in res if c[1] in ops and who in ("both", c[0])] for who in ("both", *nets) for what, ops in (("known", KNOWN), ("new", NEW))}
    for name, cs in groups.items():
        def score(pick):  # every pairing counts the same
            tot = sum(res[c]["all"][i].mean() for c, i in pick)
            return {k: 1 - sum(res[c]["err"][k][i].mean() for c, i in pick) / tot for k in names}
        one = score([(c, slice(None)) for c in cs])
        many = [score([(c, g.integers(0, len(res[c]["all"]), len(res[c]["all"]))) for c in cs]) for _ in range(draws)]
        out[name] = dict(rounds=sum(len(res[c]["all"]) for c in cs), **{k: one[k] for k in names},
                         gain={k: (one[k] - one["judge"], *np.percentile([m[k] - m["judge"] for m in many], [2.5, 97.5])) for k in names[1:]})
    out["cells"], out["names"] = res, names
    return out


def auc(p, y):
    o = np.argsort(p, kind="stable")
    r = np.empty(len(p))
    r[o] = np.arange(1, len(p) + 1)
    n1 = y.sum()
    return float((r[y > .5].sum() - n1 * (n1 + 1) / 2) / max(n1 * (len(y) - n1), 1))


def show(o: dict) -> None:
    names = o["names"]
    print(f"{'explained':<18}{'rounds':>7}" + "".join(f"{n:>15}" for n in names) + "   more than the judge (95%)")
    for g, r in o.items():
        if g not in ("cells", "names"):
            print(f"{g:<18}{r['rounds']:>7}" + "".join(f"{r[n]:15.3f}" for n in names) + "   " + "; ".join(f"{k} {a:+.3f} ({lo:+.3f} to {hi:+.3f})" for k, (a, lo, hi) in r["gain"].items()))
    print("\nper pairing: won, explained")
    for (n, op), c in o["cells"].items():
        print(f"{n:>8} {op:<9}{len(c['all']):>6} rounds, won {c['base']:.2f}, said on average " + ", ".join(f"{k} {np.mean([p.mean() for p in c['p'][k]]):.2f}" for k in names)
              + " | explained " + ", ".join(f"{1 - c['err'][k].mean() / max(c['all'].mean(), 1e-9):+.2f}" for k in names))
    print("\nby time before the end: explained (and how often the round he wins gets the higher number)")
    for what, ops in (("known", KNOWN), ("new", NEW)):
        for lo, hi in BINS:
            row = []
            for k in names:
                e = a = n = 0.0
                aucs = []
                for (_, op), c in o["cells"].items():
                    if op not in ops:
                        continue
                    P, Y = [], []
                    for r, p in zip(c["rounds"], c["p"][k]):
                        i = (r["left"] >= lo) & (r["left"] < hi)
                        if i.any():
                            P.append(p[i].mean()), Y.append(r["won"])
                    if len(P) > 30 and 5 < sum(Y) < len(Y) - 5:
                        P, Y = np.array(P), np.array(Y)
                        e, a, n = e + ((P - Y) ** 2).mean(), a + ((c["base"] - Y) ** 2).mean(), n + 1
                        aucs.append(auc(P, Y))
                row.append(f"{1 - e / a if a else float('nan'):7.2f} ({np.mean(aucs) if aucs else float('nan'):.2f})")
            print(f"{what:>6} {lo:>4} to {hi:<4} s " + "  ".join(f"{k}: {v}" for k, v in zip(names, row)))


def judge(files: list[str], nets: list[str]) -> dict:
    m = []
    for f in nets:
        d = torch.load(f, map_location="cpu", weights_only=True)
        m.append(W(d["kind"]))
        m[-1].load_state_dict(d["net"])
        m[-1].eval()
    cells: dict = {}
    for f in files:  # NET__OPP.npz, NET__OPP__more.npz
        cells.setdefault(tuple(re.sub(r"\.npz$", "", os.path.basename(f)).split("__")[:2]), []).extend(looks(f, m))
    o = compare(cells)
    show(o)
    return o


if __name__ == "__main__":
    c, *r = sys.argv[1:]
    if c == "collect":
        collect(r[0], r[1], r[2], int(r[3]), int(r[4]))
    elif c == "gather":
        gather(r[0], r[1], int(r[2]))
    elif c == "fit":
        fit(r[0], r[1], float(r[2]), r[3], threads=int(r[4]) if len(r) > 4 else 3)
    else:
        judge(r[1:], r[0].split(","))
