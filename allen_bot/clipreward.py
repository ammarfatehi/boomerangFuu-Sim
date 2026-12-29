"""Step 3 of Allen's loop ("using these grouped traces and stuff, and then using inverse RL [...] create a practice [bot] that can do this"): pay learned from clips alone. Practice bots only, never our own net.
A guesser learns from raw clips "does this look like that group of kills?". In a round a bot earns the most the guesser ever believed it (0 to 1), as it rises: never more than one full pay a round, nothing for doing it again.
What looked right and brought no kill is kept as a fake, and the guesser learns from the fakes while the bot trains (`refit`).
  python -m allen_bot.clipreward record PROCS OUT.npz STEPS ME=NET.pt:HE.pt ...    ordinary play: 1.5 s windows that no kill of ME follows
  python -m allen_bot.clipreward fit OUT.npz PLAIN.npz HELD,OUT,BOTS CLIPS.npz ...  train and check
  python -m allen_bot.clipreward refit DIR                                          goes on until DIR/STOP is there"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from allen_bot.clipgroups import CH, TICKS, frame
from allen_bot.clipnet import turned

W, EVERY, LEAD, LOW, HIGH = 60, 3, 45, .5, .95  # ticks it sees, how often it looks, a kill this soon after counts as its result; below LOW the guess earns nothing, from HIGH on everything
OFF = (0, 6, 12, 18, 24, 30)  # so many ticks before the kill a training window ends


def feats(X): return turned(X)[0].reshape(len(X), -1)


def guess(P, X):
    h = np.clip((feats(X) - P["m"]) / P["s"], -5, 5); n = 0
    while f"w{n + 1}" in P: h = np.maximum(h @ P[f"w{n}"] + P[f"b{n}"], 0); n += 1
    return 1 / (1 + np.exp(-(h @ P[f"w{n}"] + P[f"b{n}"])[:, 0]))


def worth(p): return np.clip((p - LOW) / (HIGH - LOW), 0, 1)


class ClipReward:
    """One per simulator process. tick() -> (N,) how much of the full pay is newly earned in this tick. The clips and the guess are Rust's (`_sim_core.AllenClip`), ALLEN_FAST_CLIP=0: numpy, the reference."""

    def __init__(self, folder, n):
        self.dir = Path(folder); self.n = n; self.t = 0; self.fakes = []; self.k = 0; self.seen = 0; self.core = None; self.load()
        if self.core is None: self.buf = np.zeros((n, W, len(CH)), np.float32); self.age = np.zeros(n, int); self.best = np.zeros(n, np.float32); self.wait = np.full(n, -1); self.held = np.zeros_like(self.buf)

    def load(self):
        f = self.dir / "guesser.npz"; t = f.stat().st_mtime_ns
        if t == self.seen: return
        self.P = P = dict(np.load(f)); self.seen = t
        if self.core is None and self.t == 0 and "w0" in P and os.environ.get("ALLEN_FAST_CLIP", "1") != "0":
            try: from bfu_sim._sim_core import AllenClip; self.core = AllenClip(self.n, W, LEAD, EVERY, LOW, HIGH)
            except ImportError: pass  # an older simulator
        if self.core is not None: c = lambda x: np.ascontiguousarray(x, np.float32); self.core.load(c(P["m"]), c(P["s"]), [(c(P[f"w{i}"]), c(P[f"b{i}"])) for i in range(sum(k[0] == "w" for k in P))])

    def tick(self, obs, wh, killed, live, fin, wild):
        self.t += 1
        if self.core is not None: out, new = self.core.tick(np.ascontiguousarray(obs), np.ascontiguousarray(wh), killed, live, fin, wild); self.fakes += list(new)
        else: out = self.tick_numpy(obs, wh, killed, live, fin, wild)
        if len(self.fakes) >= 64: self.k += 1; f = self.dir / f"fakes_{os.getpid()}_{self.k}.npy"; np.save(f.with_suffix(".tmp.npy"), np.array(self.fakes)); os.replace(f.with_suffix(".tmp.npy"), f); self.fakes = []
        if self.t % 600 == 0: self.load()
        return out

    def tick_numpy(self, obs, wh, killed, live, fin, wild):
        out = np.zeros(len(obs), np.float32); look = np.flatnonzero(live & (self.age >= W) & (killed | (self.t % EVERY == 0)))
        if len(look):
            v = worth(guess(self.P, self.buf[look])); up = v > self.best[look]; i = look[up]
            out[i] = np.where(wild[i], 0, v[up] - self.best[i]); self.best[i] = v[up]; real = i[(v[up] > 0) & ~wild[i]]; self.held[real] = self.buf[real]; self.wait[real] = LEAD
        self.wait[killed] = -1; over = np.flatnonzero((self.wait == 0) | (fin & (self.wait > 0))); self.fakes += [self.held[e].copy() for e in over]; self.wait = np.where(self.wait >= 0, self.wait - 1, -1); self.wait[over] = -1
        self.buf[:, :-1] = self.buf[:, 1:]; self.buf[:, -1] = frame(obs, wh); self.age = np.where(fin, 0, self.age + live); self.best[fin] = 0
        return out


def windows(X, off=OFF): return np.concatenate([X[:, TICKS - o - W:TICKS - o] for o in off])


def train(pos, neg, seed=0, epochs=12, ratio=3.0):
    """pos, neg: windows. neg weighs `ratio` times as much as pos -> weights for guess()"""
    return learn([on_card(pos), on_card(neg)], None, len(pos), seed, epochs, ratio)


def on_card(X):
    import torch
    return torch.from_numpy(np.concatenate([feats(X[i:i + 2048]) for i in range(0, len(X), 2048)]) if len(X) else np.zeros((0, W // 2 * 24), np.float32)).to("cuda" if torch.cuda.is_available() else "cpu")


def learn(parts, times, n_pos, seed=0, epochs=12, ratio=3.0):
    """parts: feats() on the card, the first n_pos rows are the real thing; times: how often each part counts (None: once)"""
    import torch
    torch.manual_seed(seed); F = torch.cat([p.repeat(k, 1) for p, k in zip(parts, times or [1] * len(parts))]); dev = F.device; n = len(F); m, s = F.mean(0), F.std(0, correction=0).clamp(min=.05); X = ((F - m) / s).clamp(-5, 5); del F
    y = torch.zeros(n, device=dev); y[:n_pos] = 1; w = torch.where(y > 0, .5 / n_pos, ratio * .5 / (n - n_pos)) * n
    L = [torch.nn.Linear(X.shape[1], 128), torch.nn.Linear(128, 64), torch.nn.Linear(64, 1)]; R, D = torch.nn.ReLU(), torch.nn.Dropout(.2); net = torch.nn.Sequential(D, L[0], R, D, L[1], R, L[2]).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05, fused=dev.type == "cuda")
    for _ in range(epochs):
        for b in torch.randperm(n, device=dev).split(512): x = X[b]; loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(x + .05 * torch.randn_like(x))[:, 0], y[b], reduction="none") * w[b]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    P = {"m": m.cpu().numpy(), "s": s.cpu().numpy()}
    for i, l in enumerate(L): P[f"w{i}"], P[f"b{i}"] = l.weight.detach().cpu().numpy().T, l.bias.detach().cpu().numpy()
    return P


def auc(p, y): r = np.empty(len(p)); r[np.argsort(p, kind="stable")] = np.arange(1, len(p) + 1); n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / max(n * (len(y) - n), 1)


def record(job):
    name, net, frozen, seed, steps = job
    import torch
    from allen_bot.fastnet import attach_all
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False); N = 32
    env, p = _duel(net, "past:" + frozen, N, seed); attach_all(env, p); run = Runner(p, N); buf = np.zeros((N, TICKS, len(CH)), np.float32); age = np.zeros(N, int); out = []; held = [None] * N; wait = np.full(N, -1); rng = np.random.default_rng(seed)

    def each_tick(stats, obs2, alive2, alive_now, live, wh, fin):
        k = (stats[:, 0, 0] > 0) & live
        for e in range(N):
            if k[e]: wait[e] = -1
            elif wait[e] == 0 or (fin[e] and wait[e] > 0): out.append(held[e]); wait[e] = -1
            elif wait[e] > 0: wait[e] -= 1
            elif live[e] and age[e] >= TICKS and rng.random() < 1 / 60: held[e] = buf[e].copy(); wait[e] = LEAD
        wait[fin] = -1; buf[:, :-1] = buf[:, 1:]; buf[:, -1] = frame(obs2, env.arena_wh[env.get_arena_indices()]); age[:] = np.where(fin, 0, age + live)
        return np.zeros((N, env.L), np.float32)
    env.bias = {"time": 0.0}; env._bias_pay = each_tick
    with torch.no_grad():
        for _ in range(steps):
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1); env.step(a); run.reset(env.ended); env.pop_infos()
    return name, np.array(out, np.float32).reshape(-1, TICKS, len(CH))


def fit(out, plain, held, files):
    from allen_bot.setups import name_setups
    D = [np.load(f) for f in files]; X = np.concatenate([d["X"][:, :, :22] for d in D]); X = np.concatenate([X, np.zeros((*X.shape[:2], len(CH) - 22), np.float32)], -1); n = np.concatenate([d["name"] for d in D]); trick = dict(name_setups(X)[0])["throw, then clash"]
    Q = np.load(plain); q, qn = Q["X"], Q["name"]; te, qe = np.isin(n, held), np.isin(qn, held); print(f"{trick.sum()} trick kills, {(~trick).sum()} others, {len(q)} ordinary windows; never seen in training: {', '.join(held)}")
    neg = np.concatenate([windows(X[~te & ~trick]), windows(q[~qe], (0, 30))]); P = train(windows(X[~te & trick]), neg); g = lambda x, o: guess(P, windows(x, (o,)))
    for o in (0, 12, 24): print(f"bots it never saw, {o:2d} ticks before the kill: trick against other kills AUC {auc(np.r_[g(X[te & trick], o), g(X[te & ~trick], o)], np.r_[np.ones((te & trick).sum(), bool), np.zeros((te & ~trick).sum(), bool)]):.3f}, against ordinary play {auc(np.r_[g(X[te & trick], o), g(q[qe], 0)], np.r_[np.ones((te & trick).sum(), bool), np.zeros(qe.sum(), bool)]):.3f}")
    print(f"mean pay at the kill: tricks {worth(g(X[te & trick], 0)).mean():.2f}, other kills {worth(g(X[te & ~trick], 0)).mean():.2f}, an ordinary moment {worth(g(q[qe], 0)).mean():.3f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True); np.savez(out, **P); np.savez_compressed(Path(out).with_name("base.npz"), pos=X[~te & trick], neg=X[~te & ~trick], q=q[~qe])


def refit(folder, wait=.5):
    """The clips we begin with are worked out once and stay on the card; every fake is read and worked out once."""
    d = Path(folder); B = np.load(d / "base.npz"); real = windows(B["pos"], (0,)); pos, neg = on_card(windows(B["pos"])), on_card(np.concatenate([windows(B["neg"]), windows(B["q"], (0, 30))])); have = 0; known = {}; t0 = time.time()
    while not (d / "STOP").exists():
        fs = sorted((f for f in d.glob("fakes_*.npy") if ".tmp" not in f.name), key=lambda f: f.stat().st_mtime)
        if len(fs) >= have + 8:
            t = time.time(); have = len(fs); known = {f: known.get(f) or (lambda x: (x, on_card(x)))(np.load(f)) for f in fs[-150:]}; F = np.concatenate([x for x, _ in known.values()]); r = max(len(neg) // 2 // len(F), 1)
            P = learn([pos, neg, *[c for _, c in known.values()]], [1, 1, *[r] * len(known)], len(pos)); tmp = d / "new.npz"; np.savez(tmp, **P); os.replace(tmp, d / "guesser.npz")
            print(f"{(time.time() - t0) / 60:.1f} min: {len(F)} fakes; still believed {worth(guess(P, F)).mean():.2f}, the real ones {worth(guess(P, real)).mean():.2f}; took {time.time() - t:.1f} s", flush=True)
        time.sleep(wait)


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "record":
        from multiprocessing import get_context
        jobs = [(x.split("=")[0], *x.split("=")[1].split(":"), s, int(a[2])) for x in a[3:] for s in (31, 32)]
        with get_context("spawn").Pool(int(a[0])) as P: R = P.map(record, jobs, chunksize=1)
        np.savez_compressed(a[1], name=np.concatenate([[r[0]] * len(r[1]) for r in R]), X=np.concatenate([r[1] for r in R])); print({n: sum(len(r[1]) for r in R if r[0] == n) for n in dict.fromkeys(r[0] for r in R)})
    elif sys.argv[1] == "fit": fit(a[0], a[1], a[2].split(","), a[3:])
    else: refit(a[0])
