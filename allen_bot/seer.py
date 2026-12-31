"""D178 (Allen): a net of its own that says what happens next, trained once on saved play of many bots, kept between runs.

The answers hardly depend on who asks, so play of older nets stays good data (off-policy). The main net still decides; this one only tells it.
  python -m allen_bot.seer collect NET.pt OPP OUT.npz STEPS SEED        plays and saves (training saves the same with --save-play DIR)
  python -m allen_bot.seer fit OUT.pt SECONDS TEST.npz,TEST.npz DATA.npz...     learns from DATA, graded on TEST: other nets, other opponents
Saved are the facts (foresee.py), not the answers, so new questions can be asked of old play as long as they come from those."""
from __future__ import annotations

import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from allen_bot import foresee as Q
from allen_bot.features import TOTAL_FEAT_DIM_PATH as P
from allen_bot.recall import REC_W

COLS = np.r_[0:150, 326:400, P:P + REC_W]  # me, the nearest enemy, two discs, presses and recalls: no map pictures
D = len(COLS)
NAMES = (*Q.YES_NO, *Q.WHERE, *Q.MORE)
N_YES, N_XY, N_OUT = Q.N_YES, Q.N_XY, Q.N_YES + Q.N_XY + Q.N_MORE


class Seer(nn.Module):
    def __init__(self, w: int = 256):
        super().__init__()
        self.register_buffer("mu", torch.zeros(D)); self.register_buffer("sd", torch.ones(D))
        self.net = nn.Sequential(nn.Linear(D, w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, N_OUT))

    def forward(self, x):
        return self.net(((x - self.mu) / self.sd).clamp(-8, 8))


def pack(roll: dict, seats: slice) -> dict:
    """What is kept of a rollout, for some of the matches."""
    g = {k: roll[k][:roll["act"].shape[0], seats] for k in ("obs", "priv", "rew", "died", "mask", "fresh", "act")}
    f = Q.facts(*(g[k] for k in ("obs", "priv", "rew", "died", "mask", "fresh")))
    return {"x": g["obs"][..., COLS].astype(np.float16), "f": Q.more_facts(f, g["obs"], g["act"][..., 0]), "a": g["act"][..., 0].astype(np.int16), "opp": np.array(roll["opp"][:len(f), seats], np.int16) if "opp" in roll else None}


def collect(net, opp, out, steps=1300, seed=77, N=48):
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed); torch.set_num_threads(1)
    env, p = _duel(net, opp, N, seed=seed); run, fresh, hid, rows = Runner(p, N), np.ones(N, bool), {}, []
    p.actor_heads[0].register_forward_hook(lambda m, i, o: hid.__setitem__("h", i[0]))
    with torch.no_grad():
        for _ in range(steps):
            o, v = np.array(env.learner_obs()), np.array(env.privileged_obs())
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(o))], -1)
            _, r, _, _, mask = env.step(a)
            k = pack({"obs": o[None], "priv": v[None], "rew": r[None], "died": env.died[:, 0][None].copy(), "mask": mask[None], "fresh": fresh[None], "act": a[None]}, slice(None))
            rows.append((k["x"][0], k["f"][0], k["a"][0], hid["h"].numpy().astype(np.float16)))
            fresh = env.ended.copy(); run.reset(fresh); env.pop_infos()
    x, f, a, h = (np.stack(c) for c in zip(*rows))
    np.savez(out, x=x, f=f, a=a, h=h, who=net, opp_name=opp); print(net[-24:], opp[-24:], x.shape, "rounds", int(f[..., 11].sum()), flush=True)


class Told(nn.Module):
    """A finished Seer inside another net's actor: buffers, so it goes wherever that net goes and nothing trains it."""

    def __init__(self, w: int):
        super().__init__()
        for n, shape in (("mu", (D,)), ("sd", (D,)), ("w0", (w, D)), ("b0", (w,)), ("w1", (w, w)), ("b1", (w,)), ("w2", (N_OUT, w)), ("b2", (N_OUT,))):
            self.register_buffer(n, torch.zeros(shape))

    def take(self, file: str, unheard: tuple = ()) -> None:
        """unheard: inputs the bot is told and older nets were not (D269). Where this one hardly saw anything but 0 while it learned (its sd is .05 then), a 1 would come in as 20 on weights nobody taught: they become 0."""
        d = dict(torch.load(file, map_location="cpu", weights_only=True)["seer"])
        for n, k in (("mu", "mu"), ("sd", "sd"), ("w0", "net.0.weight"), ("b0", "net.0.bias"), ("w1", "net.3.weight"), ("b1", "net.3.bias"), ("w2", "net.6.weight"), ("b2", "net.6.bias")):
            getattr(self, n).copy_(d[k])
        self.deaf(unheard)

    def deaf(self, unheard) -> None:
        self.w0[:, [i for i in places(unheard) if self.sd[i] < .1]] = 0

    @torch.no_grad()
    def forward(self, obs):
        x = ((obs[:, cols_on(obs.device)] - self.mu) / self.sd).clamp(-8, 8)
        x = F.linear(F.gelu(F.linear(F.gelu(F.linear(x, self.w0, self.b0)), self.w1, self.b1)), self.w2, self.b2)
        return torch.cat([x[:, :N_YES].sigmoid(), x[:, N_YES:N_YES + N_XY].clamp(-4, 4), x[:, N_YES + N_XY:].sigmoid()], 1)


COLS_T = torch.from_numpy(COLS)
_ON: dict = {}


def cols_on(device) -> torch.Tensor:
    """COLS there, sent once: a copy at every call makes the processor wait for the card"""
    if device.type == "cpu":
        return COLS_T
    if device not in _ON:
        there = COLS_T.to(device)
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return there  # memory of a recording: not ours to keep
        _ON[device] = there
    return _ON[device]


def places(inputs) -> list[int]:
    """where these inputs of the bot come into this net; those it does not read are left out"""
    return [int(i) for c in inputs for i in np.flatnonzero(COLS == c)]


class Saver:
    """Training's own play: the same SEATS matches all along, in files of about ROWS decisions a match; close() writes the last, shorter one."""
    SEATS, ROWS = 16, 2048

    def __init__(self, folder, run, seed):
        from pathlib import Path
        self.dir, self.run, self.seed, self.rows, self.n, self.k = Path(folder), run, seed, [], 0, 0
        self.dir.mkdir(parents=True, exist_ok=True)
        while (self.dir / f"{run}_{self.k:04d}.npz").exists():  # a run that goes on after a stop
            self.k += 1

    def add(self, roll):
        self.rows.append(pack(roll, slice(0, self.SEATS))); self.n += len(self.rows[-1]["x"])
        if self.n >= self.ROWS:
            self.write()

    def close(self):
        if self.n >= 128:  # less has no half second ahead worth keeping
            self.write()

    def write(self):
        if self.n:
            p = self.dir / f"{self.run}_{self.k:04d}.npz"
            with open(str(p) + ".part", "wb") as fh:
                np.savez(fh, **{k: np.concatenate([r[k] for r in self.rows]) for k in ("x", "f", "a", "opp")}, who=self.run, opp_name="")
            import os
            os.replace(str(p) + ".part", p); self.rows, self.n = [], 0; self.k += 1


def load(p):
    """-> x (T, B, D) and the answers of its rows, the last half second left out"""
    d = np.load(p, allow_pickle=False); f = d["f"]; yes, ok, xy, oxy = Q.answers(f[..., :Q.N_FACTS]); y2, ok2 = Q.more_answers(f); T = len(yes)
    return d["x"][:T], (yes, ok, xy, oxy, y2, ok2), (d["h"][:T] if "h" in d.files else None)


def losses(out, a, i):
    return Q.loss(out, *(torch.from_numpy(v[i].astype(np.float32)) for v in a)) * torch.tensor(Q.AVERAGE + Q.AVERAGE_MORE)


def _flat(L):
    n = len(L[0][1]); return np.concatenate([x.reshape(-1, D) for x, _, _ in L]), [np.concatenate([a[k].reshape(-1, a[k].shape[-1]) for _, a, _ in L]) for k in range(n)]


def fit(out, seconds, test, files, w=256, seed=0, batch=3072):
    torch.manual_seed(seed); g = np.random.default_rng(seed); torch.set_num_threads(3)
    X, A = _flat([load(p) for p in files]); any_ = np.nonzero(A[1].any(1))[0]; cut = np.nonzero(A[5][:, 2:].any(1))[0]; print(f"{len(X):,} moments, {len(cut):,} with a slash", flush=True)
    m = Seer(w); s = X[g.choice(len(X), 60000)].astype(np.float32); m.mu[:] = torch.from_numpy(s.mean(0)); m.sd[:] = torch.from_numpy(s.std(0) + .05)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.01); avg = torch.tensor(Q.AVERAGE + Q.AVERAGE_MORE); t0 = time.time(); n = 0
    while (gone := (time.time() - t0) / seconds) < 1:
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, 3 * (1 - gone)) + 1e-5
        i, j = g.choice(any_, batch), g.choice(cut, 512); z = m.train()(torch.from_numpy(X[np.r_[i, j]].astype(np.float32)))
        l = (losses(z[:batch], A, i) / avg)[:-1].sum() + (losses(z[batch:], A, j) / avg)[-1]  # slashes are rare: rows of their own
        opt.zero_grad(); l.backward(); opt.step(); n += 1
    torch.save({"seer": m.state_dict(), "w": w, "files": list(files)}, out); print(f"{n} steps -> {out}"); m.eval(); grade(m, test)


def grade(m, test):
    """Loss per question, lower is better, on the last quarter of the matches of a net it never saw. 'main net' = the best linear reading of that
    net's own last layer, learned on the other three quarters of these very matches: a head start for the main net."""
    print(f"{'':32}" + "".join(f"{n[:22]:>24}" for n in NAMES))
    for p in test:
        x, a, h = load(p); T, B = x.shape[:2]; c = B * 3 // 4; te = [v[:, c:].reshape(-1, v.shape[-1]) for v in a]; tr = [v[:, :c].reshape(-1, v.shape[-1]) for v in a]; al = np.arange(T * (B - c))
        with torch.no_grad(): s = losses(m(torch.from_numpy(x[:, c:].reshape(-1, D).astype(np.float32))), te, al)
        H, Ht = (torch.from_numpy(v.reshape(-1, h.shape[-1]).astype(np.float32)) for v in (h[:, :c], h[:, c:])); mu, sd = H.mean(0), H.std(0) + .05; r = nn.Linear(H.shape[1], N_OUT); o = torch.optim.AdamW(r.parameters(), 3e-3, weight_decay=.01)
        g = np.random.default_rng(1); best = torch.full((len(NAMES),), 9.0); q0 = torch.zeros(len(al), N_OUT)
        for k in range(1500):
            i = g.integers(0, len(H), 4096); l = losses(r((H[i] - mu) / sd), tr, i).sum(); o.zero_grad(); l.backward(); o.step()
            if k % 100 == 99:
                with torch.no_grad(): best = torch.minimum(best, losses(r((Ht - mu) / sd), te, al))
        with torch.no_grad():
            for y, k, at in ((te[0], te[1], 0), (te[4], te[5], N_YES + N_XY)):
                b = ((y * k).sum(0) / np.maximum(k.sum(0), 1)).clip(1e-3, 1 - 1e-3); q0[:, at:at + y.shape[1]] = torch.from_numpy(np.log(b / (1 - b)).astype(np.float32))
            base = losses(q0, te, al)
        for name, v in (("always the average", base), ("main net", best), ("this net", s)): print(f"{p.split('/')[-1][:18]:>18} {name[:12]:>12} " + "".join(f"{float(q):24.3f}" for q in v), flush=True)


if __name__ == "__main__":
    c, *r = sys.argv[1:]
    if c == "collect": collect(r[0], r[1], r[2], int(r[3]), int(r[4]))
    else: fit(r[0], float(r[1]), r[2].split(","), r[3:])
