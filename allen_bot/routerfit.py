"""D187 (Allen: "separate some nets so that we can train nets separately on off-policy data"; "training the auto router separately across a bunch of
different bots"): the auto router, a net of its own, learns from recorded moments in which every place was tried (PLACES=1 rewind.py collect).
It learns to say how good each place is; no odds, no luck of one's own later moves. Judged on recordings it never saw.

  python -m allen_bot.routerfit fit OUT.pt NET.pt TRAIN.npz,.. TEST.npz,.. [KIND]
KIND  own      a net of its own, from nothing (of NET only the shape and the prediction net are used)
      blind    the same without the prediction net's answers
      head     inside: a small head on the hidden layer NET already has, NET itself stays as it is
      inside   inside: the head and all of NET's trunk and memory learn on from where they are
      shared   inside: NET stays as it is; one small scorer for all places, fed by the hidden layer, which place it is, which way and how far
      pv       own + the true state of the opponent, which no bot sees in a match: how much could be known (IDEAS 65)
FRAC (share of the moments), MOST (that many at most), ONLY (name,name: these enemies; placerec.py's recordings), SEED, THREADS, DEVICE (mps, cuda) in the environment.
START (kind own): begin with the trained eyes of this main net, or with this router, instead of from chance (D285); LR: the highest learning rate, EPOCHS.
Recordings that say who the enemy was: an eighth of the enemies is kept out of the lessons and decides when to stop, else an eighth of the moments.
head, shared and inside need recordings of NET itself."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn

from allen_bot.goals import GOAL_W, GOALS, N_GOALS


def load(files, pv=False, only=()):
    """obs, memory of the main net, rating of every place (nan = not there), the odds the bot itself gave them; only: moments against these enemies"""
    O, S, Q, L = [], [], [], []
    for f in files:
        d = np.load(f)
        if only:
            d = dict(d); at = np.isin(np.array([os.path.basename(x).removesuffix(".pt") for x in d["foes"]])[d["foe"]], only); d = {k: v[at] if v.ndim and len(v) == len(at) and k != "foes" else v for k, v in d.items()}
        q = np.full((len(d["m"]), N_GOALS), np.nan, np.float32); i, k = np.nonzero(d["m"] >= 0); q[i, d["m"][i, k].astype(int)] = d["q"][i, k]; O.append(np.concatenate([d["o"], d["pv"]], 1) if pv else d["o"]); S.append(d["st"][:, :, :128] if "st" in d else np.zeros((len(d["m"]), 2, 0), np.float32)); Q.append(q); L.append(d["l"])
    return tuple(torch.from_numpy(np.concatenate(x)) for x in (O, S, Q, L))


def enemies(files):
    """who the enemy was in every moment, None if the recordings do not say"""
    D = [np.load(f) for f in files]
    return np.concatenate([np.array([os.path.basename(str(x)).removesuffix(".pt") for x in d["foes"]])[d["foe"]] for d in D]) if all("foes" in d for d in D) else None


def begin(r, start):
    """r (Own) begins with what START knows: a router that was fitted before, or the eyes of a main net. Its head stays new with a main net's eyes: that one never rated places"""
    sd = torch.load(start, map_location="cpu", weights_only=True)
    if "router" in sd: r.load_state_dict(sd["router"]); return
    mine, his = r.enc.state_dict(), {k.removeprefix("actor_enc."): v for k, v in sd.items() if k.startswith("actor_enc.")}
    if bad := [k for k, v in mine.items() if k not in his or his[k].shape != v.shape]: raise ValueError(f"{start} has other eyes than this router: {bad[:4]}")
    r.enc.load_state_dict({k: his[k] for k in mine})


def fresh(net, hidden=None):
    """A new router with the inputs of NET, and its prediction net if it has one"""
    from allen_bot.policy import AllenPolicy, ckpt_obs_dim
    sd = torch.load(net, map_location="cpu", weights_only=True); from allen_bot.policy import arch_from_state_dict
    a = {**arch_from_state_dict(sd), "router": True, "router_lstm": 0}; a |= {"hidden": hidden} if hidden else {}
    p = AllenPolicy(obs_dim=ckpt_obs_dim(sd), **a); r = p.actor_enc.router
    if hasattr(r.enc, "seer"):
        for n, b in r.enc.seer.named_buffers(): b.copy_(sd["actor_enc.seer." + n])
    return r


class Inside(nn.Module):
    """The main net's trunk and memory with a head for the places on top."""

    def __init__(self, net, learn: bool):
        super().__init__(); from allen_bot.policy import AllenPolicy, ckpt_obs_dim
        self.p = AllenPolicy.from_checkpoint(net, obs_dim=ckpt_obs_dim(net), actor_only=True); w = self.p.hidden_size; self.learn = learn
        self.head = nn.Linear(w, N_GOALS) if learn else nn.Sequential(nn.Linear(w, 128), nn.GELU(), nn.Linear(128, N_GOALS))
        nn.init.normal_((self.head if learn else self.head[2]).weight, std=.01)

    def hid(self, o, st):
        with torch.set_grad_enabled(self.learn and torch.is_grad_enabled()):
            return self.p.actor_enc.core(self.p.actor_enc(o)[None], st.transpose(0, 1).contiguous())[0][0]

    def score(self, h, o):
        return self.head(h)

    def lessons(self):
        return [*self.head.parameters(), *(self.p.actor_enc.parameters() if self.learn else [])]


class Shared(Inside):
    def __init__(self, net):
        super().__init__(net, False); w = self.p.hidden_size; self.squeeze = nn.Sequential(nn.Linear(w, 32), nn.GELU()); self.head = nn.Sequential(nn.Linear(32 + 4 + N_GOALS, 64), nn.GELU(), nn.Linear(64, 1))

    def score(self, h, o):
        g = o[:, -GOAL_W:][:, :4 * N_GOALS].reshape(-1, N_GOALS, 4); n = len(o)
        return self.head(torch.cat([self.squeeze(h)[:, None].expand(-1, N_GOALS, -1), g, torch.eye(N_GOALS).expand(n, -1, -1)], -1))[..., 0]

    def lessons(self):
        return [*self.head.parameters(), *self.squeeze.parameters()]


class Own(nn.Module):
    def __init__(self, net, seer: bool):
        super().__init__(); r = fresh(net); self.enc, self.head = r.enc, r.head
        if not seer and hasattr(self.enc, "seer"): self.enc.seer.b2.fill_(0.); self.enc.seer.w2.fill_(0.)

    def hid(self, o, st):
        return self.enc(o)

    def score(self, h, o):
        return self.head(h)

    def lessons(self):
        return list(self.parameters())


class Teacher(Own):
    """kind pv: own, and it also sees what the judge sees (the opponent's true state). Not for a match: it says how much there is to know."""

    def __init__(self, net, O, w):
        super().__init__(net, True); self.w = w; h = self.head.in_features if hasattr(self.head, "in_features") else fresh(net).head.in_features
        self.register_buffer("mu", O[:, w:].mean(0)); self.register_buffer("sd", O[:, w:].std(0) + .05); self.more = nn.Sequential(nn.Linear(O.shape[1] - w, 256), nn.GELU(), nn.Linear(256, h))

    def hid(self, o, st):
        return self.enc(o[:, :self.w]) + self.more(((o[:, self.w:] - self.mu) / self.sd).clamp(-5, 5))


def judge(name, v, Q, L):
    """v (n, places): what is thought of each place. -> rating of the best one against what the bot's own odds bring"""
    ok = ~torch.isnan(Q); q = torch.nan_to_num(Q); own = (torch.softmax(L.masked_fill(~ok, -1e9), 1) * q).sum(1); at = v.masked_fill(~ok, -1e9).argmax(1); g = q.gather(1, at[:, None])[:, 0] - own
    top = torch.bincount(at, minlength=N_GOALS).float() / len(at); print(f"{name}: {g.mean():+.4f} +- {1.96 * g.std() / len(g) ** .5:.4f} | goes to " + ", ".join(f"{GOALS[i]} {top[i]:.0%}" for i in top.argsort(descending=True)[:5]), flush=True); return float(g.mean())


def fit(out, net, train, test, kind="own", epochs=0, mb=256):
    epochs = epochs or int(os.environ.get("EPOCHS", 30))
    torch.set_num_threads(int(os.environ.get("THREADS", 4))); torch.manual_seed(int(os.environ.get("SEED", 0)))
    dev = torch.device(os.environ.get("DEVICE", "cpu")); only = tuple(x for x in os.environ.get("ONLY", "").split(",") if x)
    O, S, Q, L = load(train, kind == "pv", only); To, Ts, Tq, Tl = load(test, kind == "pv"); n = len(O); perm = torch.randperm(n)[:min(int(n * float(os.environ.get("FRAC", 1))), int(os.environ.get("MOST", n)))]; n = len(perm); who = None if only else enemies(train)
    if who is None: va, tr = perm[:n // 8], perm[n // 8:]
    else: E = np.unique(who); out_ = torch.from_numpy(np.isin(who, np.random.default_rng(7).permutation(E)[:max(1, len(E) // 8)]))[perm]; va, tr = perm[out_], perm[~out_]
    C = lambda q: q - torch.nanmean(q, 1, keepdim=True)
    print(f"[{kind}] {n} moments to learn from, {len(To)} to test on. Rating won over the bot's own choice of place, on the test:")
    judge("always the enemy", torch.eye(N_GOALS)[0].expand(len(To), -1), Tq, Tl); judge("the best place on average", torch.nanmean(C(Q), 0).expand(len(To), -1), Tq, Tl); judge("its own likeliest", Tl, Tq, Tl)
    r = Shared(net) if kind == "shared" else Inside(net, kind == "inside") if kind in ("head", "inside") else Teacher(net, O, np.load(train[0])["o"].shape[1]) if kind == "pv" else Own(net, kind == "own"); top = float(os.environ.get("LR", 3e-4 if kind == "inside" else 1e-3))
    if os.environ.get("START"): begin(r, os.path.expanduser(os.environ["START"]))
    r.to(dev); ps = r.lessons(); opt = torch.optim.AdamW(ps, 3e-4, weight_decay=.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, top, total_steps=epochs * (len(tr) // mb + 1)); drop = nn.Dropout(.2); best = (float("inf"), None)
    def loss(o, s, q, train=False):
        o, s, q = o.to(dev).float(), s.to(dev), q.to(dev); ok = ~torch.isnan(q); t = torch.nan_to_num(C(q)); h = r.hid(o, s); v = r.score(drop(h) if train else h, o); v = v - (v * ok).sum(1, keepdim=True) / ok.sum(1, keepdim=True); return (nn.functional.smooth_l1_loss(v, t, reduction="none", beta=.3) * ok).sum() / ok.sum()
    batched = lambda f, *x: torch.cat([f(*[y[i:i + 2048] for y in x]) for i in range(0, len(x[0]), 2048)])
    zero = float((nn.functional.smooth_l1_loss(torch.zeros_like(Q[va]), torch.nan_to_num(C(Q[va])), reduction="none", beta=.3) * ~torch.isnan(Q[va])).sum() / (~torch.isnan(Q[va])).sum())
    for e in range(epochs):
        r.train()
        for i in tr[torch.randperm(len(tr))].split(mb):
            l = loss(O[i], S[i], Q[i], True); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(ps, .5); opt.step(); sched.step()
        r.eval()
        with torch.no_grad(): l = sum(float(loss(O[i], S[i], Q[i])) * len(i) for i in va.split(4096)) / len(va)
        if l < best[0]: best = (l, {k: v.clone() for k, v in r.state_dict().items()}, e)
    print(f"held-out error {best[0]:.4f} (says nothing: {zero:.4f}, {1 - best[0] / zero:+.2%}, {len(va)} moments), best after {best[2] + 1} of {epochs} rounds"); r.load_state_dict(best[1])
    with torch.no_grad():
        v = batched(lambda o, s: r.score(r.hid(o.to(dev).float(), s.to(dev)), o.to(dev).float()).cpu(), To, Ts); judge(f"THE ROUTER ({kind})", v, Tq, Tl); i = 0
        for f in test: m = len(np.load(f)["m"]); judge("  " + os.path.basename(f), v[i:i + m], Tq[i:i + m], Tl[i:i + m]); i += m
    torch.save({"kind": kind, "router": {k: v.cpu() for k, v in r.state_dict().items()}, "net": net}, out)


if __name__ == "__main__":
    fit(sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(","), *sys.argv[6:7])
