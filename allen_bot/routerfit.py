"""D187 (Allen: "separate some nets so that we can train nets separately on off-policy data"; "training the auto router separately across a bunch of
different bots"): the auto router, a net of its own, learns from recorded moments in which every place was tried (PLACES=1 rewind.py collect).
It learns to say how good each place is; no odds, no luck of one's own later moves. Judged on recordings it never saw.

  python -m allen_bot.routerfit fit OUT.pt NET.pt TRAIN.npz,.. TEST.npz,..     NET.pt: any net with the router's inputs (only its shape and prediction net are used)"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn

from allen_bot.goals import GOALS, N_GOALS


def load(files):
    """obs, memory of the main net, rating of every place (nan = not there), the odds the bot itself gave them"""
    O, Q, L = [], [], []
    for f in files:
        d = np.load(f); q = np.full((len(d["m"]), N_GOALS), np.nan, np.float32); i, k = np.nonzero(d["m"] >= 0); q[i, d["m"][i, k]] = d["q"][i, k]; O.append(d["o"]); Q.append(q); L.append(d["l"])
    return tuple(torch.from_numpy(np.concatenate(x)) for x in (O, Q, L))


def fresh(net, hidden=None):
    """A new router with the inputs of NET, and its prediction net if it has one"""
    from allen_bot.policy import AllenPolicy, ckpt_obs_dim
    sd = torch.load(net, map_location="cpu", weights_only=True); from allen_bot.policy import arch_from_state_dict
    a = {**arch_from_state_dict(sd), "router": True, "router_lstm": 0}; a |= {"hidden": hidden} if hidden else {}
    p = AllenPolicy(obs_dim=ckpt_obs_dim(sd), **a); r = p.actor_enc.router
    if hasattr(r.enc, "seer"):
        for n, b in r.enc.seer.named_buffers(): b.copy_(sd["actor_enc.seer." + n])
    return r


def worth(r, o):
    return r.head(r.enc(o))


def judge(name, v, Q, L):
    """v (n, places): what is thought of each place. -> rating of the best one against what the bot's own odds bring"""
    ok = ~torch.isnan(Q); q = torch.nan_to_num(Q); own = (torch.softmax(L.masked_fill(~ok, -1e9), 1) * q).sum(1); at = v.masked_fill(~ok, -1e9).argmax(1); g = q.gather(1, at[:, None])[:, 0] - own
    top = torch.bincount(at, minlength=N_GOALS).float() / len(at); print(f"{name}: {g.mean():+.4f} +- {1.96 * g.std() / len(g) ** .5:.4f} | goes to " + ", ".join(f"{GOALS[i]} {top[i]:.0%}" for i in top.argsort(descending=True)[:5]), flush=True); return float(g.mean())


def fit(out, net, train, test, epochs=30, mb=256):
    torch.set_num_threads(int(os.environ.get("THREADS", 4))); torch.manual_seed(int(os.environ.get("SEED", 0)))
    O, Q, L = load(train); To, Tq, Tl = load(test); n = len(O); perm = torch.randperm(n); va, tr = perm[:n // 8], perm[n // 8:]; C = lambda q: q - torch.nanmean(q, 1, keepdim=True)
    print(f"{n} moments to learn from, {len(To)} to test on. Rating won over the bot's own choice of place, on the test:")
    judge("always the enemy", torch.eye(N_GOALS)[0].expand(len(To), -1), Tq, Tl); judge("the best place on average", torch.nanmean(C(Q), 0).expand(len(To), -1), Tq, Tl); judge("its own likeliest", Tl, Tq, Tl)
    r = fresh(net); ps = [p for p in r.parameters()]; opt = torch.optim.AdamW(ps, 3e-4, weight_decay=.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * (len(tr) // mb + 1)); drop = nn.Dropout(.2); best = (9., None)
    def loss(o, q, train=False):
        ok = ~torch.isnan(q); t = torch.nan_to_num(C(q)); h = r.enc(o); v = r.head(drop(h) if train else h); v = v - (v * ok).sum(1, keepdim=True) / ok.sum(1, keepdim=True); return (nn.functional.smooth_l1_loss(v, t, reduction="none", beta=.3) * ok).sum() / ok.sum()
    batched = lambda f, *x: torch.cat([f(*[y[i:i + 2048] for y in x]) for i in range(0, len(x[0]), 2048)])
    zero = float((nn.functional.smooth_l1_loss(torch.zeros_like(Q[va]), torch.nan_to_num(C(Q[va])), reduction="none", beta=.3) * ~torch.isnan(Q[va])).sum() / (~torch.isnan(Q[va])).sum())
    for e in range(epochs):
        r.train()
        for i in tr[torch.randperm(len(tr))].split(mb):
            l = loss(O[i], Q[i], True); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(ps, .5); opt.step(); sched.step()
        r.eval()
        with torch.no_grad(): l = float(loss(O[va], Q[va]))
        if l < best[0]: best = (l, {k: v.clone() for k, v in r.state_dict().items()}, e)
    print(f"held-out error {best[0]:.4f} (says nothing: {zero:.4f}), best after {best[2] + 1} of {epochs} rounds"); r.load_state_dict(best[1])
    with torch.no_grad():
        v = batched(lambda o: worth(r, o), To); judge("THE ROUTER", v, Tq, Tl); i = 0
        for f in test: m = len(np.load(f)["m"]); judge("  " + os.path.basename(f), v[i:i + m], Tq[i:i + m], Tl[i:i + m]); i += m
    torch.save({"router": r.state_dict(), "net": net}, out)


if __name__ == "__main__":
    fit(sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(","))
