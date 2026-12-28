"""D183: the match bot (.npz) with the move rater's advice (ratefit.py), numpy only, so the advice can sit the exam.
  python -m allen_bot.raterbot convert RATER.pt OUT.npz      then mickcheese variant  NET.npz@rOUT.npz:32   (odds x exp(32 x rating))"""
import sys

import numpy as np


def rate(w, x):
    """-> rating per move, mean of the nets in the file."""
    out = 0.
    for i in range(int(w["n"])):
        g = lambda k: w[f"{i}.{k}"]
        z = np.clip((x - g("mu")) / g("sd"), -5, 5)
        for l in ("body.1", "body.4"): z = np.maximum(g(l + ".weight") @ z + g(l + ".bias"), 0)
        out = out + g("base.weight") @ z + g("base.bias") + g("move.weight") @ z + g("move.bias")
    return out[1:54] / int(w["n"])  # after the 53 moves come the plans of D164


def advise(bot, file, beta):
    w = dict(np.load(file)); lin, plain, hid = bot._lin, bot.logits_from_features, {}
    def spy(name, x):
        if name == "actor_heads.0": hid["h"] = x
        return lin(name, x)
    def new(f):
        out = plain(f); x = np.concatenate([f[:150], f[326:400], f[2522:], hid["h"]])
        assert len(x) == len(w["0.mu"]), (len(x), len(w["0.mu"])); out[0] = out[0] + beta * rate(w, x); return out
    bot._lin, bot.logits_from_features = spy, new; return bot


if __name__ == "__main__":
    import torch
    from allen_bot.ratefit import Rater
    S = torch.load(sys.argv[2], weights_only=True); w = {f"{i}.{k}": v.numpy() for i, s in enumerate(S) for k, v in s.items()}; w["n"] = len(S); np.savez(sys.argv[3], **w)
    x = torch.randn(200, len(S[0]["mu"])) * S[0]["sd"] + S[0]["mu"]; t = 0
    for s in S: n = Rater(x.shape[1], len(s["move.bias"])).eval(); n.load_state_dict(s); t = t + n(x).detach().numpy()[:, 1:54] / len(S)
    print("same as the torch rater, largest difference", float(np.abs(np.stack([rate(w, v) for v in x.numpy()]) - t).max()))
