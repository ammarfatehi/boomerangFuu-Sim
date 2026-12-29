"""Allen: "we could basically use elimination [...] every single time we name a meta technique or something, we can take them off the list, and we have remaining unnamed ones that we can look at".
A SETUP is what came before a kill. The rules are tried from the top, the first that fits takes the clip off the list; what no rule takes is unnamed.
  python -m allen_bot.setups CLIPS.npz          share of every setup, who uses it, and the commonest chains of events among the unnamed"""
import sys
from collections import Counter

import numpy as np

from allen_bot.clipnet import KINDS, C, facts

SOON, PUNISH = 45, 36  # ticks: the clash, bump or push still matters; his attack was just now. A fall lasts 40 ticks before it counts as a death, so for falls the whole clip is searched


def events(X):
    """When (n, ticks) each thing began. Capitals: the killer; small: the victim; CLASH: both stunned within 2 ticks; BUMP: only the victim stunned; bump: only the killer"""
    up = lambda k: np.pad((X[:, 1:, C[k]] > .5) & (X[:, :-1, C[k]] < .5), ((0, 0), (1, 0))); wide = lambda a: np.any([np.pad(a, ((0, 0), (2, 2)))[:, s:s + a.shape[1]] for s in range(5)], 0)
    a, b = up("me_stun"), up("he_stun"); return {"DASH": up("me_dash"), "SLASH": up("me_slash"), "THROW": up("medisc_fly"), "RECALL": up("medisc_back"), "dash": up("he_dash"), "slash": up("he_slash"), "throw": up("hedisc_fly"),
            "CLASH": a & wide(b), "bump": a & ~wide(b), "BUMP": b & ~wide(a)}


def last(e):
    """Ticks before the kill at which it last began, 999 = not in the clip"""
    n = e.shape[1]; return np.where(e.any(1), n - (n - 1 - e[:, ::-1].argmax(1)), 999)


def name_setups(X, cause=None):
    """-> list of (name, mask) in the order they are tried; every clip is in one of them at most"""
    E = events(X); L = {k: last(v) for k, v in E.items()}; kind, trick, _, _ = facts(X); by = lambda *k: np.isin(kind, [KINDS.index(x) for x in k]); disc = by("disc straight", "disc after a bounce", "disc called back"); n = len(X)
    out = kind == KINDS.index("other") if cause is None else cause == "hazard"; sd = np.zeros(n, bool) if cause is None else cause == "sudden death"; soon = lambda k: L[k] <= SOON
    i = np.arange(n); t = np.clip(X.shape[1] - np.minimum(L["THROW"], 90), 0, 89); d = np.hypot(X[i, t, C["me_x"]] - X[i, t, C["he_x"]], X[i, t, C["me_y"]] - X[i, t, C["he_y"]]); d = np.where(L["THROW"] > 90, 99, d); hit = soon("CLASH") | soon("BUMP") | soon("bump")
    rules = [("sudden death", sd), ("knocked off the map", out & np.any([L[k] < 900 for k in ("CLASH", "BUMP", "bump")], 0)), ("falls off, no hit in the clip", out), ("throw, then clash", trick | (disc & soon("CLASH") & (L["THROW"] >= L["CLASH"]) & (L["THROW"] <= L["CLASH"] + 20))), ("bump, then throw", disc & soon("BUMP") & (L["THROW"] < L["BUMP"])), ("bump, then slash", by("slash") & soon("BUMP")),
             ("clash, then throw", disc & soon("CLASH") & (L["THROW"] < L["CLASH"])), ("clash, then disc called back", by("disc called back") & soon("CLASH")), ("bump, then disc called back", by("disc called back") & soon("BUMP")), ("punish: slash right after its attack", by("slash") & (np.minimum(L["dash"], L["slash"]) <= PUNISH)),
             ("disc called back, no clash", by("disc called back") & ~hit), ("long throw", by("disc straight") & ~hit & (d > 8)), ("close throw", by("disc straight") & ~hit & (d <= 8)), ("bank shot, no clash", by("disc after a bounce") & ~hit), ("plain slash", by("slash") & ~hit)]
    free, res = np.ones(n, bool), []
    for k, m in rules: res.append((k, m & free)); free &= ~m
    return res, free


def chain(X, i, E, back=SOON): return " ".join(k for _, k in sorted((t, k) for k, v in E.items() for t in np.flatnonzero(v[i]) if t >= X.shape[1] - back))


def main():
    d = np.load(sys.argv[1]); X, bot = d["X"], d["name"]; cause = d["cause"] if "cause" in d else None; R, free = name_setups(X, cause); kind = facts(X)[0]
    if cause is not None: print("game's cause against the rule from positions:", sorted(Counter(zip(cause.tolist(), [KINDS[k] for k in kind])).items(), key=lambda x: -x[1]))
    for k, m in [*R, ("UNNAMED", free)]:
        c = sorted(((m & (bot == b)).sum() / (bot == b).sum(), b) for b in np.unique(bot) if (bot == b).sum() >= 40)[::-1][:3]; print(f"{m.mean():6.1%} {m.sum():5d}  {k:36s} most in: " + ", ".join(f"{b} {p:.0%}" for p, b in c))
    E = events(X); print("unnamed, commonest chains (capitals: the killer):"); [print(f"{v:5d}  {c or '(nothing)'} => {k}") for (c, k), v in Counter((chain(X, i, E), KINDS[kind[i]]) for i in np.flatnonzero(free)).most_common(14)]


if __name__ == "__main__":
    main()
