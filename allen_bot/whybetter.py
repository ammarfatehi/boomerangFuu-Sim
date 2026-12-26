# D155: where does the strength of the three tournament bots come from? Their submitted bots with parts switched off, against our nets.  whybetter.py PROCS ROUNDS VARIANT,.. OPP,..
# VARIANT = owner[:part[+part]] or a net .npz. Parts are swapped only while that bot thinks, so the other bot in the match is never touched. (measurement only, nothing is copied)
import os, sys, numpy as np
from collections import defaultdict
from multiprocessing import get_context
from allen_bot import field_eval as F
FIELD = os.path.expanduser(os.environ.get("FLD", "~/bfu-field"))
SPEC = {"ian": "ian/ian_bot/agent.py:Bot", "chiraag": "chiraag/chiraag_bot/entry.py:Entry", "ammar": "ammar/ammar_bot/agent.py:AmmarBot"}
nop = lambda *a, **k: None
IAN = dict(score={"_53": nop, "_7": nop}, map={"_6e": nop, "_5d": nop}, swap={"_6f": lambda a, b, m: m, "_179": lambda a, b, c, m, e: m, "_165": lambda a, b, m, c: m, "_15e": nop}, last={"_17c": nop})
IAN["bare"] = {k: v for d in list(IAN.values()) for k, v in d.items()}
class Cut:
    def __init__(self, bot, owner, parts):
        self.b, self.owner, self.parts, self.sw = bot, owner, parts, {}
        self.obs_version = bot.obs_version
        if owner == "ian":
            g = type(bot).act.__globals__; self.g = g
            for p in parts:
                if p in IAN: assert all(k in g for k in IAN[p]); self.sw.update(IAN[p])
            if "_5d" in self.sw: real = g["_5d"]; self.sw["_5d"] = lambda a, o, e, z, t: real(a, o, e, z.copy(), t)  # it also works out things others need: only its change of the scores is dropped
        if owner == "ammar":
            if "noguard" in parts: bot.water_guard_enabled = bot.nav_guard_enabled = bot.combat_guard_enabled = False
            if "nocombat" in parts: bot.combat_guard_enabled = False
            if "onenet" in parts: bot._specialists = {}
        self.calls = 0
    def __getattr__(self, k):
        if k == "observe_map" and not hasattr(self.b, k): raise AttributeError(k)
        return getattr(self.b, k)
    def reset(self, seed=None): self.b.reset(seed)
    def on_round_start(self, m):
        self.b.on_round_start(m)
        if self.owner == "ian" and "nonav" in self.parts: self.b._m2d = None
        if self.owner == "chiraag" and "noroute" in self.parts: self.b.route = None
    def act(self, o):
        b = self.b
        if "nomem" in self.parts:
            if self.owner == "ian": b._m12 = np.zeros_like(b._m12)
            elif self.owner == "ammar": b._h = np.zeros_like(b._h)
            else: b.duel.memory.fill(0)
        if self.owner == "chiraag" and "script" in self.parts: b.policy = None; b.waiting_for_players = False
        if not self.sw: return b.act(o)
        old = {k: self.g[k] for k in self.sw}; self.g.update(self.sw)
        try: return b.act(o)
        finally: self.g.update(old)
def make(v, seed, me):
    if v == "mick":
        from allen_bot.mickbot import MickBot
        return MickBot(seed=seed)
    if v.endswith(".npz"): return F._make(v, seed, False)
    o, _, p = v.partition(":")
    return Cut(F._make(f"{FIELD}/{o}|{FIELD}/{SPEC[o]}", seed, True), o, p.split("+") if p else [])
def go(a):
    v, opp, k = a; seed = 35000000 + 7 * k
    from tournament.backends import SimBackend
    be = F._C.setdefault("be", None) or SimBackend(record_replays=False); F._C["be"] = be; F.sd_backend(be)
    for key, s in ((("m", v), seed), (("o", opp), seed + 101)):
        if key not in F._C: F._C[key] = make(key[1], s, key[0] == "m")
    A, B = F._C[("m", v)], F._C[("o", opp)]
    for q, s in ((A, seed), (B, seed + 101)):
        if not isinstance(q, Cut): q.seed = s
    s = k % 2; r = be.play_round([A, B] if s == 0 else [B, A], F.EVENT_DUEL_MAPS[(k // 2) % 6], seed)
    return v, opp, float(r.winner_seat == s), float(r.winner_seat is None)
if __name__ == "__main__":
    V, O = sys.argv[3].split(","), sys.argv[4].split(","); n = int(sys.argv[2]); G = defaultdict(list)
    J = [(v, o, k) for k in range(n) for v in V for o in O if v != o]
    with get_context("spawn").Pool(int(sys.argv[1])) as P:
        for v, o, w, d in P.imap_unordered(go, J, chunksize=4): G[v, o].append(w)
    print(" " * 26 + " ".join(f"{os.path.basename(o)[:9]:>9s}" for o in O) + "   mean")
    for v in V:
        R = [np.mean(G[v, o]) if G[v, o] else np.nan for o in O]; print(f"{os.path.basename(v)[:26]:26s}" + " ".join(f"{x:9.2f}" for x in R) + f"   {np.nanmean(R):.3f}", flush=True)
