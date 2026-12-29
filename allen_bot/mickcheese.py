# Screen cheese strategies: MickBot with one odd habit each.  mickcheese.py PROCS ROUNDS OPP[,OPP] variants...  (measurement only)
# env SEED0, FLD, ALLEN_SD (sudden death starts at this many seconds: the endgame alone). A variant can also be a net: x.npz (sampled) or x.npz@g (greedy). A habit only replaces Mick's neutral moves; his parries, kills and dodges stay.
import os, sys, numpy as np
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from allen_bot import field_eval as F
from allen_bot.mickbot import MickBot, _n, DISC_R, DASH_LOCK, P_VEL, RAY_DIRS, PLAYER_R
FIELD = os.environ.get("FLD", "C:/Users/Allen/src/bfu-release/submissions")
NEUTRAL = {"5. ENGAGE", "5. MOVE", "5. STANDOFF", "5. OUT OF DASH RANGE", "5. PORTAL", "5. OFF THE EDGE", "5. PUNISH"}
class X(MickBot):
    mode = "base"
    def reset(self, *a, **k):
        super().reset(*a, **k); self.fired = 0; self.ph = 0; self.pend = None; self.ex = np.zeros(2, np.float32); self.sgn = 1.; self.n = 0; self.last_thr = -9.
    def act(self, obs):
        m = self.mode; o = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1))
        if self.ph:                                  # let go of the throw button: this throws
            self.ph -= 1
            super().act(obs)
            hold = 1. if self.ph else 0.
            if not self.ph: self.last_thr = self.t
            self.last_stick = self.aim.copy()
            return np.array([*self.aim, hold, 0, 0], np.float32)
        a = np.array(super().act(obs), np.float32); self.n += 1
        if m == "aimdash":                           # D145: a dash leaves along the stick of the tick before, so point first, dash on the next tick
            if self.pend is not None: a, self.pend = np.array([*self.pend, 0, 1, 0], np.float32), None
            elif a[3] > .5 and float(_n(self.ex) @ _n(a[:2])) < .97: self.pend = a[:2].copy(); a[3] = a[4] = 0.; self.fired += 1
            self.ex = a[:2].copy(); return a
        if m == "base" or o[19] < .5: return a
        w = self.why; rel = o[15:17] * self.size; d = float(np.linalg.norm(rel)); u = _n(rel); vel = o[17:19] * P_VEL
        me = self.center + o[:2] * self.size * .5; armed = o[6] > .5; perp = np.array([-u[1], u[0]], np.float32)
        busy = o[9] > .5 or o[10] > .5 or o[11] > .5
        dash_ok = not busy and self.t - self.my_dash_t > .76
        neutral = w in NEUTRAL; los = d < 14 and self._clear(me, me + rel, DISC_R)
        e_arm = o[22] > .5; pid = int(round(o[30])); e_sl = self.e_ready.get(pid, -9.) - self.t; e_da = DASH_LOCK - (self.t - self.e_dash_t.get(pid, -9.))
        def go(s, dash=0.):
            self.fired += 1; s = np.asarray(s, np.float32)
            if np.linalg.norm(s) > 1e-6: self.last_stick = s.copy()
            return np.array([s[0], s[1], 0, dash, 0], np.float32)
        def throw(hold=1):
            f = d / 25.6 + .05; self.aim = _n(rel + vel * min(f, .3)); self.ph = hold; self.fired += 1; self.last_stick = self.aim.copy()
            return np.array([*self.aim, 1, 0, 0], np.float32)
        can_throw = armed and not busy and los and w not in ("1. PARRY / DODGE", "2. KILL SLASH", "2a. COMBO SLASH", "2s. SLAM SLASH") and a[4] < .5 and not w.startswith(("J. EV", "J. RE", "1")) and self.my_ready <= self.t
        if m.startswith("thr"):                      # throw: all = any time in range, open = its slash or dash is spent, far, vol = full power
            R = 8. if "far" not in m else 13.
            ok = e_sl > d / 25.6 + .05 or not e_arm or o[27] > .5 if "slash" in m else (e_da > d / 25.6 or e_sl > .1 or not e_arm or o[27] > .5) if "open" in m else True
            if can_throw and 2.4 < d < R and ok: return throw(20 if "vol" in m else 1)
        if m == "slam" and dash_ok and armed and 1.6 < d < 5.5 and neutral and self.my_ready - self.t < .25 and self._clear(me, me + rel, PLAYER_R) and self._safe_dash(o, u, length=d + 1.5, wall_min=0.):
            self.slam_until, self.slam_pid = self.t + d / 33 + .42, pid; return go(_n(rel + vel * d / 33), 1.)
        lo, hi = o[271:273] * self.size / 2, o[273:275] * self.size / 2; shrunk = o[275] > .5 or float(np.min((hi - lo) / self.size)) < .97
        if m.startswith("run") and not shrunk and neutral and d < 14: return go(self._repel(o, -u))
        if ("box" in m) and shrunk:                  # sudden death: hold the middle of the box; dash into them (stuns, shoves), then slash
            pos = o[:2] * self.size / 2; inside = bool(np.all(pos > lo + .5) and np.all(pos < hi - .5)); small = float((hi - lo).max()) < 9
            if inside and dash_ok and armed and 1.4 < d < 5.5 and (neutral or w == "1c. SIDESTEP") and self.my_ready - self.t < .25 and self._clear(me, me + rel, PLAYER_R) and self._safe_dash(o, u, length=d + 1.5, wall_min=0.):
                if "soft" not in m or not e_arm or e_da > .1 or e_sl > .1:
                    self.slam_until, self.slam_pid = self.t + d / 33 + .42, pid; return go(_n(rel + vel * d / 33), 1.)
            if neutral and small and inside and d > 3.6:
                c = (lo + hi) / 2 - pos
                return go(_n(c) if np.linalg.norm(c) > .4 else u * .1)
        if m.startswith(("run", "box")): return a
        if not neutral: return a
        if m == "still": return go([0, 0])
        if m == "wiggle": return go(a[:2] if self.n % 4 < 2 else -a[:2] * .6)
        if m == "spin": c = self.n * .8; return go([np.cos(c), np.sin(c)])
        if m.startswith("orbit") and los:
            r = float(m[5:])
            if self.n % 70 == 0 or not (o[239 + 2 * int(np.argmax(RAY_DIRS @ (perp * self.sgn)))] * np.hypot(*self.size) > 1.6): self.sgn = -self.sgn if self.n % 5 == 0 else self.sgn
            return go(self._repel(o, _n(perp * self.sgn + u * np.clip((d - r) * .7, -1, 1))))
        if m.startswith("kite") and d < float(m[4:]) and o[275] < .5: return go(self._repel(o, -u))
        if m == "dashspam" and dash_ok and d < 12:
            for s in ((perp * self.sgn), (-perp * self.sgn), -u):
                if self._safe_dash(o, s): self.sgn = -self.sgn; return go(s, 1.)
        if m == "dashin" and dash_ok and los and 6 < d < 12 and self._safe_dash(o, u): return go(u, 1.)
        if m == "hide" and los and e_arm and d > 3.6:          # step out of its line of sight, jump it when it comes round the corner
            best, bs = None, -9.
            for q in RAY_DIRS:
                k = int(np.argmax(RAY_DIRS @ q)); room = min(o[239 + 2 * k], o[240 + 2 * k]) * np.hypot(*self.size) - .6
                for L in (1.5, 3., 5.):
                    if L < room and not self._clear(me + q * L, me + rel, DISC_R):
                        s = -L + .5 * float(q @ -u)
                        if s > bs: best, bs = q, s
            if best is not None: return go(best)
        if m == "hide" and not los and d < 9: return go([0, 0])
        return a
from allen_bot.juker import Juker
class XJ(X, Juker):          # the same habits on top of Juker instead of Mick
    pass
NEUTRAL |= {"J. BAIT", "J. HOLD"}
def make(v, seed):           # "juker" | "mode" | "J:mode" | "J:bandN[:mode]"
    if v == "juker": return F._make("juker", seed, True)
    if "@r" in v:  # D183: NET.npz@rRATER.npz:32
        from allen_bot.raterbot import advise
        net, r = v.split("@r"); f, b = r.rsplit(":", 1); return advise(F._make(net, seed, False), f, float(b))
    if ".npz" in v: return F._make(v.split("@")[0], seed, v.endswith("@g"))
    p = v.split(":")
    if p[0] != "J": b = X(seed=seed); b.mode = v; return b
    b = XJ(seed=seed); b.mode = "base"
    for q in p[1:]:
        if q.startswith("band"): b.band = float(q[4:])
        else: b.mode = q
    return b
def go(a):
    v, name, opp, k, seed = a
    from tournament.backends import SimBackend
    be = F._C.setdefault("be", None) or SimBackend(record_replays=False); F._C["be"] = be
    F.sd_backend(be)
    ar = F.EVENT_DUEL_MAPS[(k // 2) % 6]; s = k % 2
    if ("o", opp) not in F._C: F._C[("o", opp)] = F._make(opp, seed + 101, True)
    if ("m", v) not in F._C:
        from allen_bot.fastpath import whole_process; whole_process()  # same games, less time
        F._C[("m", v)] = make(v, seed)
    A, B = F._C[("m", v)], F._C[("o", opp)]; A.seed = seed
    if be._env is None: be.play_round([A, B], ar, 1)
    env = be._env; ev = []
    if not hasattr(env, "_snap0"): env._snap0 = env.get_snapshot
    def snap():
        x = env._snap0(); ev.extend(x.get("events", [])); return x
    env.get_snapshot = snap
    r = be.play_round([A, B] if s == 0 else [B, A], ar, seed)
    K = [e for e in ev if e["type"] == "kill"]; f = lambda i: next((str(e.get("cause")) for e in K if e.get("victim_id") == i), None)
    return v, name, r.winner_seat == s, r.winner_seat is None, f(s), f(1 - s), getattr(A, "fired", 0), r.ticks / 60, ar
if __name__ == "__main__":
    import json
    from tournament.submissions import find_submissions
    O = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(FIELD))[0] if e["owner"] != "allen"}
    O["Juker"] = "juker"; O["Mick"] = "mick"; opps = list(O) if sys.argv[3] == "all" else [next(n for n in O if x.lower() in n.lower()) for x in sys.argv[3].split(",")]
    n = int(sys.argv[2]); G = {}; s0 = int(os.environ.get("SEED0", 51000))
    J = [(v, x, O[x], k, s0 + 7 * k) for k in range(n) for x in opps for v in sys.argv[4:]]
    from allen_bot.quickexam import available, exam  # the same rounds, side by side: a quarter of the time
    if available() and all(v.split("@")[0].endswith(".npz") and "@r" not in v and "+" not in v for v in sys.argv[4:]) and os.environ.get("ALLEN_OLD_EXAM") != "1":
        for (v, x, k, _), w, why, t in exam({**{v: ("net", v.split("@")[0], v.endswith("@g")) for v in sys.argv[4:]}, **{x: ("bot", O[x]) for x in opps}}, [(j[0], j[1], j[3], j[4]) for j in J], int(sys.argv[1]), 8):
            s = k % 2; G.setdefault((v, x), []).append((w == s, w is None, why[s], why[1 - s], 0, t / 60, F.EVENT_DUEL_MAPS[(k // 2) % 6]))
    else:
        with get_context("spawn").Pool(int(sys.argv[1])) as P:
            for r in P.imap_unordered(go, J, chunksize=4): G.setdefault(r[:2], []).append(r[2:])
    for v in sys.argv[4:]:
        L = []
        for x in opps:
            R = G[(v, x)]; w = np.mean([r[0] for r in R]); L.append(w)
            maps = {m[:4]: round(float(np.mean([r[0] for r in R if r[6] == m])), 2) for m in F.EVENT_DUEL_MAPS if any(r[6] == m for r in R)}
            L45 = [r for r in R if r[5] > 45]; print(f"{v[-16:]:16s} {x[:12]:12s} win {w:.2f} draw {np.mean([r[1] for r in R]):.2f} n{len(R)} {np.mean([r[5] for r in R]):5.1f}s fired {np.mean([r[4] for r in R]):6.1f} to45 {len(L45) / len(R):.2f} winthen {np.mean([r[0] for r in L45]) if L45 else 0:.2f} died {dict(Counter(r[2] for r in R if r[2]))} killed {dict(Counter(r[3] for r in R if r[3]))} {maps}", flush=True)
        print(f"{v[-16:]:16s} MEAN {np.mean(L):.3f}", flush=True)
