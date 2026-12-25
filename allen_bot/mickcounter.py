# Screen counters for MickBot after its own parry. counter.py PROCS ROUNDS OPP variants...   (measurement only)
import os, sys, numpy as np
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from allen_bot import field_eval as F
from allen_bot.mickbot import MickBot, _n, DASH_CD, DASH_LOCK, B_VEL, PLAYER_R, DISC_R, LETHAL
FIELD = os.environ.get("FLD", "C:/Users/Allen/src/bfu-release/submissions")
_T = np.arange(1, 25) / 60
class C(MickBot):
    mode = "base"
    def reset(self, *a, **k):
        super().reset(*a, **k); self.e_was = True; self.e_got = -9.; self.fired = 0
    def act(self, obs):
        if "blind" in self.mode:   # this enemy never slashes: treat it as unarmed, so no standing off
            obs = np.array(obs, np.float32).reshape(-1); real = obs[22]; obs[22] = 0.
        a = super().act(obs)
        if self.mode == "base" or self.mode == "blind": return a
        if "hold" in self.mode:      # after a clash of two slashes: no new slash for a while unless a disc is coming
            q = np.asarray(obs, np.float32).reshape(-1); now = q[11] > .5
            if now and not getattr(self, "_ps", False) and self.t - self.my_slash_t < .6: self.clash_t = self.t; self.ncl = getattr(self, "ncl", 0) + 1
            self._ps = now
            if self.t < .05: self.clash_t = -9.
            if self.t - getattr(self, "clash_t", -9.) < 2.0 and a[4] > .5:
                inc = False
                for k in range(12):
                    D = q[95 + 12 * k:107 + 12 * k]
                    if D[6] < .5 or D[7] > .5 or D[10] > .5: continue
                    p, v = D[:2] * self.size, D[2:4] * B_VEL
                    if np.linalg.norm(v) >= LETHAL and np.linalg.norm(p[None] + v[None] * _T[:, None], axis=1).min() < 1.6: inc = True
                if not inc:
                    a = np.array(a, np.float32); a[4] = 0.; self.fired += 1
            if self.mode == "hold": return a
        o = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1)); t = self.t
        E = o[15:31]
        if E[4] < .5: return a
        rel = E[:2] * self.size; arm = (real if "blind" in self.mode else E[7]) > .5
        if arm and not self.e_was: self.e_got = t
        self.e_was = arm
        cool = self.my_ready - t                    # slash not back yet
        dash_ok = DASH_CD - (t - self.my_dash_t) <= 0 and o[9] < .5 and o[10] < .5
        if a[3] > .5 and ("saveall" in self.mode or ("savearm" in self.mode and arm) or ("savepar" in self.mode and cool > 0)):
            a = np.array(a, np.float32); a[3] = 0.   # keep the dash for its next throw
            self.saved = getattr(self, "saved", 0) + 1
        self.dbg = ("dash_spent" if not dash_ok else "slash_ready" if cool <= 0 else "both_free_to_dash")
        if "first" in self.mode and dash_ok: cool = 1.0
        if not dash_ok or cool <= 0: return a
        hit = None
        for k in range(12):                         # a live enemy disc that will reach us
            D = o[95 + 12 * k:107 + 12 * k]
            if D[6] < .5 or D[7] > .5 or D[10] > .5: continue
            p, v = D[:2] * self.size, D[2:4] * B_VEL
            if np.linalg.norm(v) < LETHAL: continue
            ds = np.linalg.norm(p[None] + v[None] * _T[:, None], axis=1); n = np.nonzero(ds < PLAYER_R + DISC_R + .45)[0]
            if n.size and (hit is None or _T[n[0]] < hit[0]): hit = (_T[n[0]], v)
        go = None
        if "react" in self.mode and hit is not None and cool > hit[0] - .02: go = hit[1]
        if "pre" in self.mode and arm and t - self.e_got < .15 and np.linalg.norm(rel) < 14: go = -rel
        if "rush" in self.mode and not arm and np.linalg.norm(rel) < 7 and hit is None and self._safe_dash(o, _n(rel)):
            return self._d(_n(rel))
        if go is None: return a
        u = _n(np.asarray(go, np.float32)); side = [np.array([-u[1], u[0]], np.float32), np.array([u[1], -u[0]], np.float32)]
        side.sort(key=lambda q: -float(np.dot(q, self.center * 0 - o[:2])))   # towards the middle first
        for q in side:
            if self._safe_dash(o, q): return self._d(q)
        return a
    def _d(self, q):
        self.fired += 1; return np.array([q[0], q[1], 0, 1, 0], np.float32)
V = {"base": ({}, "base"), "emerg": (dict(emergency_dash=True), "base"), "react": ({}, "react"), "pre": ({}, "pre"), "pre+react": ({}, "pre react"), "rush": ({}, "rush"), "first": ({}, "first react"), "blind": ({}, "blind"), "blind+react": ({}, "blind react"), "blind+first": ({}, "blind first react"), "blind+rush": ({}, "blind rush react"), "saveall": ({}, "saveall react"), "savearm": ({}, "savearm react"), "savepar": ({}, "savepar react"), "blind+saveall": ({}, "blind saveall react"), "blind+savearm": ({}, "blind savearm react"), "blind+savepar": ({}, "blind savepar react"), "hold": ({}, "hold"), "hold+react": ({}, "hold react"), "dbg": ({}, "zzz"), "rush+react": ({}, "rush react")}
def go(a):
    v, opp, k, seed = a
    from tournament.backends import SimBackend
    be = F._C.setdefault("be", None) or SimBackend(record_replays=False); F._C["be"] = be
    ar = F.EVENT_DUEL_MAPS[(k // 2) % 6]; s = k % 2
    if ("o", opp) not in F._C: F._C[("o", opp)] = F._make(opp, seed + 101, True)
    if ("m", v) not in F._C: F._C[("m", v)] = C(seed=seed, **V[v][0]); F._C[("m", v)].mode = V[v][1]
    A, B = F._C[("m", v)], F._C[("o", opp)]
    if be._env is None: be.play_round([A, B], ar, 1)
    env = be._env; ev = []; last = ["-"]
    if not hasattr(env, "_snap0"): env._snap0 = env.get_snapshot
    def snap():
        x = env._snap0(); E = x.get("events", []); ev.extend(E)
        if any(e["type"] == "throw" and e.get("killer_id") == 1 - s for e in E): last[:] = [getattr(A, "dbg", "?")]
        return x
    env.get_snapshot = snap
    r = be.play_round([A, B] if s == 0 else [B, A], ar, seed)
    c = next((str(e.get("cause")) for e in ev if e["type"] == "kill" and e.get("victim_id") == s), None)
    return v, r.winner_seat == s, r.winner_seat is None, c, A.fired, r.ticks / 60, last[0] if c == "boomerang" else None
if __name__ == "__main__":
    from tournament.submissions import find_submissions
    O = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(FIELD))[0] if e["owner"] != "allen"}
    O["Juker"] = "juker"; opp = sys.argv[3]; n = int(sys.argv[2]); G = {}
    J = [(v, O[opp], k, int(os.environ.get("SEED0", 9000)) + 7 * k) for k in range(n) for v in sys.argv[4:]]
    with get_context("spawn").Pool(int(sys.argv[1])) as P:
        for r in P.imap(go, J, chunksize=4): G.setdefault(r[0], []).append(r[1:])
    for v, R in G.items():
        print(f"{opp:12s} {v:11s} win {np.mean([r[0] for r in R]):.2f} draw {np.mean([r[1] for r in R]):.2f} n{len(R)} {np.mean([r[4] for r in R]):4.1f}s extra dashes {np.mean([r[3] for r in R]):.1f} deaths {dict(Counter(r[2] for r in R if r[2]).most_common(4))} | at the lethal throw {dict(Counter(r[5] for r in R if r[5]).most_common())}", flush=True)
