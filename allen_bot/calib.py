import sys, json, numpy as np
from multiprocessing import Pool
def run(seed):
    import mick_eval as M
    from allen_bot import mickbot
    orig = mickbot.MickBot.act
    rec = []
    def act(self, obs):
        a = orig(self, obs)
        if a[4] > 0.5 and self.why in ("2. KILL SLASH", "2a. COMBO SLASH", "1c. SLASH VS DASH", "1b. COUNTER") and not self.prev_slashing:
            o = np.asarray(obs); E = o[15:95].reshape(5, 16)
            k = int(np.argmin([np.linalg.norm(E[i, 0:2] * self.size) if E[i, 4] > .5 else 99 for i in range(5)]))
            rel = E[k, 0:2] * self.size; vel = E[k, 2:4] * 33.0277
            away = float(np.dot(vel, rel / max(np.linalg.norm(rel), 1e-6)))
            pid = int(E[k, 15])
            rec.append(dict(me=int(round(float(o[14]))), t=self.t, why=self.why, d=float(np.linalg.norm(rel)), away=away,
                            eda=max(0.0, 0.75 - (self.t - self.e_dash_t.get(pid, -9))), esl=max(0.0, self.e_ready.get(pid, -9) - self.t),
                            flags="".join(c for c, f in zip("ACDSs", (E[k, 7], E[k, 8], E[k, 10], E[k, 11], E[k, 12])) if f > .5)))
        return a
    mickbot.MickBot.act = act
    import bfu_sim.env as BE
    _os = BE.BoomerangFuEnv.step; kills = []
    st = {"t": 0}
    def step(self, a):
        r = _os(self, a); st["t"] += 1
        for ev in self.get_snapshot().get("events", []):
            if ev.get("type") == "kill": kills.append((st["t"] / 60.0, ev.get("killer_id"), ev.get("victim_id")))
        return r
    BE.BoomerangFuEnv.step = step
    res = M.play(("duel", sys.argv[1], seed))
    out = []
    for r in rec:
        hit = any(0 <= kt - r["t"] < 0.4 and k == r["me"] and v != r["me"] for kt, k, v in kills)
        died = any(0 <= kt - r["t"] < 1.0 and v == r["me"] for kt, k, v in kills)
        out.append(dict(r, hit=hit, died=died))
    return out
if __name__ == "__main__":
    with Pool(5) as p:
        R = sum(p.map(run, range(2000, 2000 + int(sys.argv[2]))), [])
    import collections
    print("N swings", len(R))
    for why in sorted(set(r["why"] for r in R)):
        S = [r for r in R if r["why"] == why]
        print(why, len(S), "hit %.2f died<1s %.2f" % (np.mean([r["hit"] for r in S]), np.mean([r["died"] for r in S])))
    for lo, hi in ((0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.6), (3.6, 9)):
        S = [r for r in R if lo <= r["d"] < hi]
        if S:
            print("died %.2f" % np.mean([r["died"] for r in S]), "d %.1f-%.1f n %3d hit %.2f | eDash-ready %.2f (n %d) eDash-cd %.2f (n %d) | away>2 %.2f" % (lo, hi, len(S), np.mean([r["hit"] for r in S]),
                  np.mean([r["hit"] for r in S if r["eda"] <= 0] or [np.nan]), sum(r["eda"] <= 0 for r in S),
                  np.mean([r["hit"] for r in S if r["eda"] > 0] or [np.nan]), sum(r["eda"] > 0 for r in S),
                  np.mean([r["hit"] for r in S if r["away"] > 2] or [np.nan])))
    for f in sorted(set(r["flags"] for r in R)):
        S = [r for r in R if r["flags"] == f]
        if len(S) >= 5: print("flags", f, len(S), "hit %.2f died %.2f" % (np.mean([r["hit"] for r in S]), np.mean([r["died"] for r in S])))
    K = [r for r in R if r["why"] == "2. KILL SLASH"]
    for name, f in (("unarmed", lambda r: "A" not in r["flags"]), ("charging", lambda r: "C" in r["flags"]),
                    ("stunned", lambda r: "s" in r["flags"]), ("their slash cd>0.15", lambda r: r["esl"] > 0.15),
                    ("slashing now", lambda r: "S" in r["flags"]), ("d<2.0", lambda r: r["d"] < 2.0), ("away>2", lambda r: r["away"] > 2)):
        S2 = [r for r in K if f(r)]
        if S2: print("KILL|", name, len(S2), "hit %.2f died %.2f" % (np.mean([r["hit"] for r in S2]), np.mean([r["died"] for r in S2])))
