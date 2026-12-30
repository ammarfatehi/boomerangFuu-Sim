"""D199 (Allen: "replaying at critical losing moments like 4s before losing/dying"): can a lost round still be won from 1, 2, 3, 4 s before its end?
  python -m allen_bot.lossback run OUT.json NET.pt OPP SEED SECONDS      python -m allen_bot.lossback show OUT.json...
Whole rounds of the net against OPP. Twice a second the whole process is copied (os.fork: simulator, both bots, memories) and the copy waits. When a round is lost,
the copies from 1, 2, 3 and 4 s before play it on, REP times as the net plays and REP times with its choices made more random (TEMP) until the moment it was lost at.
As it plays = how much of the loss was bad luck; more random = whether trying other things finds a way out. Needs BFU_SERIAL=1."""
import json
import os
import sys
import time

import numpy as np

LAGS, EVERY, REP, TEMP, LONG = (30, 60, 90, 120), 15, 5, 2.0, 240  # decisions, 30 a second


def run(out, net, opp, seed, secs, N=12):
    import torch
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed, flip=0); go = Runner(p, N); start, rows, wait, rounds, lost, t, stop = np.zeros(N, int), [], [], 0, 0, 0, time.time() + secs

    def step(temp=1.0):
        with torch.no_grad(): L = go.logits(torch.from_numpy(np.array(env.learner_obs())))
        a = np.stack([torch.multinomial(torch.softmax(x / temp, -1), 1)[:, 0].numpy() for x in L], -1); env.step(a); go.reset(env.ended); return env.pop_infos()

    def replay(e, hot, temp, s):
        torch.manual_seed(s)
        for k in range(LONG):
            for q in step(temp if k < hot else 1.0):
                if q["env"] == e: return .5 if q["draw"] else float(q["win"] > 0)
        return .5

    def forked(fs):
        """each f in a copy of this process, all at once -> their answers"""
        kids = []
        for f in fs:
            r, w = os.pipe(); pid = os.fork()
            if not pid:
                try: os.write(w, json.dumps(f()).encode())
                finally: os._exit(0)
            os.close(w); kids.append((r, pid))
        got = []
        for r, pid in kids:
            b = b""
            while x := os.read(r, 65536): b += x
            os.close(r); os.waitpid(pid, 0); got.append(json.loads(b))
        return got

    def freeze():
        r, w = os.pipe(); r2, w2 = os.pipe(); pid = os.fork()
        if pid: os.close(r); os.close(w2); return t, w, r2, pid
        try:
            while (job := json.loads(os.read(r, 4096)))[0] >= 0:
                e, hot = job; x = [forked([lambda s=s, T=T: replay(e, hot, T, int(1000 * T) + s) for s in range(REP)]) for T in (1.0, TEMP)]
                os.write(w2, json.dumps(x).encode().ljust(1024))
        finally: os._exit(0)

    def drop(c):
        os.write(c[1], b"[-1, 0]"); os.close(c[1]); os.close(c[2]); os.waitpid(c[3], 0)

    while time.time() < stop:
        if t % EVERY == 0:
            wait.append(freeze())
            if len(wait) > max(LAGS) // EVERY + 2: drop(wait.pop(0))
        info = step(); t += 1
        for q in info:
            rounds += 1; e = q["env"]
            if not q["draw"] and not q["win"] > 0:
                lost += 1; row = {}
                for lag in LAGS:
                    c = min(wait, key=lambda c: abs(t - c[0] - lag))
                    if abs(t - c[0] - lag) <= EVERY // 2 + 1 and c[0] > start[e] + 40:  # the round was already on (countdown 1.2 s)
                        os.write(c[1], json.dumps([int(e), int(t - c[0])]).encode()); row[lag] = json.loads(os.read(c[2], 1024))
                if row: rows.append(row)
            start[e] = t
    for c in wait: drop(c)
    json.dump(dict(opp=opp, rounds=rounds, lost=lost, rows=rows), open(out, "w")); print(f"{opp[-24:]}: {rounds} rounds, {lost} lost, {len(rows)} played again")


def show(files):
    D = [json.load(open(f)) for f in files]; print("losses played again:", ", ".join(f"{d['opp'].split('/')[-2] if '/' in d['opp'] else d['opp']} {len(d['rows'])} of {d['lost']} in {d['rounds']}" for d in D)); R = [r for d in D for r in d["rows"]]
    for lag in LAGS:
        x = np.array([r[str(lag)] for r in R if str(lag) in r])  # (losses, 2, REP)
        if not len(x): continue
        m = x.mean(-1); d = m[:, 1] - m[:, 0]; ne = m[:, 0] == 0
        print(f"  {lag / 30:.0f} s before (n={len(x)}): as it plays wins {m[:, 0].mean():.2f} +- {1.96 * m[:, 0].std() / len(x) ** .5:.2f}, more random {m[:, 1].mean():.2f} (difference {d.mean():+.2f} +- {1.96 * d.std() / len(x) ** .5:.2f}); never won as it plays {ne.mean():.0%}, of these more random wins {m[ne, 1].mean() if ne.any() else 0:.2f}")


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), float(a[5]))
