"""D196 (Allen: "a feature that says that it's extremely safe to throw against the unarmed targeted enemy"): what makes a throw at an enemy without a disc a kill?
  python -m allen_bot.throwwhen run OUT.npz NET.pt OPP SEED SECONDS      python -m allen_bot.throwwhen show OUT.npz...
Whole rounds. In 1 of 2 decisions (1 of 40 beyond 4.5) in which we are armed and he is not (open line, not dashing, 1.5 to 8 away) we tap a throw straight at him, whatever the net wants. Kept: what the bot sees then, and whether
he is dead within .7 s, and whether we are dead within 1.5 s."""
import sys
import time

import numpy as np

COLS = ("distance", "speed away from us", "speed sideways", "seconds until he can dash", "stunned", "slashing", "he faces us", "his slash not ready", "our speed")


def run(out, net, opp, seed, secs, N=32):
    import torch
    from allen_bot.aimbot import P_VEL
    from allen_bot.aimuse import fell
    from allen_bot.lstm import Runner
    from allen_bot.menu import KIND, THROW
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N); rng = np.random.default_rng(seed); th = int(np.nonzero(KIND == THROW)[0][0]); X, Y, D, left, stop = [], [], [], [], time.time() + secs; t = rounds = 0; gone = np.zeros(N, bool)
    with torch.no_grad():
        while time.time() < stop:
            t += 1; o = np.nan_to_num(env.obs[:, 0].copy()); wh = env.arena_wh[env.get_arena_indices()]; e = o[:, 14:16] * wh; far = np.maximum(np.hypot(*e.T), 1e-3); u = e / far[:, None]; w = np.stack([-u[:, 1], u[:, 0]], 1); E_ = o[:, 14:]
            L = go.logits(torch.from_numpy(np.array(env.learner_obs()))); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)
            m = env.alive[:, 0].astype(bool) & (o[:, 6] > .5) & (E_[:, 7] < .5) & (E_[:, 10] < .5) & (E_[:, 13] < .5) & (E_[:, 4] > .5) & (L[0].numpy()[:, th] > -1e6) & (far > 1.5) & (far < 8) & (rng.random(N) < np.where(far < 4.5, .5, 1 / 40))
            if m.any():
                r = np.flatnonzero(m); me = env.arena_centers[env.get_arena_indices()][r] + o[r, :2] * wh[r] * .5
                m[r[env.live.cast(r, *(x.astype(np.float32) for x in (me[:, 0], me[:, 1], u[r, 0], u[r, 1], far[r] - .5)), .35)[0]]] = False
            pid = np.clip(np.rint(E_[:, 14]).astype(int), 0, 5); v = E_[:, 2:4] * P_VEL
            for j in np.flatnonzero(m):
                a[j, 0] = th; left.append((j, t, len(X))); Y.append(0); D.append(0)
                X.append([far[j], v[j] @ u[j], abs(v[j] @ w[j]), env.fe.opp_dash_cd[j, pid[j]] * .55, E_[j, 12], E_[j, 11], -(E_[j, 5:7] @ u[j]), env.fe.opp_slash_cd[j, pid[j]], np.hypot(*(o[j, 2:4] * P_VEL))])
            env.step(a); go.reset(env.ended); left = [q for q in left if t - q[1] <= 45]
            infos = env.pop_infos(); d = fell(env, infos, gone)
            for j, t0, k in left:
                if d[j] and t - t0 <= 21: Y[k] = 1
            for x in infos:
                rounds += 1
                for j, t0, k in [q for q in left if q[0] == x["env"]]:
                    if x["draw"]: continue
                    if x["win"] <= 0: D[k] = 1
                left = [q for q in left if q[0] != x["env"]]
    np.savez(out, X=np.array(X, np.float32), Y=np.array(Y), D=np.array(D)); print(opp[-20:], rounds, "rounds", len(X), "throws, kill %.2f, we are dead soon %.2f" % (np.mean(Y), np.mean(D)))


def show(files):
    for f in files:
        d = np.load(f); X, Y, D = d["X"], d["Y"], d["D"]; x, cd, st = X[:, 0], X[:, 3], X[:, 4] > .5; cool = cd > x / 25  # his dash is not ready before the disc is there
        print(f"{f.split('/')[-1]}: {len(X)} throws"); row = lambda n, m: print(f"   {n:52s} n={m.sum():4d}  he dies {Y[m].mean() if m.any() else 0:4.0%} +- {1.96 * (Y[m].std() / max(m.sum(), 1) ** .5) if m.any() else 0:3.0%}  we die within 1.5 s {D[m].mean() if m.any() else 0:4.0%}")
        for a, b in ((1.5, 2.5), (2.5, 4), (4, 6), (6, 8)): m = (x >= a) & (x < b); row(f"{a} to {b} away", m); row("     stunned", m & st); row("     not stunned, dash cannot come in time", m & ~st & cool); row("     not stunned, dash ready", m & ~st & ~cool)
        m = ~st & (x < 4)
        for i in (1, 2, 5, 6, 7): c = np.median(X[m, i]) if m.any() else 0; row(f"under 4, not stunned: {COLS[i]} above {c:.2f}", m & (X[:, i] > c)); row("     below", m & (X[:, i] <= c))


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), float(a[5]))
