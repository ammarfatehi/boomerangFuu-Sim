"""D197, root cause (Allen: "Why am fix bad root cause it"): two nets see the same rounds; by lot, once a round, who decides what. DIAGNOSIS ONLY.
  python -m allen_bot.aimroot run OUT.json K.pt A.pt OPP SEED SECONDS      python -m allen_bot.aimroot show OUT.json...      K = without the aim fix, A = with it
Arms: K alone | A alone | K, but A decides while he cannot turn | A, but K decides while he cannot turn.
Both nets are asked in every state, whoever plays. Kept for states in which he cannot turn and a slash is open: P(slash) and P(throw) of both nets, how far the enemy is and how far off he faces."""
import json
import sys
import time

import numpy as np

ARMS = ("without fix", "with fix", "without, but fix-net decides while locked", "with, but other net decides while locked")


def run(out, k, a, opp, seed, secs, N=32):
    import torch
    from allen_bot.lstm import Runner
    from allen_bot.menu import KIND, SLASH, THROW, stuck
    from allen_bot.policy import AllenPolicy
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, pk = _duel(k, opp, N, seed); pa = AllenPolicy.from_checkpoint(torch.load(a, map_location="cpu", weights_only=True), obs_dim=env.obs_dim, device="cpu", actor_only=True).eval(); pa.set_options(press_min=0.0)
    G = [Runner(pk, N), Runner(pa, N)]; rng = np.random.default_rng(seed); arm = rng.integers(4, size=N); W = [[0, 0] for _ in ARMS]; S, L, cnt = [], [], np.zeros((4, 4)); stop = time.time() + secs; t = 0; pend = []
    alive = lambda: ~np.asarray(env.seat_alive)[:, 0].astype(bool)
    with torch.no_grad():
        while time.time() < stop:
            t += 1; f = np.array(env.learner_obs()); o = np.nan_to_num(env.obs[:, 0].copy()); wh = env.arena_wh[env.get_arena_indices()]; E = o[:, 14:]; e = E[:, :2] * wh; far = np.hypot(*e.T)
            q = [g.logits(torch.from_numpy(f)) for g in G]; P = [torch.softmax(x[0], -1).numpy() for x in q]; st = np.asarray(stuck(f)).astype(bool)
            use = np.where(arm == 0, 0, np.where(arm == 1, 1, np.where(arm == 2, st * 1, 1 - st * 1)))
            move = np.stack([torch.multinomial(torch.from_numpy(p), 1)[:, 0].numpy() for p in P]); m = move[use, np.arange(N)]
            a_ = np.zeros((N, 4), int); a_[:, 0] = m
            up = (E[:, 4] > .5) & env.alive[:, 0].astype(bool); face = np.arctan2(o[:, 5], o[:, 4]); off = np.abs((face - np.arctan2(e[:, 1], e[:, 0]) + np.pi) % (2 * np.pi) - np.pi); rel = (face - np.arctan2(e[:, 1], e[:, 0])) % (2 * np.pi)
            sl = [p[:, KIND == SLASH].sum(1) for p in P]; th = [p[:, KIND == THROW].sum(1) for p in P]
            for j in np.flatnonzero(st & up & (sl[0] > 0) & (far < 9)): S.append([int(arm[j]), round(float(far[j]), 2), round(float(off[j]), 2), round(float(rel[j]), 2), *(round(float(x[j]), 4) for x in (*sl, *th))])
            for j in np.flatnonzero(up):
                if KIND[m[j]] == SLASH: cnt[arm[j], 0] += 1; pend.append([j, t, len(L)]); L.append([int(arm[j]), int(st[j]), round(float(far[j]), 2), round(float(off[j]), 2), 0])
            env.step(a_); infos = env.pop_infos(); over = {x["env"]: x for x in infos}
            for g in G: g.reset(env.ended)
            for p in list(pend):
                if p[0] in over:
                    L[p[2]][4] = int(over[p[0]]["win"] > 0); pend.remove(p)
                elif t - p[1] >= 6: pend.remove(p)
            for j, x in over.items(): W[arm[j]][0] += 1; W[arm[j]][1] += x["win"] > 0; arm[j] = rng.integers(4)
    json.dump(dict(k=k, a=a, opp=opp, W=[[int(x) for x in w] for w in W], S=S, L=L), open(out, "w")); print(out, W)


def show(files):
    D = [json.load(open(f)) for f in files]; pair = lambda d: d["a"].split("/")[-1][:-3]
    for name, Q in [(x, [d for d in D if pair(d) == x]) for x in sorted({pair(d) for d in D})] + [("both seeds", D)]:
        print("==", name)
        for i, arm in enumerate(ARMS):
            opp = sorted({d["opp"] for d in Q}); w = [(sum(d["W"][i][1] for d in Q if d["opp"] == o), sum(d["W"][i][0] for d in Q if d["opp"] == o)) for o in opp]; r = [x / max(n, 1) for x, n in w]; se = sum(p * (1 - p) / max(n, 1) for p, n in zip(r, (n for _, n in w))) ** .5 / len(w)
            l = np.array([x for d in Q for x in d["L"] if x[0] == i and x[1]] or [[0] * 5]); n = sum(n for _, n in w)
            print(f"  {arm:42s} {np.mean(r):.3f} +- {1.96 * se:.3f}  ({', '.join(f'{o[-5:]} {x:.2f}' for o, x in zip(opp, r))}; {n} rounds) | locked slashes a round {len(l) / n:.2f}, win right after {l[:, 4].mean():.0%}, enemy within 2.75 and 60 degrees {np.mean((l[:, 2] < 2.75) & (l[:, 3] < 1.05)):.0%}")
        s = np.array([x for d in Q for x in d["S"]]); good = (s[:, 1] < 2.75) & (s[:, 2] < 1.05); far = s[:, 1] > 4.5; back = (s[:, 1] < 2.75) & (s[:, 2] > 2.0)
        for t, m in (("he would hit (within 2.75, facing him)", good), ("near, but facing away", back), ("too far (over 4.5)", far)):
            print(f"  same states, {t:40s} n={m.sum():6d} | P(slash) without {s[m, 4].mean():.3f}, with {s[m, 5].mean():.3f} | P(throw) without {s[m, 6].mean():.3f}, with {s[m, 7].mean():.3f}")
        b = (np.round(s[:, 3] / (np.pi / 4)).astype(int) % 8)
        print("  would hit, by where he faces:", " | ".join(f"{(c * 45 + 180) % 360 - 180} deg n={int((good & (b == c)).sum())} {s[good & (b == c), 4].mean():.2f} {s[good & (b == c), 5].mean():.2f}" for c in (0, 1, 7) if (good & (b == c)).any()))


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:5], int(a[5]), float(a[6]))
