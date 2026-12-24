"""D132: where and why does a net lose to an opponent? Rounds are rewound to moments on the way to their end and replayed many times.

  python -m allen_bot.rootcause OUT.npz NET.pt ROUNDS PROCS_PER_OPP OPP.pt [OPP.pt ..]      SWAP="a.pt b.pt"  TEACH=x.pt

For every moment (LAGS seconds before the end of a round, lost or won):
  own      the net plays on as it would                     -> the real chance to win from there; next to it the critic's guess
  options  the net is made to do something else first (OPTS), then plays on -> did a better move exist, and did the net consider it?
  swap     same moment, but a familiar opponent takes over   -> is the position bad, or only bad against this opponent?
           (swap 0 is the same opponent again: has to agree with own)
  as them  the opponent's own net plays our seat            -> could anybody have saved it?
"""
import os
import sys

import numpy as np

LAGS = (0.4, 0.8, 1.3, 2.0, 3.0, 4.5, 6.5)
OPT_LAGS = (0.8, 2.0, 4.5)
OPTS = ["walk to it", "walk away", "walk left", "walk right", "stand still", "dash to it", "dash away", "dash left", "dash right", "slash",
        "throw at it", "pull disc back", "keep the disc 1 s", "their net 1 s", "their net to the end"]
R_OWN, R_SWAP, R_OPT = 16, 8, 10
G = 0.998


def go(a):
    ck, opp, swaps, seed, rounds = a
    import torch
    torch.set_num_threads(1)
    torch.distributions.Distribution.set_default_validate_args(False)
    torch.manual_seed(seed)
    from allen_bot.env import DIR_TABLE, AllenVecEnv
    from allen_bot.policy import AllenPolicy
    from allen_bot.reward import RewardCfg
    from allen_bot.snapshot import SnapshotPool, pool_member
    rng = np.random.default_rng(seed)
    N, K, EV = 160, 80, 6
    cfg = RewardCfg(kill=1., win=0., death=-.15, unarmed_death=0., throw_cost=0., parry=0., w_armed=0., w_aim=0., w_danger=0., w_nav=.1)
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=seed, reward_cfg=cfg, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True,
                      path_feats=True, round_end_early=True, mid_starts=1e-9)
    env.shaping_scale = .1
    ms, s1 = env.mid, env.opp_seats[0]
    ms.share = 0.  # no copies of its own
    pool = SnapshotPool(None, "cpu", seed=seed)
    for o in [opp, *swaps]:
        pool.add_net(pool_member(o, obs_dim=env.obs_dim, device="cpu"))
    pool.fixed_weights = [1.] + [0.] * len(swaps)
    env.pool, env.snapshot_prob = pool, 1.
    for e in range(N):
        env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool))
    load = lambda c, **k: AllenPolicy.from_checkpoint(torch.load(c, map_location="cpu", weights_only=True), obs_dim=env.obs_dim, device="cpu", **k).eval()
    p, them = load(ck, critic_priv_dim=env.priv_dim), (load(opp, actor_only=True) if opp.endswith(".pt") else None)
    for q in (p, them):
        if q is not None:
            q.set_options(press_min=0.)
    probs = lambda net, o: [torch.softmax(x, -1) for x in net.actor_logits(o)]
    draw = lambda P: np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1)

    # ---- 1. play K whole rounds and keep copies on the way (only the first round of each match: no bias to short rounds)
    keep, done, t = [[] for _ in range(K)], {}, 0
    orig, box = env._refresh_features, {}

    def hook(reset_mask=None):
        if box.get("on"):
            s = ms.snapshot()
            for e in range(K):
                if e not in done and env.alive[e, 0]:
                    keep[e].append((t, ms._cut(s, e)))
        return orig(reset_mask=reset_mask)
    env._refresh_features = hook
    with torch.no_grad():
        while len(done) < K and t < 900:
            t += 1
            box["on"] = t % EV == 0
            env.step(draw(probs(p, torch.from_numpy(env.learner_obs()))))
            for i in env.pop_infos():
                if i["env"] < K and i["env"] not in done:
                    done[i["env"]] = (t, i["win"], i["draw"], i["arena"])
    env._refresh_features = orig
    base = (np.mean([v[1] for v in done.values()]), len(done))
    pick = [e for e in rng.permutation(list(done)) if keep[e]][:rounds]

    # ---- 2. jobs: (moment, kind, option)
    M, J = [], []
    for e in pick:
        T, win, dr, ar = done[e]
        for lag in LAGS:
            k = int(np.argmin([abs((T - tt) / 30 - lag) for tt, _ in keep[e]]))
            real = (T - keep[e][k][0]) / 30
            if abs(real - lag) > .25:
                continue
            m = len(M)
            M.append(dict(m=keep[e][k][1], lag=lag, win=win, draw=dr, arena=ar, rnd=int(e)))
            J += [(m, "own", 0)] * R_OWN
            for w in range(len(swaps)):
                J += [(m, "swap", w)] * R_SWAP
            if lag in OPT_LAGS:
                J += [(m, "opt", o) for o in range(len(OPTS)) if them is not None or o < 13] * R_OPT
    J = [J[i] for i in rng.permutation(len(J))]
    keep = None
    nxt, cur, tt, out, info = 0, np.full(N, -1), np.zeros(N, int), [], {}

    def take(e):
        nonlocal nxt
        if nxt >= len(J):
            cur[e] = -1
            return None
        cur[e], tt[e] = nxt, -1
        nxt += 1
        return M[J[cur[e]][0]]["m"]
    rest0 = ms.restore

    def restore(e, m):
        rest0(e, m)
        env.ep_ret[e] = 0.
        env.snap_idx[e, s1] = 1 + J[cur[e]][2] if J[cur[e]][1] == "swap" else 0
    ms.restore, ms._start_midway, ms._draw = restore, (lambda e: nxt < len(J)), take
    last = {}

    def finished(e, won, killed=False):
        last[e] = (cur[e], tt[e])
        cur[e] = -1
        return None
    ms.finished = finished
    env.pop_infos()
    for e in range(N):
        m = take(e)
        if m is not None:
            ms.restore(e, m)
    ms.cur = [None] * N
    env._refresh_features(np.zeros(N, bool))
    tt[:] = 0
    D8 = DIR_TABLE[:16]
    side = lambda v: (v @ D8.T).argmax(1)
    with torch.no_grad():
        steps = 0
        while (cur >= 0).any() and steps < 6000:
            steps += 1
            if nxt >= len(J) and (cur >= 0).sum() < 8:
                break
            o = torch.from_numpy(env.learner_obs())
            P = probs(p, o)
            x = draw(P)
            wh = env.arena_wh[env.get_arena_indices()] / 2
            d = (env.obs[:, s1, :2] - env.obs[:, 0, :2]) * wh
            d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
            to, away, left, right = side(d), side(-d), side(np.stack([-d[:, 1], d[:, 0]], -1)), side(np.stack([d[:, 1], -d[:, 0]], -1))
            kind = np.array([-1 if c < 0 else (J[c][2] if J[c][1] == "opt" else -1) for c in cur])
            armed = env.obs[:, 0, 6] > .5
            now = np.nonzero((cur >= 0) & (tt == 0))[0]
            if len(now):
                V = p.get_value(o[now], priv=torch.from_numpy(env.privileged_obs().astype(np.float32)[now])).numpy().reshape(-1)
                for q, e in enumerate(now):
                    j = J[cur[e]]
                    if j[1] == "own" and j[0] not in info:
                        c = np.array([P[0][e, k[e]].item() for k in (to, away, left, right)])
                        near = [sum(P[0][e, (k[e] + z) % 16].item() for z in (-2, -1, 0, 1, 2)) for k in (to, away, left, right)]
                        info[j[0]] = np.array([V[q], *near, P[0][e, 16].item(), P[1][e, 1].item(), P[2][e, 1].item(), P[3][e, 1].item(), float(armed[e]),
                                               float(env.priv.dash_cd[e, 0] <= 0), float(env.priv.slash_cd[e, 0] <= 0), np.linalg.norm((env.obs[e, s1, :2] - env.obs[e, 0, :2]) * wh[e]), c.sum()])
            for k, g in enumerate((to, away, left, right)):
                h = (kind == k) & (tt < 8)
                x[h, 0], x[h, 2], x[h, 3] = g[h], 0, 0
                h = (kind == 5 + k) & (tt < 5)
                x[h, 0], x[h, 3] = g[h], 0
                x[h & (tt == 0), 2] = 1
            h = (kind == 4) & (tt < 8)
            x[h, 0], x[h, 2], x[h, 3] = 16, 0, 0
            h = (kind == 9) & (tt == 0)
            x[h, 0], x[h, 2], x[h, 3] = to[h], 0, 1
            h = (kind == 10) & (tt < 5)
            x[h, 0], x[h, 1], x[h, 2], x[h, 3] = to[h], tt[h] < 4, 0, 0
            h = (kind == 11) & (tt < 20) & ~armed
            x[h, 1] = tt[h] > 0
            h = (kind == 12) & (tt < 30) & armed
            x[h, 1] = np.where(env.throw_held[h], 1, 0)
            h = np.nonzero(((kind == 13) & (tt < 30)) | (kind == 14))[0]
            if len(h) and them is not None:
                x[h] = draw(probs(them, o[h]))
            env.step(x)
            tt += 1
            for i in env.pop_infos():
                c, n = last.pop(i["env"], (-1, 0))
                if c >= 0:
                    out.append((*[J[c][0], {"own": 0, "swap": 1, "opt": 2}[J[c][1]], J[c][2]], i["win"], i["draw"], n, G ** max(n, 0) * i["learner_return"]))
    return opp, base, [{k: v for k, v in m.items() if k != "m"} for m in M], info, np.array(out), len(J)


if __name__ == "__main__":
    import pickle
    from multiprocessing import get_context
    f, ck, n, pr, opps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
    sw = os.environ.get("SWAP", "").split()
    jobs = [(ck, o, [o, *sw], 500 + 17 * k + 1000 * i, n) for k in range(pr) for i, o in enumerate(opps)]
    with get_context("spawn").Pool(int(os.environ.get("PROCS", len(jobs)))) as P:
        R = P.map(go, jobs, chunksize=1)
    pickle.dump(R, open(f, "wb"))
    for r in R:
        print(r[0], "win rate of the rounds played", round(r[1][0], 2), "n", r[1][1], "| moments", len(r[2]), "replays", len(r[4]), "of", r[5], flush=True)
