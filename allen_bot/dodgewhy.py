# Why is dodging learned so slowly? Freeze moments with a deadly disc about to hit us, replay each with forced first actions.
# dodgewhy.py PROCS_PER_NET OPP name=ckpt ...
import os, sys, numpy as np, torch
from multiprocessing import get_context
G, LAM = .998, .95
OPT = ["net's own choice", "no dash, no slash", "dash sideways L", "dash sideways R", "dash, net's direction", "slash at the disc"]; REP = [8, 4, 4, 4, 6, 6]
def go(a):
    name, ck, opp, seed = a
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    from allen_bot.env import AllenVecEnv, DIR_TABLE
    from allen_bot.reward import RewardCfg
    from allen_bot.aimbot import B_VEL
    from allen_bot.policy import AllenPolicy
    from allen_bot.physics import _batch_circle_cast
    from allen_bot.snapshot import SnapshotPool, pool_member
    cfg = RewardCfg(kill=1., win=0., death=-.15, unarmed_death=0., throw_cost=0., parry=0., w_armed=0., w_aim=0., w_danger=0., w_nav=.1); sd = torch.load(ck, map_location="cpu", weights_only=True); R = sum(REP)
    def mk(N):
        env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=seed, reward_cfg=cfg, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, round_end_early=True, mid_starts=1e-9); env.shaping_scale = .1
        pool = SnapshotPool(None, "cpu", seed=1); pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device="cpu")); env.pool, env.snapshot_prob = pool, 1.0
        for e in range(N): env._draw_opponents(e)
        env._refresh_features(np.ones(N, bool)); return env
    N0 = 4 * R; env = mk(N0); p = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, device="cpu").eval()
    def think(env):
        o, q = torch.from_numpy(env.learner_obs()), torch.from_numpy(env.privileged_obs().astype(np.float32))
        with torch.no_grad(): return [torch.softmax(x, -1) for x in p.actor_logits(o)], p.get_value(o, priv=q).numpy()
    draw = lambda P: np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1)
    def threat(env):
        o = env.obs[:, 0]; ai = env.get_arena_indices(); wh = env.arena_wh[ai]; N = len(o); d = o[:, 89:233].reshape(N, 12, 12); r = -d[:, :, :2] * wh[:, None]; v = d[:, :, 2:4] * B_VEL; s2 = (v ** 2).sum(-1); sp = np.sqrt(s2)
        ok = (d[:, :, 6] > .5) & (d[:, :, 7] < .5) & (sp > 10); t = (r * v).sum(-1) / np.maximum(s2, 1e-6); m = np.linalg.norm(r - v * t[..., None], axis=-1); ok &= (t > .1) & (t < .3) & (m < .7); k = np.where(ok, t, 9).argmin(1); i = np.arange(N); hit = ok[i, k]
        me = env.arena_centers[ai] + o[:, :2] * wh / 2; u = v[i, k] / np.maximum(sp[i, k], 1e-6)[:, None]; dist = np.linalg.norm(r[i, k], axis=-1); st = me - r[i, k]
        wall = _batch_circle_cast(env.arena_walls, ai, st[:, 0].astype(np.float32), st[:, 1].astype(np.float32), u[:, 0].astype(np.float32), u[:, 1].astype(np.float32), dist.astype(np.float32), .28)[0]
        return hit & ~wall & env.alive[:, 0] & (env.priv.dash_cd[:, 0] <= 0) & (env.priv.slash_cd[:, 0] <= 0), u, t[i, k]
    box = {}; orig = env._refresh_features
    def hook(reset_mask=None): box["s"] = env.mid.snapshot(); return orig(reset_mask=reset_mask)
    env._refresh_features = hook; M = []; prev = np.zeros(N0, bool); dec = 0; base = np.zeros(2); Pt = []; tr = []
    while len(M) < 32 and dec < 1500:
        P, V = think(env); a = draw(P)
        if "s" in box:
            h, u, tc = threat(env)
            for e in np.nonzero(h & ~prev)[0]:
                if len(M) < 32: M.append((env.mid._cut(box["s"], int(e)), u[e], tc[e], V[e], P[2][e, 1].item(), P[3][e, 1].item(), P[0][e].numpy(), env.obs[e, 0, 6] > .5))
            prev = h
        al = env.alive[:, 0]; base += [P[2][al, 1].mean().item(), P[3][al, 1].mean().item()]; _, r, term, _, mask = env.step(a); tr.append((V, r, term, mask)); dec += 1
    Vv, rr, tt, mm = (np.stack([x[i] for x in tr]) for i in range(4)); nv = think(env)[1]
    def gae(V, r, t, last):
        A = np.zeros_like(V); g = np.zeros(V.shape[1])
        for k in reversed(range(len(V))): n = last if k == len(V) - 1 else V[k + 1]; nt = 1. - t[k]; g = r[k] + G * n * nt - V[k] + G * LAM * nt * g; A[k] = g
        return A
    sdv = np.mean([gae(Vv[i:i + 16], rr[i:i + 16], tt[i:i + 16].astype(float), Vv[i + 16])[mm[i:i + 16]].std() for i in range(0, len(Vv) - 17, 16)]); thr = len(M) / (dec * N0) * 1000
    lab = np.repeat(np.arange(len(OPT)), REP); out = []; F = 4 * R; env._refresh_features = orig; env.pop_infos()
    for b in range(0, len(M) - 3, 4):
        for j in range(4):
            for q in range(R): env.mid.restore(j * R + q, M[b + j][0])
        env.mid.cur = [None] * F; env._refresh_features(np.zeros(F, bool)); on = np.ones(F, bool); win = np.zeros(F); surv = np.ones(F); ret = np.zeros(F); Vs, rs, ts = [], [], []; L = np.tile(lab, 4); U = np.repeat(np.stack([M[b + j][1] for j in range(4)]), R, 0)
        side = lambda v: (v @ DIR_TABLE[:16].T).argmax(1); left, right, back = side(np.stack([-U[:, 1], U[:, 0]], -1)), side(np.stack([U[:, 1], -U[:, 0]], -1)), side(-U)
        for t in range(240):
            P, V = think(env); x = draw(P)
            if t < 9: x[L == 1, 2:] = 0
            if t == 0:
                for l, d in ((2, left), (3, right), (5, back)): x[L == l, 0] = d[L == l]
                x[np.isin(L, (2, 3, 4)), 2] = 1; x[np.isin(L, (2, 3, 4)), 3] = 0; x[L == 5, 3] = 1; x[L == 5, 2] = 0; x[L >= 2, 1] = 0
            _, r, term, _, _ = env.step(x)
            if t < 17: Vs.append(V); rs.append(np.where(on, r, 0)); ts.append(~on | term)
            ret += np.where(on, r, 0) * G ** t; inf = env.pop_infos()
            for i in inf:
                if on[i["env"]]: win[i["env"]] = i["win"]
            died = on & term; surv[died & (t < 18)] = 0; on &= ~term
            if not on.any(): break
        if on.any(): ret[on] += G ** (t + 1) * think(env)[1][on]; win[on] = np.nan
        while len(Vs) < 17: Vs.append(np.zeros(F)); rs.append(np.zeros(F)); ts.append(np.ones(F, bool))
        adv = gae(np.stack(Vs[:16]), np.stack(rs[:16]), np.stack(ts[:16]).astype(float), Vs[16])[0]
        for j in range(4):
            s = slice(j * R, (j + 1) * R); out.append([[np.nanmean(z[s][lab == l]) for l in range(len(OPT))] for z in (surv, win, ret, adv)])
    n = len(out); m = M[:n]; Pd = np.array([x[4] for x in m]); Ps = np.array([x[5] for x in m]); D = np.array([x[6] for x in m]); perp = np.array([[abs(x[1][0] * DIR_TABLE[i][1] - x[1][1] * DIR_TABLE[i][0]) > .7 if i < 16 else False for i in range(17)] for x in m])
    return name, np.array(out), Pd, Ps, (D * perp).sum(1), np.array([x[3] for x in m]), base / dec, sdv, thr, np.array([x[7] for x in m])
if __name__ == "__main__":
    J = [(*x.split("="), sys.argv[2], 100 + k) for x in sys.argv[3:] for k in range(int(sys.argv[1]))]
    with get_context("spawn").Pool(len(J)) as P: R = P.map(go, J, chunksize=1)
    for nm in dict.fromkeys(r[0] for r in R):
        q = [r for r in R if r[0] == nm]; o = np.concatenate([r[1] for r in q]); c = lambda i: np.concatenate([r[i] for r in q]); av = lambda i: np.mean([r[i] for r in q], axis=0)
        print(f"\n{nm} vs {sys.argv[2]}: {len(o)} moments, a deadly disc .1-.3 s away, dash and slash ready, {av(8):.2f} such moments per 1000 decisions, armed {c(9).mean():.0%}")
        print(f"   net's chance per decision: dash {c(2).mean():.3f} (median {np.median(c(2)):.4f}, any time {av(6)[0]:.4f}), slash {c(3).mean():.3f} (median {np.median(c(3)):.4f}, any time {av(6)[1]:.4f}); stick points sideways to the disc {c(4).mean():.0%}")
        print(f"   critic's value now {c(5).mean():.2f}, what really follows {np.nanmean(o[:, 2, 0]):.2f}, correlation {np.corrcoef(c(5), o[:, 2, 0])[0, 1]:.2f}; usual size of an advantage {av(7):.3f}")
        for l, t in enumerate(OPT): se = lambda i: np.nanstd(o[:, i, l] - o[:, i, 1]) / np.sqrt(len(o)); print(f"   {t:22s} alive .6 s later {o[:, 0, l].mean():.0%} | wins the round {np.nanmean(o[:, 1, l]):.0%} | real return {np.nanmean(o[:, 2, l]):+.2f} (vs no dash {np.nanmean(o[:, 2, l] - o[:, 2, 1]):+.2f} +-{se(2):.2f}) | advantage PPO would see {o[:, 3, l].mean():+.3f} (vs no dash {np.mean(o[:, 3, l] - o[:, 3, 1]):+.3f} +-{se(3):.3f})")
