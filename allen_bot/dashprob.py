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
    N0 = 96; env = mk(N0); p = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, device="cpu").eval()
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
    while len(M) < 90 and dec < 1500:
        P, V = think(env); a = draw(P)
        if "s" in box:
            h, u, tc = threat(env)
            for e in np.nonzero(h & ~prev)[0]:
                if len(M) < 90: M.append((env.mid._cut(box["s"], int(e)), u[e], tc[e], V[e], P[2][e, 1].item(), P[3][e, 1].item(), P[0][e].numpy(), env.obs[e, 0, 6] > .5))
            prev = h
        al = env.alive[:, 0]; base += [P[2][al, 1].mean().item(), P[3][al, 1].mean().item()]; _, r, term, _, mask = env.step(a); tr.append((V, r, term, mask)); dec += 1
    return name, np.array([x[4] for x in M]), np.array([x[5] for x in M]), np.array([x[7] for x in M]), np.array([x[2] for x in M]), dec
if __name__ == "__main__":
    J = [(*x.split("="), sys.argv[2], 100 + k) for x in sys.argv[3:] for k in range(int(sys.argv[1]))]
    with get_context("spawn").Pool(len(J)) as P: R = P.map(go, J, chunksize=1)
    for nm in dict.fromkeys(r[0] for r in R):
        P = np.concatenate([r[1] for r in R if r[0] == nm]); S = np.concatenate([r[2] for r in R if r[0] == nm]); A = np.concatenate([r[3] for r in R if r[0] == nm])
        print(f"{nm:10s} n{len(P)} dash chance: below 1 in 10,000: {(P < 1e-4).mean():.0%}, below 1%: {(P < .01).mean():.0%}, 1-50%: {((P >= .01) & (P < .5)).mean():.0%}, above 50%: {(P >= .5).mean():.0%} | slash chance below 1 in 10,000: {(S < 1e-4).mean():.0%}, above 1%: {(S > .01).mean():.0%} | neither above 1%: {((P < .01) & (S < .01)).mean():.0%}")
