# Same frozen moments (deadly disc .1-.3 s away, dash ready) shown to every checkpoint along a net's whole training history.
import glob, json, os, sys, numpy as np, torch
from multiprocessing import get_context
R = os.path.expanduser('~/src/bfu-train/runs/xs/'); Q = [10, 50, 90]
def collect(a):
    ck, opp, seed = a; N = 96
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot.env import AllenVecEnv
    from allen_bot.aimbot import B_VEL
    from allen_bot.policy import AllenPolicy
    from allen_bot.physics import _batch_circle_cast
    from allen_bot.snapshot import SnapshotPool, pool_member
    sd = torch.load(ck, map_location='cpu', weights_only=True)
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, round_end_early=True); env.shaping_scale = 0.
    pool = SnapshotPool(None, 'cpu', seed=1); pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device='cpu')); env.pool, env.snapshot_prob = pool, 1.0
    for e in range(N): env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool)); p = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, device='cpu', actor_only=True).eval(); T, A = [], []; prev = np.zeros(N, bool); rng = np.random.default_rng(seed)
    for step in range(1100):
        ob = env.learner_obs(); o = env.obs[:, 0]; ai = env.get_arena_indices(); wh = env.arena_wh[ai]; d = o[:, 89:233].reshape(N, 12, 12); r = -d[:, :, :2] * wh[:, None]; v = d[:, :, 2:4] * B_VEL; s2 = (v ** 2).sum(-1); sp = np.sqrt(s2)
        ok = (d[:, :, 6] > .5) & (d[:, :, 7] < .5) & (sp > 10); t = (r * v).sum(-1) / np.maximum(s2, 1e-6); m = np.linalg.norm(r - v * t[..., None], axis=-1); ok &= (t > .1) & (t < .3) & (m < .7); k = np.where(ok, t, 9).argmin(1); i = np.arange(N); u = v[i, k] / np.maximum(sp[i, k], 1e-6)[:, None]
        st = env.arena_centers[ai] + o[:, :2] * wh / 2 - r[i, k]; wall = _batch_circle_cast(env.arena_walls, ai, *[z.astype(np.float32) for z in (st[:, 0], st[:, 1], u[:, 0], u[:, 1], np.linalg.norm(r[i, k], axis=-1))], .28)[0]
        rdy = env.alive[:, 0] & (env.priv.dash_cd[:, 0] <= 0) & (env.priv.slash_cd[:, 0] <= 0); h = ok[i, k] & ~wall & rdy; T += [ob[e].copy() for e in np.nonzero(h & ~prev)[0]]; prev = h
        if step % 40 == 20: A += [ob[e].copy() for e in np.nonzero(rdy)[0]]
        with torch.no_grad(): x = np.stack([torch.multinomial(torch.softmax(l, -1), 1)[:, 0].numpy() for l in p.actor_logits(torch.from_numpy(ob))], -1)
        env.step(x)
    return np.array(T, np.float32), np.array(A, np.float32)
def score(ck):
    torch.set_num_threads(1); from allen_bot.policy import AllenPolicy
    z = np.load('/tmp/dashhist.npz'); p = AllenPolicy.from_checkpoint(torch.load(ck, map_location='cpu', weights_only=True), obs_dim=z['T'].shape[1], device='cpu', actor_only=True).eval(); p.set_options(press_min=0.0); out = []
    with torch.no_grad():
        for s in 'TA':
            L = p.actor_logits(torch.from_numpy(z[s])); g = [(L[h][:, 1] - L[h][:, 0]).numpy() for h in (2, 3)]; q = [1 / (1 + np.exp(-x)) for x in g]; out.append((np.median(g[0]), (q[0] < 1e-4).mean(), (q[0] < .01).mean(), (q[0] > .5).mean(), q[0].mean(), np.median(g[1]), (q[1] < 1e-4).mean(), q[1].mean()))
    return out
if __name__ == '__main__':
    with get_context('spawn').Pool(4) as P:
        o = P.map(collect, [(R + 'ABc_s0/final.pt', 'aimbot:1.0', 1), (R + 'AB_s3/final.pt', 'aimbot:1.0', 2), (R + 'SAMEJc/final.pt', 'juker', 3), (R + 'AB_s3/final.pt', 'mickbot', 4)], chunksize=1)
        T, A = np.concatenate([x[0] for x in o if len(x[0])]), np.concatenate([x[1] for x in o]); np.savez('/tmp/dashhist.npz', T=T, A=A[np.random.default_rng(0).permutation(len(A))[:1500]]); print('moments', [len(x[0]) for x in o], 'any-time states', min(len(A), 1500))
        J, tot = [], 0
        for spec in sys.argv[1:]:
            n, *ms = spec.split(':'); J += [(n, m, f'{R}{n}/ckpt_{m}M.pt' if m != 'end' else f'{R}{n}/final.pt') for m in ms if os.path.exists(f'{R}{n}/ckpt_{m}M.pt' if m != 'end' else f'{R}{n}/final.pt')]
        print('                 | deadly disc: dash median logit, <1/10k, <1%, >50%, mean | slash median logit, <1/10k || any time, dash: median logit, <1/10k, mean')
        for (n, m, _), (t, a) in zip(J, P.map(score, [j[2] for j in J], chunksize=1)): print(f'{n:10s} {m:>4s}M | {t[0]:6.1f} {t[1]:4.0%} {t[2]:4.0%} {t[3]:4.0%} {t[4]:.3f} | {t[5]:6.1f} {t[6]:4.0%} || {a[0]:6.1f} {a[1]:4.0%} {a[4]:.4f}')
