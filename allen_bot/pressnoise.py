# What do rare random dashes / slashes cost by themselves? A finished net plays with its dash and slash chance lifted to at least p. pressnoise.py ROUNDS ck p,p,p
import sys, numpy as np, torch
from multiprocessing import get_context
def go(a):
    ck, fl, opp, rounds = a; N = 32
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(5)
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy
    from allen_bot.snapshot import SnapshotPool, pool_member
    sd = torch.load(ck, map_location='cpu', weights_only=True)
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=31, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, round_end_early=True); env.shaping_scale = 0.0
    p = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, device='cpu', actor_only=True).eval()
    pool = SnapshotPool(None, 'cpu', seed=1); pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device='cpu')); env.pool, env.snapshot_prob = pool, 1.0
    for e in range(N): env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool)); obs = env.learner_obs(); q = -(-rounds // N); cnt = np.zeros(N, int); W = []; steps = 0
    with torch.no_grad():
        while cnt.min() < q and steps < 9000:
            P = [torch.softmax(l, -1) for l in p.actor_logits(torch.from_numpy(obs))]
            for h in (2, 3):
                x = P[h][:, 1].clamp(min=fl); P[h] = torch.stack([1 - x, x], -1)
            obs, *_ = env.step(np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1)); steps += 1
            for i in env.pop_infos():
                if cnt[i['env']] < q: cnt[i['env']] += 1; W.append(i['win'])
    return fl, opp, np.mean(W), len(W)
if __name__ == "__main__":
    fs = [float(x) for x in sys.argv[3].split(',')]; J = [(sys.argv[2], f, o, int(sys.argv[1])) for f in fs for o in ('juker', 'aimbot:1.0', 'mickbot')]
    with get_context('spawn').Pool(6) as P: R = P.map(go, J, chunksize=1)
    for f in fs: r = [x for x in R if x[0] == f]; print(f'floor {f:<6} mean {np.mean([x[2] for x in r]):.3f} | ' + ' '.join(f'{x[1]} {x[2]:.2f}' for x in r) + f' | n {sum(x[3] for x in r)}', flush=True)
