# How do rounds end: clean win, trade, killed, own fault, nobody? trades.py ROUNDS name=ckpt ... (x each opponent)
import sys, numpy as np, torch
from multiprocessing import get_context
def go(a):
    name, ck, opp, rounds = a; N = 32
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(5)
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy
    from allen_bot.snapshot import SnapshotPool, pool_member
    sd = torch.load(ck, map_location='cpu', weights_only=True)
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=31, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, round_end_early=True); env.shaping_scale = 0.0
    p = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, device='cpu').eval()
    pool = SnapshotPool(None, 'cpu', seed=1); pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device='cpu')); env.pool, env.snapshot_prob = pool, 1.0
    for e in range(N): env._draw_opponents(e)
    S = np.zeros((N, 2, 6)); done = []; tick0 = env._tick; ended = np.zeros(N, bool)
    def tick(a5, wh, *x, **k):
        r = tick0(a5, wh, *x, **k); s = np.asarray(r[6])[:, :2, :6]; fin = np.asarray(r[3]) | np.asarray(r[4])
        S[~ended] += s[~ended]
        for e in np.nonzero(fin & ~ended)[0]: done.append((e, S[e].copy())); S[e] = 0
        ended[fin] = True
        return r
    env._tick = tick; env._refresh_features(np.ones(env.num_agents, bool)); obs = env.learner_obs(); q = -(-rounds // N); cnt = np.zeros(N, int); keep = []; steps = 0
    with torch.no_grad():
        while cnt.min() < q and steps < 9000:
            x = np.stack([torch.multinomial(torch.softmax(l, -1), 1)[:, 0].numpy() for l in p.actor_logits(torch.from_numpy(obs))], -1); ended[:] = False
            obs, *_ = env.step(x); steps += 1; env.pop_infos()
            for e, s in done:
                if cnt[e] < q: cnt[e] += 1; keep.append(s)
            done.clear()
    k = np.array(keep); me, en = k[:, 0], k[:, 1]; K, D, E = me[:, 0] > 0, me[:, 2] > 0, en[:, 0] > 0; haz = me[:, 3] + me[:, 4] > 0
    f = lambda z: f'{z.mean():4.0%}'
    return f"{name:8s} {opp:11s} n{len(k)} | clean win {f(K & ~D)} | trade {f(K & D & E)} | killed, no kill of ours {f(~K & D & E)} (by a push or wall into a hazard {f(D & E & haz)}) | died by own fault {f(D & ~E)} | enemy died by own fault {f((en[:, 2] > 0) & ~K)} | nobody {f(~D & (en[:, 2] == 0))}"
if __name__ == "__main__":
    J = [(*x.split('='), o, int(sys.argv[1])) for x in sys.argv[2:] for o in ('aimbot:1.0', 'mickbot', 'juker')]
    with get_context('spawn').Pool(6) as P:
        for r in P.imap(go, J, chunksize=1): print(r, flush=True)
