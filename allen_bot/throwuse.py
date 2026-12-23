# D119: how much a net uses the throw button: throws and recalls long enough to pull (> .22 s), per minute alive, and whether they are still tried. throwuse.py OPP CK [CK ..]
import os, sys, numpy as np, torch
from multiprocessing import get_context
def go(a):
    ck, opp = a; N = 48; torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(3)
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy, ckpt_has_rec, ckpt_has_toggle
    from allen_bot.recall import RecallTracker
    from allen_bot.snapshot import SnapshotPool, pool_member
    sd = torch.load(ck, map_location="cpu", weights_only=True); tog = ckpt_has_toggle(sd)
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=9, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, round_end_early=True, recall_feats=ckpt_has_rec(sd), throw_toggle=tog); env.shaping_scale = 0.
    p = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, device="cpu", actor_only=True).eval(); p.set_options(press_min=0.)
    pool = SnapshotPool(None, "cpu", seed=1); pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device="cpu")); env.pool, env.snapshot_prob = pool, 1.0
    for e in range(N): env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool)); tr = RecallTracker(N, 1 / 30); wh = np.full((N, 2), 32, np.float32); W, thr, n_rec, alive, dead = [], 0., 0, 0, {"throw": [], "recall": []}; was = np.zeros(N, bool)
    with torch.no_grad():
        for _ in range(int(os.environ.get("STEPS", 700))):
            P = [torch.softmax(l, -1) for l in p.actor_logits(torch.from_numpy(env.learner_obs()))]; hand, live, held = env.obs[:, 0, 6] > .5, env.alive[:, 0], env.throw_held.copy()
            for k, m in (("throw", hand & ~held & live), ("recall", ~hand & ~held & live)): dead[k] += P[1][:, 1].numpy()[m].tolist()
            env.step(np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1)); tr.reset(env.ended); tr.update(env.obs[:, 0], env.throw_held, wh, env.alive[:, 0])
            now = tr.t_rec > .22; n_rec += (now & ~was).sum(); was = now; alive += live.sum()
            for i in env.pop_infos(): W.append(i["win"]); thr += i["throws"]
    mins = alive / 30 / 60; return ck.split("/")[-2], opp, np.mean(W), len(W), thr / mins, n_rec / mins, *[(np.array(dead[k]) < 1e-4).mean() for k in ("throw", "recall")]
if __name__ == "__main__":
    with get_context("spawn").Pool(3) as P:
        for r in P.imap(go, [(c, sys.argv[1]) for c in sys.argv[2:]]): print(f"{r[0]:10s} vs {r[1]:10s} win {r[2]:.2f} (n {r[3]}) | per minute: throws {r[4]:5.1f}, real recalls {r[5]:5.1f} | chance below 1/10,000: start a throw {r[6]:.0%}, start a recall {r[7]:.0%}", flush=True)
