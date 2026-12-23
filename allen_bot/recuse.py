# D119: (use) how much a net's choices change when each group of the new inputs is blanked; (who) how often each opponent looks like it recalls. recuse.py [OPP CK [CK ..]]
import sys, numpy as np, torch
from multiprocessing import get_context
A6="rooms,maze,enclosed"
def go(a):
    kind, ck, opp = a; N = 48; torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(3)
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy, ckpt_has_rec, ckpt_has_toggle
    from allen_bot.recall import REC_W, REC_ME, REC_OPP, REC_DISC
    from allen_bot.aimbot import N_ENEMY
    from allen_bot.snapshot import SnapshotPool, pool_member
    sd = torch.load(ck, map_location="cpu", weights_only=True); tog = ckpt_has_toggle(sd)
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=9, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, round_end_early=True, recall_feats=True, throw_toggle=tog); env.shaping_scale = 0.
    p = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, device="cpu", actor_only=True).eval(); p.set_options(press_min=0.)
    pool = SnapshotPool(None, "cpu", seed=1); pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device="cpu")); env.pool, env.snapshot_prob = pool, 1.0
    for e in range(N): env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool)); a0 = env.obs_dim - REC_W; b0 = a0 + REC_ME; c0 = b0 + N_ENEMY * REC_OPP
    G = {"button": (a0, b0), "enemy": (b0, c0), "discs": (c0, env.obs_dim)}; tv = {k: [] for k in G}; n = f = l = 0
    with torch.no_grad():
        for t in range(500):
            o = torch.from_numpy(np.array(env.learner_obs())); live = env.alive[:, 0].copy()
            P = [torch.softmax(x, -1) for x in p.actor_logits(o)]
            if kind == "use" and t % 5 == 0:
                for k, (i, j) in G.items():
                    q = o.clone(); q[:, i:j] = 0; Q = [torch.softmax(x, -1) for x in p.actor_logits(q)]
                    tv[k].append(np.stack([(x - y).abs().sum(-1).numpy() / 2 for x, y in zip(P, Q)], -1)[live])
            r = o[live, b0:c0].reshape(-1, N_ENEMY, REC_OPP); n += int(live.sum()); f += int((r[:, :, 1] > .22).any(1).sum()); l += int((r[:, :, 0] > .5).any(1).sum())
            env.step(np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1)); env.pop_infos()
    return kind, ck.split("/")[-2], opp, l / n, f / n, {k: np.concatenate(v).mean(0) for k, v in tv.items() if v}
if __name__ == "__main__":
    R = "runs/xs"; J = [("use", f"{R}/{a}_s{s}/final.pt", "mickbot") for a in ("RI", "RT") for s in range(4)]
    J += [("who", f"{R}/RI_s0/final.pt", o) for o in ("mickbot", "juker", "aimbot:1.0", "ckpt/d73.pt", f"{R}/ns_s2/final.pt", f"{R}/hot_s1/final.pt", f"{R}/mid_s1/final.pt")]
    if len(sys.argv) > 2: J = [("use", c, sys.argv[1]) for c in sys.argv[2:]]
    with get_context("spawn").Pool(4) as P:
        for k, c, o, l, f, d in P.imap(go, J):
            print(f"{k} {c:7s} vs {o:26s} looks recalling {l:5.1%}, over .22 s {f:5.1%}", " ".join(f"| {g}: dir {v[0]:.3f} thr {v[1]:.3f} dash {v[2]:.3f} slash {v[3]:.3f}" for g, v in d.items()), flush=True)
    print("ALLDONE")
