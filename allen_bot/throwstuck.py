# D119: is the throw button stuck like dash was (D115), and what does forcing it do? The button is held: hold = charge, let go = throw, hold with the disc out = recall.
# throwstuck.py stats CK [CK ..]            how often each choice has (almost) no chance, by situation, against aimbot
# throwstuck.py play ROUNDS CK              whole rounds with the button forced in different ways
import os, sys, numpy as np, torch
from multiprocessing import get_context
SIT = ("disc in hand, not charging: start", "charging: let go", "disc out, not recalling: recall", "recalling: stop")
ARMS = {"as it plays": {}, "never recalls": {"never": 1}, "let go of a charge at least 1%": {"p": (0, .01, 0, 0)}, "recall on/off at least 1%": {"p": (0, 0, .01, .01)},
        "recall on/off at least 3%": {"p": (0, 0, .03, .03)}, "3%: start a recall held .5 s": {"burst": .03}, "whole button at least 1%": {"p": (.01,) * 4}}
def go(a):
    mode, ck, opp, arm, rounds, seed = a; N = 32; kw = ARMS[arm]; torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy
    from allen_bot.snapshot import SnapshotPool, pool_member
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=31 + seed, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, round_end_early=True); env.shaping_scale = 0.
    p = AllenPolicy.from_checkpoint(torch.load(ck, map_location="cpu", weights_only=True), obs_dim=env.obs_dim, device="cpu", actor_only=True).eval(); p.set_options(press_min=0.)
    pool = SnapshotPool(None, "cpu", seed=1); pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device="cpu")); env.pool, env.snapshot_prob = pool, 1.0
    for e in range(N): env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool)); obs = env.learner_obs(); held = np.zeros(N, bool); left = np.zeros(N, int); q = -(-rounds // N); cnt = np.zeros(N, int); W, S = [], [[] for _ in SIT]; rng = np.random.default_rng(seed)
    F = torch.tensor(kw.get("p", (0,) * 4)).float()
    with torch.no_grad():
        for step in range(500 if mode == "stats" else 9000):
            if mode == "play" and cnt.min() >= q: break
            P = [torch.softmax(l, -1) for l in p.actor_logits(torch.from_numpy(obs))]; hand = env.obs[:, 0, 6] > .5; live = env.alive[:, 0]
            sit = np.where(hand, held, 2 + held).astype(int); change = np.where(held, P[1][:, 0], P[1][:, 1])
            if mode == "stats":
                for s in range(4): S[s] += change[(sit == s) & live].tolist()
            c = torch.from_numpy(change).clamp(min=0) if not torch.is_tensor(change) else change; c = torch.maximum(c, F[torch.from_numpy(sit)])
            act = np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1); act[:, 1] = np.where(rng.random(N) < c.numpy(), ~held, held)
            if "never" in kw: act[~hand, 1] = 0
            if "burst" in kw:
                left = np.where(hand, 0, np.maximum(left - 1, 0)); left[(~hand) & (left == 0) & ~held & (rng.random(N) < kw["burst"])] = 15; act[left > 0, 1] = 1
            obs, *_ = env.step(act); held = act[:, 1].astype(bool)
            for i in env.pop_infos():
                e = i["env"]; held[e] = False; left[e] = 0
                if cnt[e] < q: cnt[e] += 1; W.append(i["win"] > 0)
    return arm, opp, ck, float(np.mean(W)) if W else 0., len(W), [np.array(s) for s in S]
if __name__ == "__main__":
    if sys.argv[1] == "stats":
        with get_context("spawn").Pool(3) as P: R = P.map(go, [("stats", c, "aimbot:1.0", "as it plays", 0, 5) for c in sys.argv[2:]], chunksize=1)
        for r in R:
            print("\n" + r[2].split("/")[-2])
            for n, x in zip(SIT, r[5]): print(f"   {n:36s} n {len(x):6d} | mean chance {x.mean():6.1%} | below 1/10,000 {(x < 1e-4).mean():4.0%} | below 1% {(x < .01).mean():4.0%} | above 50% {(x > .5).mean():4.0%}")
    else:
        O = ("aimbot:1.0", "juker"); J = [("play", sys.argv[3], o, a, int(sys.argv[2]), 5) for a in ARMS for o in O]
        with get_context("spawn").Pool(6) as P: R = P.map(go, J, chunksize=1)
        for a in ARMS: r = [x for x in R if x[0] == a]; n = sum(x[4] for x in r); print(f"{a:32s} {np.mean([x[3] for x in r]):.3f} +-{.5 / n ** .5:.3f} | " + " ".join(f"{x[1]} {x[3]:.2f}" for x in r) + f" | n {n}", flush=True)
