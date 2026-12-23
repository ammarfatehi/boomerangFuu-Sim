# Restart rounds .3-2 s before real deaths and replay each with different randomness until the time of that death. Which kind finds ways out?
# escape.py CKPT MOMENTS opp ...   (2 processes per opponent); MOVES=1: whole throws and recalls (button held .1-.5 s) instead of the first list (D119)
import os, sys, numpy as np, torch
from multiprocessing import get_context
ARM = [("as it plays", 1., 0.), ("temperature 1.5", 1.5, 0.), ("temperature 3", 3., 0.), ("press at least 1%", 1., .01), ("press at least 3%", 1., .03), ("press at least 10%", 1., .1)]; REP = 8
MV = [0.] * len(ARM)  # per setting: chance per decision to start a whole throw (disc in hand) or recall (disc out)
if os.environ.get("MOVES"): ARM = [("as it plays", 1., 0.), ("as it plays, again", 1., 0.), ("dash, slash 3%", 1., .03), ("throw or recall 3%", 1., 0.), ("throw or recall 10%", 1., 0.), ("all of them 3%", 1., .03)]; MV = [0., 0., 0., .03, .1, .03]
def go(a):
    ck, want, opp, seed = a; K = len(ARM); B = 3; N = K * REP * B
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy
    from allen_bot.snapshot import SnapshotPool, pool_member
    env = AllenVecEnv(num_envs=N, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, round_end_early=True, mid_starts=1e-9); env.shaping_scale = 0.
    pool = SnapshotPool(None, "cpu", seed=1); pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device="cpu")); env.pool, env.snapshot_prob = pool, 1.0
    for e in range(N): env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool)); p = AllenPolicy.from_checkpoint(torch.load(ck, map_location="cpu", weights_only=True), obs_dim=env.obs_dim, device="cpu", actor_only=True).eval(); p.set_options(press_min=0.)
    def think():
        with torch.no_grad(): return p.actor_logits(torch.from_numpy(env.learner_obs()))
    draw = lambda P: np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1)
    for t in range(1500):
        env.step(draw([torch.softmax(x, -1) for x in think()])); env.pop_infos()
        if len(env.mid.buf["death"]) >= want: break
    M = env.mid.buf["death"][:want]; M = M[:len(M) // B * B]; env.mid.share = 0.; arm = np.tile(np.repeat(np.arange(K), REP), B)
    T, F = torch.tensor([x[1] for x in ARM])[arm][:, None].float(), torch.tensor([x[2] for x in ARM])[arm].float(); out = []
    for b in range(0, len(M), B):
        for i in range(N): env.mid.restore(i, M[b + i // (K * REP)])
        env.mid.cur = [None] * N; env._refresh_features(np.zeros(N, bool)); left = np.zeros(N, int); mv = np.array(MV)[arm]; rng = np.random.default_rng(b); hot = np.repeat([round(M[b + j]["lag"] / env.mid.dt) for j in range(B)], K * REP); on = np.ones(N, bool); win = np.zeros(N); surv = np.ones(N)
        for t in range(450):
            L = think(); h = torch.from_numpy(hot > t); P = [torch.softmax(torch.where(h[:, None], x / T, x), -1) for x in L]
            for k in (2, 3): q = torch.where(h, P[k][:, 1].clamp(min=F).clamp(max=1 - F), P[k][:, 1]); P[k] = torch.stack([1 - q, q], -1)
            x = draw(P); go_ = (left == 0) & (hot > t) & (rng.random(N) < mv); left = np.where(go_, rng.integers(3, 16, N), np.maximum(left - 1, 0)); hand = env.obs[:, 0, 6] > .5
            x[:, 1] = np.where(left > 0, 1, x[:, 1]); was = hand if t == 0 else was; left[was != hand] = 0; was = hand
            _, _, term, _, _ = env.step(x)
            for i in env.pop_infos():
                if on[i["env"]]: win[i["env"]] = i["win"]; on[i["env"]] = i["win"] < 0
            surv[term & (win == 0) & (t < hot + 15)] = 0; on &= ~(term & (win == 0))
            if not on.any(): break
        for j in range(B): s = slice(j * K * REP, (j + 1) * K * REP); out.append((M[b + j]["lag"], win[s].reshape(K, REP), surv[s].reshape(K, REP)))
    return opp, out
if __name__ == "__main__":
    J = [(sys.argv[1], int(sys.argv[2]), o, 40 + k) for o in sys.argv[3:] for k in range(2)]
    with get_context("spawn").Pool(len(J)) as P: R = P.map(go, J, chunksize=1)
    for o in sys.argv[3:]:
        m = [x for r in R if r[0] == o for x in r[1]]; lag = np.array([x[0] for x in m]); W, S = np.array([x[1] for x in m]), np.array([x[2] for x in m]); never = W[:, 0].sum(1) == 0
        print(f"\nvs {o}: {len(m)} deaths, restarted {np.median(lag):.2f} s before (median), {REP} tries each; the net itself never wins from {never.mean():.0%} of them")
        for k, (n, _, _) in enumerate(ARM):
            sh = " ".join(f"{lo}-{hi}s {W[(lag >= lo) & (lag < hi), k].mean():.0%}" for lo, hi in ((.3, .7), (.7, 1.3), (1.3, 2.1)) if ((lag >= lo) & (lag < hi)).any())
            print(f"   {n:20s} outlives that death {S[:, k].mean():.0%} | wins {W[:, k].mean():.0%} +-{(W[:, k] - W[:, 0]).mean(1).std() / len(m) ** .5:.0%} ({sh}) | of the never-won: a win in at least one try {(W[never, k].sum(1) > 0).mean():.0%}, wins per try {W[never, k].mean():.1%}")
