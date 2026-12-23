# D128: what could knowing the own throw button be worth? Same rounds with and without letting a dead button go for the net. deadbtn.py STEPS CK [CK ..]
import sys, numpy as np, torch
from multiprocessing import get_context
def go(a):
    ck, opp, help_, steps, seed = a; N = 48; torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    from allen_bot.preflight import _duel
    from allen_bot.recall import RecallTracker
    env, p = _duel(ck, opp, N); tr = RecallTracker(N, 1 / 30); wh = np.full((N, 2), 32, np.float32); W = []; c = np.zeros(5)
    with torch.no_grad():
        for _ in range(steps):
            x = np.stack([torch.multinomial(torch.softmax(l, -1), 1)[:, 0].numpy() for l in p.actor_logits(torch.from_numpy(np.array(env.learner_obs())))], -1)
            d, live = tr.dead.copy(), env.alive[:, 0].copy(); hand = env.obs[:, 0, 6] > .5
            c += [live.sum(), (live & d).sum(), (live & d & (x[:, 1] > 0)).sum(), (live & (tr.t_rec > .22)).sum(), (live & d & hand & (x[:, 1] > 0)).sum()]
            if help_: x[d, 1] = 0
            env.step(x); tr.update(env.obs[:, 0], env.throw_held, wh, env.alive[:, 0]); tr.reset(env.ended); W += [i["win"] for i in env.pop_infos()]
    return ck, opp, help_, W, c
if __name__ == "__main__":
    J = [(c, o, h, int(sys.argv[1]), s) for c in sys.argv[2:] for o in ("juker", "aimbot:1.0:recall") for h in (0, 1) for s in (3, 4)]; R = {}
    with get_context("spawn").Pool(4) as P:
        for ck, o, h, W, c in P.imap_unordered(go, J, chunksize=1):
            r = R.setdefault((ck.split("/")[-2], o, h), [[], np.zeros(5)]); r[0] += W; r[1] += c
    for (n, o, h), (W, c) in sorted(R.items()):
        print(f"{n:7s} vs {o:18s} {'dead button let go' if h else 'as it plays      '} win {np.mean(W):.3f} (n {len(W)}, +-{1.96 * np.std(W) / len(W) ** .5:.3f}) | button dead {c[1] / c[0]:.1%} of the time, pressed on {c[2] / c[0]:.1%} (disc in hand {c[4] / c[0]:.1%}), recalling {c[3] / c[0]:.1%}")
    print("ALLDONE")
