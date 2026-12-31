"""D285: how much of "this place is better" is only this enemy's exact next move? The same moments, every place under 4 sets of dice, once with enemies that always play their likeliest move (as in every exam),
once with enemies that draw from their odds in the copies. python placevary.py OUT PROCS PAUSES | show OUT"""
import os, sys, time
os.environ["BFU_SERIAL"] = "1"; os.environ["ALLEN_ARENAS"] = "rooms,maze,enclosed,square,temple,pinball"; os.environ["ALLEN_KEPT"] = "1"
import multiprocessing
from pathlib import Path
H = Path.home() / "src/bfu-places"; L_ = Path.home() / ".bfu/league"; DICE, STEPS, G = 4, 60, .998
FOES = "PC_s55 ALW_1 SK_118 GA_far RW_46 WT_far RE_few C1 SA_116 GO_far CT_many MFCO RW_4 GP_far RR_3 N1".split()
def go(a):
    net, seed, pauses, out = a
    import numpy as np, torch
    from allen_bot.lstm import Runner; from allen_bot.policy import AllenPolicy; from allen_bot.preflight import _duel; from allen_bot.rewind import copies, dice, play_on, shared
    from allen_bot.goals import N_GOALS
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    f = np.random.default_rng(seed).permutation(FOES)[:8]; each = 12; N = 96; path = str(H / "nets/std" / net) + ".pt"; env, p = _duel(path, [str(L_ / f"{x}.pt") for x in f], N, seed, each=each); P = env.privileged_obs()
    judge = AllenPolicy.from_checkpoint(path, obs_dim=env.obs_dim, critic_priv_dim=P.shape[-1]).eval(); run = Runner(p, N); look = lambda: torch.from_numpy(np.array(env.learner_obs())); R = []; t0 = time.time(); K = N_GOALS
    for pause in range(pauses):
        with torch.no_grad():
            for _ in range(45 + 30 * (pause == 0)):
                L = run.logits(look()); env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended); env.pop_infos()
            o = look(); L = run.logits(o)
        ok = L[1].numpy() > -1e6; Q = shared((2, DICE, K, N)); at = shared((2, DICE, K, N, 2))
        def one(v, d, k):
            for n in env.pool.nets: n.draws = bool(v)
            def see(_, earned, over):
                with torch.no_grad(): w = judge.get_value(look(), priv=torch.from_numpy(np.array(env.privileged_obs()))).numpy()
                Q[v, d, k] = earned + np.where(over | ~np.asarray(env.current_alive()), 0, w * G ** STEPS)
            dice(env, 77 + 13 * d + 1000 * pause); play_on(env, run, L, np.where(ok[:, k], k, -1), STEPS, G, (STEPS,), see, True)
        copies([lambda v=v, d=d, k=k: one(v, d, k) for v in (0, 1) for d in range(DICE) for k in range(K)])
        live = env.alive[:, 0]; R.append((np.array(Q)[..., live], ok[live], o.numpy()[live].astype(np.float16), L[1].numpy()[live])); np.savez(out, Q=np.concatenate([r[0] for r in R], 3), ok=np.concatenate([r[1] for r in R]), o=np.concatenate([r[2] for r in R]), l=np.concatenate([r[3] for r in R]))
        print(net, f"pause {pause}: {sum(r[0].shape[3] for r in R)} moments, {time.time() - t0:.0f} s", flush=True)
def show(d):
    import numpy as np
    F = [np.load(f) for f in sorted(Path(d).glob("*.npz"))]; Q = np.concatenate([f["Q"] for f in F], 3); ok = np.concatenate([f["ok"] for f in F]); n = Q.shape[3]; print(n, "moments")
    C = np.where(ok.T[None, None], Q, np.nan); C = C - np.nanmean(C, 2, keepdims=True); b = np.random.default_rng(0).integers(0, n, (300, n))
    def cov(a, i, b_, j):  # agreement of a die of one kind with a die of the other, per moment
        return np.nansum(C[a, i] * C[b_, j], 0)
    m = ok.sum(1); var = [np.nansum(C[v] ** 2, 1).mean(0) for v in (0, 1)]; pr = [(i, j) for i in range(DICE) for j in range(i)]
    within = [np.mean([cov(v, i, v, j) for i, j in pr], 0) for v in (0, 1)]; cross = np.mean([cov(0, i, 1, j) for i in range(DICE) for j in range(DICE) if i != j], 0)
    for name, x, y in (("enemies that always react the same", within[0], var[0]), ("enemies that vary", within[1], var[1]), ("what holds against both", cross, (var[0] * 1.0 + var[1]) / 2)):
        s = [x[q].sum() / y[q].sum() for q in b]; print(f"  {name:36s} true share of one rating {x.sum() / y.sum():6.1%} ({np.percentile(s, 2.5):.1%} to {np.percentile(s, 97.5):.1%}); true spread between places {max(x.sum() / m.sum(), 0) ** .5:.3f}")
    q = np.where(ok.T[None, None], Q, -np.inf)
    for v, w, name in ((0, 0, "picked and scored: same enemy moves"), (1, 1, "picked and scored: enemies that vary"), (0, 1, "picked with the same, scored with varying")):
        g = []
        for e in range(DICE): o = [x for x in range(DICE) if x != e]; k = q[v][o].mean(0).argmax(0); g.append(Q[w, e][k, np.arange(n)] - np.nanmean(np.where(ok.T, Q[w, e], np.nan), 0))
        g = np.mean(g, 0); print(f"  {name:44s} best of three dice wins {g.mean():+.4f} +- {1.96 * g.std() / n ** .5:.4f} over the average place")
if __name__ == "__main__":
    if sys.argv[1] == "show": show(Path(sys.argv[2]).expanduser())
    else:
        out = Path(sys.argv[1]).expanduser(); out.mkdir(parents=True, exist_ok=True); J = [(n, 150 + 10 * k, int(sys.argv[3]), str(out / f"{n}.npz")) for k, n in enumerate(("NT_7", "NL_7", "NT_8", "NL_8"))]
        with multiprocessing.get_context("spawn").Pool(int(sys.argv[2]), maxtasksperchild=1) as P: P.map(go, J, 1)
        show(out)
