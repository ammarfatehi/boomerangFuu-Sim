"""D285: is the best place still the best a moment later? The same match, every place under 3 sets of dice, now and 3, 6 and 15 decisions later (.1, .2, .5 s). python placelater.py OUT PROCS PAUSES | show OUT"""
import os, sys, time
os.environ["BFU_SERIAL"] = "1"; os.environ["ALLEN_ARENAS"] = "rooms,maze,enclosed,square,temple,pinball"; os.environ["ALLEN_KEPT"] = "1"
import multiprocessing
from pathlib import Path
H = Path.home() / "src/bfu-places"; L_ = Path.home() / ".bfu/league"; DICE, STEPS, G = 3, 60, .998; LATER = (0, 3, 6, 15)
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
        Qs, oks, alive = [], [], np.ones(N, bool); gone = np.zeros(N, bool); first = env.alive[:, 0].copy()
        for w, late in enumerate(LATER):
            with torch.no_grad():
                for _ in range(late - (LATER[w - 1] if w else 0)):
                    env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); gone |= env.ended; run.reset(env.ended); env.pop_infos(); L = run.logits(look())
            ok = L[1].numpy() > -1e6; Q = shared((DICE, K, N))
            def one(d, k):
                def see(_, earned, over):
                    with torch.no_grad(): v = judge.get_value(look(), priv=torch.from_numpy(np.array(env.privileged_obs()))).numpy()
                    Q[d, k] = earned + np.where(over | ~np.asarray(env.current_alive()), 0, v * G ** STEPS)
                dice(env, 77 + 13 * d + 1000 * pause + 100 * w); play_on(env, run, L, np.where(ok[:, k], k, -1), STEPS, G, (STEPS,), see, True)
            copies([lambda d=d, k=k: one(d, k) for d in range(DICE) for k in range(K)]); Qs.append(np.array(Q)); oks.append(ok)
        live = first & env.alive[:, 0] & ~gone; R.append((np.stack(Qs)[..., live], np.stack(oks)[:, live])); np.savez(out, Q=np.concatenate([r[0] for r in R], 3), ok=np.concatenate([r[1] for r in R], 1))
        print(net, f"pause {pause}: {sum(r[0].shape[3] for r in R)} moments, {time.time() - t0:.0f} s", flush=True)
def show(d):
    import numpy as np
    F = [np.load(f) for f in sorted(Path(d).glob("*.npz"))]; Q = np.concatenate([f["Q"] for f in F], 3); ok = np.concatenate([f["ok"] for f in F], 1).all(0); n = Q.shape[3]; print(n, "moments in which he lives through the half second")
    C = np.where(ok.T[None, None], Q, np.nan); C = C - np.nanmean(C, 2, keepdims=True); b = np.random.default_rng(0).integers(0, n, (300, n)); base = None
    for w, late in enumerate(LATER):
        c = np.mean([np.nansum(C[0, i] * C[w, j], 0) for i in range(DICE) for j in range(DICE) if i != j], 0); base = c if w == 0 else base; s = [c[q].sum() / base[q].sum() for q in b]
        q = np.where(ok.T, np.nanmean(C[0], 0), -np.inf) if w else None
        g = [] 
        for e in range(DICE): x = np.where(ok.T, np.nanmean(C[0][[y for y in range(DICE) if y != e]], 0), -np.inf).argmax(0); g.append(C[w, e][x, np.arange(n)])
        g = np.mean(g, 0); print(f"  {late / 30:.1f} s later: {c.sum() / base.sum():.0%} of what makes a place good is still true ({np.percentile(s, 2.5):.0%} to {np.percentile(s, 97.5):.0%}); the place picked at first is worth {g.mean():+.4f} +- {1.96 * g.std() / n ** .5:.4f}")
if __name__ == "__main__":
    if sys.argv[1] == "show": show(Path(sys.argv[2]).expanduser())
    else:
        out = Path(sys.argv[1]).expanduser(); out.mkdir(parents=True, exist_ok=True); J = [(n, 250 + 10 * k, int(sys.argv[3]), str(out / f"{n}.npz")) for k, n in enumerate(("NT_7", "NL_7", "NT_8", "NL_8"))]
        with multiprocessing.get_context("spawn").Pool(int(sys.argv[2]), maxtasksperchild=1) as P: P.map(go, J, 1)
        show(out)
