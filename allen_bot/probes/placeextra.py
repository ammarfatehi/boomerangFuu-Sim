"""D285: plays the recorded matches again without the copies (same dice: the inputs must come out the same) and keeps what the recordings left out: his own memory, what the judge sees of the enemy, the enemy's memory.
python placeextra.py SET PROCS -> DIR/extra/SET_NAME.npz"""
import os, sys, time
os.environ["BFU_SERIAL"] = "1"; os.environ["ALLEN_ARENAS"] = "rooms,maze,enclosed,square,temple,pinball"; os.environ["ALLEN_KEPT"] = "1"
for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"): os.environ.setdefault(k, "1")
from pathlib import Path
D = Path.home() / "src/bfu-places"
def go(j):
    import numpy as np, torch
    from allen_bot.lstm import Runner; from allen_bot.preflight import _duel; from allen_bot.placerec import EACH, GAP, PAUSES
    out, net, foes, seed, tries = j; was = np.load(out); f = D / "extra" / f"{Path(out).parent.name}_{Path(out).name}"
    if f.exists(): return f.name, "there"
    t0 = time.time(); torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    N = EACH * len(foes); env, p = _duel(net, foes, N, seed, each=EACH); P = env.privileged_obs(); from allen_bot.policy import AllenPolicy; AllenPolicy.from_checkpoint(net, obs_dim=env.obs_dim, critic_priv_dim=P.shape[-1]).eval(); run = Runner(p, N); look = lambda: torch.from_numpy(np.array(env.learner_obs())); R = []; at = 0
    for pause in range(PAUSES):
        with torch.no_grad():
            for _ in range(GAP + 30 * (pause == 0)):
                L = run.logits(look()); env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended); env.pop_infos()
            o = look(); before = run.state.clone(); L = run.logits(o)
        l = L[1].numpy(); use = env.alive[:, 0] & ((l > -1e6).sum(1) > 1); n = int(use.sum()); o16 = o.numpy()[use].astype(np.float16)
        if not np.array_equal(o16, was["o"][at:at + n]): return f.name, f"NOT THE SAME in pause {pause}: {np.abs(o16 - was['o'][at:at + n]).max() if len(was['o'][at:at + n]) == n else 'other moments'}"
        at += n; mem = {int(i): m for i, m in enumerate(env.pool.mem.get(id(x)) for x in env.pool.nets)}; w = max((m.shape[-1] for m in mem.values() if m is not None), default=1); em = np.zeros((N, w), np.float32)
        for i, m in mem.items():
            if m is not None: r = np.arange(N) // EACH == i; em[r, :m.shape[-1]] = m[0].numpy()[r] if m.shape[1] == N else 0
        with torch.no_grad(): p_ = np.array(env.privileged_obs())
        R.append((run.state.numpy().transpose(1, 0, 2).reshape(N, -1)[use].astype(np.float16), p_[use].astype(np.float16), em[use].astype(np.float16), L[0].numpy()[use].clip(-1e4).astype(np.float16)))
    if at != len(was["o"]): return f.name, "other number of moments"
    f.parent.mkdir(exist_ok=True); np.savez(str(f) + ".part.npz", st=np.concatenate([r[0] for r in R]), pv=np.concatenate([r[1] for r in R]), em=np.concatenate([r[2] for r in R]), mv=np.concatenate([r[3] for r in R])); os.replace(str(f) + ".part.npz", f)
    return f.name, f"same inputs, {at} moments, {time.time() - t0:.0f} s"
if __name__ == "__main__":
    import multiprocessing
    from allen_bot.placerec import jobs
    J = [j for j in jobs(D, [sys.argv[1]]) if Path(j[0]).exists()]; print(len(J), "files", flush=True)
    with multiprocessing.get_context("spawn").Pool(int(sys.argv[2])) as P:
        for x in P.imap_unordered(go, J[:int(sys.argv[3])] if len(sys.argv) > 3 else J): print(*x, flush=True)
