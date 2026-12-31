"""D186 (Allen: "score the advantage directly by rewinding the simulator", "shouldn't the main net just be the move rater?")
Stop N running duels, copy the process once per try (os.fork: simulator, both bots, their memories), make another move in each copy, play on for a
moment, and let the judge of the training (the critic) say what the place it led to is worth:  rating = what was earned on the way + judge at the end.
All tries of a moment have the same dice, other dice than the real round will have. The simulator needs BFU_SERIAL=1 (no helper threads in a copy).

  BFU_SERIAL=1 [PLACES=1] python -m allen_bot.rewind check OUT.npz NET.pt OPP SEED [PAUSES=2]    do the best-rated moves really win more? NET.pt with its critic
  python -m allen_bot.rewind show OUT.npz ..."""
from __future__ import annotations

import mmap
import os
import sys
import time

import numpy as np
import torch

from allen_bot.menu import KIND, MOVES, N_MOVES

HOLD = np.array([{"walk": 4, "stand": 4, "charge": 4, "recall": 4}.get(k, 1) for k, _ in MOVES])  # decisions a move is kept up, then the net plays (as D163)
TRIES, LIKELY = 8, 3
PLACE_FOR = 30  # 1 s


def shared(shape, dtype=np.float32) -> np.ndarray:
    """An array that copies of this process write into."""
    return np.frombuffer(mmap.mmap(-1, max(int(np.prod(shape)) * np.dtype(dtype).itemsize, 1)), dtype).reshape(shape)


def tries(logits: np.ndarray, rng, k: int = TRIES, likely: int = LIKELY) -> np.ndarray:
    """(n, moves) -> (n, k): the net's likeliest open moves, then other open ones at random; -1 where there are no more."""
    ok = logits > -1e6
    key = np.where(ok, rng.random(logits.shape), -1.0)
    top = np.argsort(-np.where(ok, logits, -np.inf), 1)[:, :likely]
    np.put_along_axis(key, top, np.where(np.take_along_axis(ok, top, 1), 3.0 - np.arange(likely) * .1, -1.0), 1)
    m = np.argsort(-key, 1)[:, :k]
    return np.where(np.take_along_axis(key, m, 1) >= 0, m, -1)


def dice(env, seed: int) -> None:
    torch.manual_seed(seed); env.pool.rng = np.random.default_rng(seed + 5); env.rng = np.random.default_rng(seed + 6)
    for i, b in enumerate([*env.aimbots, *(env.mick.bots.values() if env.mick is not None else ())]):  # scripted enemies too, but not those that Rust plays
        if hasattr(b, "rng"): b.rng = np.random.default_rng([seed, i])


@torch.no_grad()
def play_on(env, run, L, move, steps, gamma, marks=(), see=None, place=False):
    """In a copy: move (n,) first (-1 = the net's own choice), then the net; place: the same for the places (auto router), kept up for PLACE_FOR. -> earned (n,), over (n,), won (n,; nan = not over). see(i, earned, over): at marks"""
    n = len(move); earned, over, won, g = np.zeros(n, np.float32), np.zeros(n, bool), np.full(n, np.nan), 1.0; i = np.arange(n)
    for t in range(steps):
        a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)
        c = int(place); f = (move >= 0) & (t < (PLACE_FOR if place else HOLD[move])) & ~over; f &= L[c].numpy()[i, move] > -1e6; a[f, c] = move[f]
        r = env.step(a)[1]; earned += np.where(over, 0, g * r); g *= gamma
        for x in env.pop_infos():
            if np.isnan(won[x["env"]]): won[x["env"]] = .5 if x["draw"] else float(x["win"])
        over |= env.ended; run.reset(env.ended)
        if t + 1 in marks: see(marks.index(t + 1), earned, over)
        if t + 1 == steps or over.all():
            for j, m in enumerate(marks):
                if m > t + 1: see(j, earned, over)
            break
        L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
    return earned, over, won


def copies(jobs, at_once: int = 1) -> None:
    """Each job in a copy of this process; they leave their results in shared arrays."""
    left = []
    def wait():
        assert os.waitpid(left.pop(0), 0)[1] == 0, "a copy failed"
    for job in jobs:
        pid = os.fork()
        if not pid:
            try:
                job(); os._exit(0)
            except BaseException:
                import traceback; traceback.print_exc(); sys.stderr.flush()
            finally:
                os._exit(1)
        left.append(pid)
        if len(left) >= at_once: wait()
    while left: wait()


# --- in the training (--rewind)
STEPS, TEMP, KEEP_LAST, BATCH = 30, 0.25, 8, 64  # 1 s ahead; how much .25 in rating pulls (x e); moments of so many rewinds stay in use; rows per step


def rate_now(env, run, obs, out: dict, seed: int, gamma: float) -> None:
    """In a rollout worker, between two rollouts: out[..] (tries, n, ..) are shared arrays. Nothing here changes the real game or his memory."""
    out["r_state"][0][:] = run.state.numpy()
    with torch.no_grad():
        L = run.logits(torch.from_numpy(obs))  # moves the memory on, as play_on expects: put back below
    state, run.state = run.state, None
    try:
        M = tries(L[0].numpy(), np.random.default_rng(seed)); out["r_move"][:] = M.T; out["r_first"][0] = obs; out["r_live"][0] = env.current_alive()
        def one(k):
            def see(_, earned, over): out["r_obs"][k], out["r_priv"][k], out["r_rew"][k], out["r_over"][k] = env.learner_obs(), env.privileged_obs(), earned, over | ~np.asarray(env.current_alive())  # dead is worth 0, as in training: the critic never saw such a row
            run.state = state.clone(); dice(env, seed); play_on(env, run, L, M[:, k], STEPS, gamma, (STEPS,), see)
        copies([lambda k=k: one(k) for k in range(TRIES)])
    finally:
        run.state = torch.from_numpy(out["r_state"][0].copy())


def buffers(B: int, obs_dim: int, priv_dim: int, mem_w: int) -> dict:
    f, k = np.float32, TRIES
    return {"r_state": ((1, 2, B, mem_w), f), "r_first": ((1, B, obs_dim), f), "r_live": ((1, B), np.bool_), "r_move": ((k, B), np.int64), "r_obs": ((k, B, obs_dim), f),
            "r_priv": ((k, B, priv_dim), f), "r_rew": ((k, B), f), "r_over": ((k, B), np.bool_)}


class Rated:
    """The moments that were rated last, and the pull: among the moves tried there, towards old odds x exp(rating / TEMP), as a distance between
    log odds. One rating is mostly luck: here luck averages out; in the cross entropy of the first version it lifted rare moves (D186, ratefix.py)."""

    def __init__(self):
        self.past: list[dict] = []

    @torch.no_grad()
    def add(self, policy, roll: dict, gamma: float) -> dict:
        dev = next(policy.parameters()).device; T = lambda k: torch.from_numpy(np.array(roll[k])).to(dev); K, B = roll["r_move"].shape
        V = torch.stack([policy.get_value(T("r_obs")[k], priv=T("r_priv")[k]) for k in range(K)])
        q = T("r_rew") + torch.where(T("r_over"), 0., V * gamma ** STEPS); m = T("r_move"); ok = m >= 0; use = T("r_live")[0] & (ok.sum(0) > 1)
        obs, st = T("r_first")[0], T("r_state")[0]; z = policy.step(obs, st)[0][0]; lp = self._among(z, m.T, ok.T)
        a = torch.where(ok, q, 0.).T; a = a - (lp.exp() * a).sum(1, keepdim=True); goal = torch.where(ok.T, z.gather(1, m.T.clamp(min=0)) + a / TEMP, 0.)
        even = ok.T / ok.T.sum(1, keepdim=True).clamp(min=1); best = torch.where(ok.T, a, -9.).max(1).values
        self.past = (self.past + [dict(obs=obs[use], st=st[:, use], m=m.T[use], ok=ok.T[use], goal=goal[use])])[-KEEP_LAST:]
        s = lambda x: float(x[use].mean()) if bool(use.any()) else 0.0
        # on moments nobody has learned from yet: how much better the net's own odds are than even odds, and what is left to the best try
        return {"moments": int(use.sum()), "over_even": s((-(even * a).sum(1))), "best_left": s(best)}

    @staticmethod
    def _among(logits, m, ok):
        return torch.log_softmax(logits.gather(1, m.clamp(min=0)).masked_fill(~ok, -1e9), 1)

    def loss(self, policy):
        n = [len(p["m"]) for p in self.past]
        if not sum(n):
            return None
        p = self.past[int(torch.multinomial(torch.tensor(n, dtype=torch.float), 1))]; i = torch.randint(len(p["m"]), (BATCH,), device=p["m"].device)
        ok = p["ok"][i]; d = torch.where(ok, policy.step(p["obs"][i], p["st"][:, i])[0][0].gather(1, p["m"][i].clamp(min=0)) - p["goal"][i], 0.)
        d = torch.where(ok, d - d.sum(1, keepdim=True) / ok.sum(1, keepdim=True), 0.)
        return (d * d).sum(1).mean() / 2


AT = (30, 60, 90) if os.environ.get("PLACES") else (15, 30, 60)


def check(out, net, opp, seed, pauses=2, N=64, rounds=8, long=240, place=False):
    """For each horizon of AT: the best-rated of TRIES moves against the net's own play, both played out with fresh dice."""
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.policy import AllenPolicy
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    env, p = _duel(net, opp, N, seed, flip=0); P = env.privileged_obs(); sd = torch.load(net, map_location="cpu", weights_only=True)
    full = AllenPolicy.from_checkpoint(sd, obs_dim=env.obs_dim, critic_priv_dim=P.shape[-1]).eval(); assert any(k.startswith("critic_enc.") for k in sd), "no critic in this file"
    run, rng, R, D, gamma = Runner(p, N), np.random.default_rng(seed), [], np.array(env.learner_obs()).shape[-1], .998
    for pause in range(pauses):
        with torch.no_grad():
            for _ in range(75):
                L = run.logits(torch.from_numpy(np.array(env.learner_obs()))); env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended); env.pop_infos()
            L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
        live = env.alive[:, 0].copy(); lg = L[int(place)].numpy().copy(); M = np.concatenate([np.full((N, 1), -1), tries(lg, rng, lg.shape[1] if place else TRIES)], 1); K = M.shape[1]; t0 = time.time()
        o, q, e, ov = shared((K, 3, N, D)), shared((K, 3, N, P.shape[-1])), shared((K, 3, N)), shared((K, 3, N), np.bool_)
        def rate(k):
            def see(i, earned, over): o[k, i], q[k, i], e[k, i], ov[k, i] = env.learner_obs(), env.privileged_obs(), earned, over | ~np.asarray(env.current_alive())
            dice(env, 1000 * pause + 7); play_on(env, run, L, M[:, k], max(AT), gamma, AT, see, place)
        copies([lambda k=k: rate(k) for k in range(K)])
        with torch.no_grad(): V = torch.cat([full.get_value(torch.from_numpy(o[k].reshape(3 * N, D).copy()), priv=torch.from_numpy(q[k].reshape(3 * N, -1).copy())) for k in range(K)]).numpy().reshape(K, 3, N)
        Q = e + np.where(ov, 0, V * gamma ** np.array(AT)[None, :, None]); Q[:, :, :] = np.where((M.T[:, None] < 0) & (np.arange(K) > 0)[:, None, None], np.nan, Q); t1 = time.time()
        pick = np.stack([M[np.arange(N), 1 + np.nanargmax(Q[1:, i], 0)] for i in range(3)]); W = shared((rounds, 4, N))
        def out_(r, j): dice(env, 50000 + 1000 * pause + r); w = play_on(env, run, L, np.full(N, -1) if j == 0 else pick[j - 1], long, gamma, place=place)[2]; W[r, j] = np.where(np.isnan(w), .5, w)
        copies([lambda r=r, j=j: out_(r, j) for r in range(rounds) for j in range(4)])
        R.append(dict(Q=Q.transpose(2, 0, 1)[live], M=M[live], W=np.array(W).transpose(2, 0, 1)[live], pick=pick.T[live], p=torch.softmax(L[int(place)], -1).numpy()[np.arange(N)[:, None], pick.T][live]))
        np.savez(out, **{k: np.concatenate([r[k] for r in R]) for k in R[0]}); print(f"{opp[-26:]} pause {pause}: {live.sum()} moments, rated in {t1 - t0:.0f} s, played out in {time.time() - t1:.0f} s", flush=True)


def noise(net, opp, seed, dices=6, N=64, steps=None):
    """How much of one rating is luck? The same moments and tries, rated with other dice. Prints the spread of luck and of real differences, and what
    old odds x exp(rating / TEMP) does to a move that is really no better than the others: with luck in the rating it goes up, the more so the rarer it is."""
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.policy import AllenPolicy
    steps = steps or STEPS; torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    env, p = _duel(net, opp, N, seed, flip=0); P = env.privileged_obs(); full = AllenPolicy.from_checkpoint(net, obs_dim=env.obs_dim, critic_priv_dim=P.shape[-1]).eval(); run = Runner(p, N)
    with torch.no_grad():
        for _ in range(75):
            L = run.logits(torch.from_numpy(np.array(env.learner_obs()))); env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended); env.pop_infos()
        L = run.logits(torch.from_numpy(np.array(env.learner_obs())))
    live = env.alive[:, 0].copy(); M = tries(L[0].numpy(), np.random.default_rng(seed)); Q = shared((dices, TRIES, N))
    def one(d, k):
        def see(_, earned, over):
            with torch.no_grad(): v = full.get_value(torch.from_numpy(np.array(env.learner_obs())), priv=torch.from_numpy(np.array(env.privileged_obs()))).numpy()
            Q[d, k] = earned + np.where(over | ~np.asarray(env.current_alive()), 0, v * .998 ** steps)
        dice(env, 77 + 13 * d); play_on(env, run, L, M[:, k], steps, .998, (steps,), see)
    copies([lambda d=d, k=k: one(d, k) for d in range(dices) for k in range(TRIES)])
    ok = live & (M >= 0).all(1); q = np.array(Q)[:, :, ok]; pi = torch.softmax(torch.from_numpy(np.take_along_axis(L[0].numpy(), np.maximum(M, 0), 1)[ok]), -1).numpy().T
    a = q - (pi * q).sum(1, keepdims=True); luck = a.var(0, ddof=1).mean(); real = max(a.mean(0).var(0, ddof=1).mean() - luck / dices, 0)
    rare = pi < .02; pull = lambda x, t: pi * np.exp(x / t) / (pi * np.exp(x / t)).sum(-2, keepdims=True); one_, all_ = pull(a, TEMP).mean(0), pull(a.mean(0), TEMP)
    print(f"{opp[-24:]} {steps} decisions, {ok.sum()} moments: luck {luck ** .5:.3f}, real {real ** .5:.3f}, one rating is {real / (real + luck):.0%} real | tries the net gives under 2%: odds x{one_[rare].mean() / pi[rare].mean():.2f} from single ratings, x{all_[rare].mean() / pi[rare].mean():.2f} from the mean of {dices}", flush=True)


def noise_places(net, opp, seed, dices=5, N=64, steps=60):
    """D187: how much of a place's rating is luck, and what is the best place worth when the pick and the score come from different dice?"""
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.policy import AllenPolicy
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    env, p = _duel(net, opp, N, seed, flip=0); P = env.privileged_obs(); full = AllenPolicy.from_checkpoint(net, obs_dim=env.obs_dim, critic_priv_dim=P.shape[-1]).eval(); run = Runner(p, N); look = lambda: torch.from_numpy(np.array(env.learner_obs()))
    with torch.no_grad():
        for _ in range(75):
            L = run.logits(look()); env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended); env.pop_infos()
        L = run.logits(look())
    live = env.alive[:, 0].copy(); M = tries(L[1].numpy(), np.random.default_rng(seed), L[1].shape[1]); K = M.shape[1]; Q = shared((dices, K, N))
    def one(d, k):
        def see(_, earned, over):
            with torch.no_grad(): v = full.get_value(look(), priv=torch.from_numpy(np.array(env.privileged_obs()))).numpy()
            Q[d, k] = earned + np.where(over | ~np.asarray(env.current_alive()), 0, v * .998 ** steps)
        dice(env, 77 + 13 * d); play_on(env, run, L, M[:, k], steps, .998, (steps,), see, True)
    copies([lambda d=d, k=k: one(d, k) for d in range(dices) for k in range(K)])
    use = live & ((M >= 0).sum(1) > 1); q = np.where((M >= 0).T[None], np.array(Q), np.nan)[:, :, use]; pi = torch.softmax(torch.from_numpy(np.where(M >= 0, np.take_along_axis(L[1].numpy(), np.maximum(M, 0), 1), -1e9)[use]), -1).numpy().T
    a = q - np.nanmean(q, 1, keepdims=True); luck = np.nanmean(a.var(0, ddof=1)); real = max(np.nanmean(np.nanvar(a.mean(0), 0, ddof=1)) - luck / dices, 0); own = np.nansum(pi * np.nan_to_num(q), 1); n = q.shape[2]
    def pick(on, by):  # best place by the mean of some dice, scored by the others
        at = np.nanargmax(np.nanmean(q[by], 0), 0); g = q[on][:, at, np.arange(n)].mean(0) - own[on].mean(0); return g
    import warnings; warnings.simplefilter("ignore", RuntimeWarning); g1 = np.mean([pick([e for e in range(dices) if e != d], [d]) for d in range(dices)], 0); g4 = np.mean([pick([d], [e for e in range(dices) if e != d]) for d in range(dices)], 0)
    print(f"{opp[-24:]} places, {n} moments: luck {luck ** .5:.3f}, real {real ** .5:.3f}, one rating is {real / (real + luck):.0%} real | best place, picked by 1 set of dice: {g1.mean():+.3f} +- {1.96 * g1.std() / n ** .5:.3f}, by {dices - 1}: {g4.mean():+.3f} +- {1.96 * g4.std() / n ** .5:.3f}", flush=True)


def collect(out, net, opp, seed, secs, N=64, place=False):
    STEPS = 60 if place else 30  # D185: places show after 2 s
    """Rated moments to learn from offline (ratefix.py): what the net saw, its memory, the tries and their ratings, one set of dice each."""
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.policy import AllenPolicy
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    env, p = _duel(net, opp, N, seed, flip=0); P = env.privileged_obs(); full = AllenPolicy.from_checkpoint(net, obs_dim=env.obs_dim, critic_priv_dim=P.shape[-1]).eval(); run, rng = Runner(p, N), np.random.default_rng(seed); R, t0, k_ = [], time.time(), 0
    look = lambda: torch.from_numpy(np.array(env.learner_obs()))
    while time.time() - t0 < secs:
        with torch.no_grad():
            for _ in range(45):
                L = run.logits(look()); env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended); env.pop_infos()
            o, st, pv = look(), run.state.clone(), np.array(env.privileged_obs(), np.float32); L = run.logits(o)
        M = tries(L[int(place)].numpy(), rng, L[1].shape[1] if place else TRIES); K = M.shape[1]; Q = shared((K, N)); k_ += 1
        def one(k):
            def see(_, earned, over):
                with torch.no_grad(): v = full.get_value(look(), priv=torch.from_numpy(np.array(env.privileged_obs()))).numpy()
                Q[k] = earned + np.where(over | ~np.asarray(env.current_alive()), 0, v * .998 ** STEPS)
            dice(env, 1000 * seed + k_); play_on(env, run, L, M[:, k], STEPS, .998, (STEPS,), see, place)
        copies([lambda k=k: one(k) for k in range(K)])
        use = env.alive[:, 0] & ((M >= 0).sum(1) > 1); R.append(dict(o=o.numpy()[use].astype(np.float32), st=st.numpy().transpose(1, 0, 2)[use], m=M[use], q=np.array(Q).T[use], l=L[int(place)].numpy()[use].clip(-1e8), pv=pv[use]))
    np.savez(out, **{k: np.concatenate([r[k] for r in R]) for k in R[0]}); print(f"{opp[-26:]} seed {seed}: {sum(len(r['m']) for r in R)} moments in {time.time() - t0:.0f} s", flush=True)


def show(files):
    ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    D = [(f, np.load(f)) for f in files]
    print("opponent | moments | own play wins | looked ahead: gain of the best-rated move, everywhere / where it promises .1 more than own play (share of moments)")
    for name, S in [(os.path.basename(f), [d]) for f, d in D] + [("ALL", [d for _, d in D])]:
        W, Q, pk = (np.concatenate([d[k] for d in S]) for k in ("W", "Q", "pick")); w = W.mean(1); s = f"{name} | {len(w)} | {w[:, 0].mean():.3f}"
        for i, h in enumerate(AT):
            g = w[:, 1 + i] - w[:, 0]; b = np.nanmax(Q[:, 1:, i], 1) - Q[:, 0, i] > .1; s += f" | {h / 30:.1f} s: {g.mean():+.3f} +- {ci(g):.3f} / {g[b].mean():+.3f} +- {ci(g[b]):.3f} ({b.mean():.0%})"
        print(s)
    if os.environ.get("PLACES"):
        from allen_bot.goals import GOALS
        for i, h in enumerate(AT): print(f"{h / 30:.1f} s picks:", {k: int((pk[:, i] == j).sum()) for j, k in enumerate(GOALS)})
        return
    for i, h in enumerate(AT): print(f"{h / 30:.1f} s picks:", {k: int((KIND[pk[:, i]] == j).sum()) for j, k in enumerate(("walk", "stand", "dash", "slash", "throw", "charge", "recall"))})


if __name__ == "__main__":
    a = sys.argv[1:]
    show(a[1:]) if a[0] == "show" else noise_places(*a[1:3], int(a[3])) if a[0] == "noise_places" else collect(*a[1:4], int(a[4]), float(a[5]), place=bool(os.environ.get("PLACES"))) if a[0] == "collect" else noise(*a[1:3], int(a[3]), steps=int(a[4]) if len(a) > 4 else None) if a[0] == "noise" else check(*a[1:4], int(a[4]), *map(int, a[5:]), place=bool(os.environ.get("PLACES")))
