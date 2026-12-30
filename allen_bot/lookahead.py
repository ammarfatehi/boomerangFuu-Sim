"""D137: let a look-ahead teach the net the moves it never tries (search as teacher; expert iteration, AlphaZero).

`Search.best(...)` copies the exact state, tries the net's own move and 22 others against 15 things the enemy may do (open
loop, .6 s, in the simulator) and says which is clearly better: score = kills - W x deaths, averaged over the 15.
The moves are the net's own controls (16 directions, throw button, dash, slash), so every answer is one it could give.
Used for TRAINING and MEASURING only. The net that plays a match gets its normal inputs and nothing else.

  python -m allen_bot.lookahead play  OUT.pkl NET.pt OPP SEED [N=16] [MAX_SECONDS=300] [ROUNDS=2] [off]   the net with the look-ahead on top
  python -m allen_bot.lookahead label OUT.npz NET.pt SEED SECONDS POOLMEMBER:WEIGHT ...  [N=24]           positions of the net with better moves
"""
from __future__ import annotations

import os
import pickle
import sys
import time

import numpy as np

from bfu_sim import _sim_core
from allen_bot.env import DIR_TABLE, decode_actions
from allen_bot.mickroot import OPTS, move

H, EVERY = 36, 6  # ticks looked ahead, ticks between looks
W = float(os.environ.get("LOOK_W", 3.0))  # a death weighs three kills
MARGIN = float(os.environ.get("LOOK_MARGIN", 0.1))  # this much better than the net's own move, or it is left alone
ATTACK = os.environ.get("LOOK_ATTACK", "1") == "1"  # also look for kills; 0 = only step in when the net's own move can get it killed
FAST = os.environ.get("LOOK_FAST", "1") == "1" and hasattr(_sim_core.SavedStates, "try_out")  # the same try-outs, all inside Rust
KINDS = [("walk", 2 * i) for i in range(8)] + [("dash", 2 * i) for i in range(8)] + [("slash", 4 * i) for i in range(4)] + [("walk slash", 0), ("stand", 0), ("throw", 0)]
ATT = {i for i, k in enumerate(KINDS) if k in (("dash", 0), ("slash", 0), ("walk slash", 0), ("throw", 0))}
_ix = lambda k, deg, d=0: next(i for i, (a, b, c) in enumerate(OPTS) if a == k and round(np.degrees(b)) == deg and c == d)
HIS = [_ix("walk", 0), _ix("stand", 0), _ix("walk", 90), _ix("walk", 270), _ix("dash", 0), _ix("dash", 0, 6), _ix("slash", 0), _ix("slash", 0, 6), _ix("slash", 0, 12),
       _ix("dash+slash", 0), _ix("dash+slash", 45), _ix("dash+slash", 315), _ix("throw", 0), _ix("throw", 15), _ix("throw", -15)]
DODGES = [_ix("walk", 180)] + [_ix("dash", a, d) for a in (90, 180, 270) for d in (0, 6)]
if os.environ.get("LOOK_DODGE", "1") == "1":  # an enemy that never dodges makes every attack look deadly
    HIS += DODGES
SURE = os.environ.get("LOOK_KILL", "sure") == "sure"  # a kill only counts if at most one of the enemy's moves escapes it
NOWHERE = int(np.argmin(np.linalg.norm(DIR_TABLE, axis=1)))
_COMPASS = [i for i in range(len(DIR_TABLE)) if i != NOWHERE]
_COMPASS.sort(key=lambda i: float(np.arctan2(DIR_TABLE[i][1], DIR_TABLE[i][0])) % (2 * np.pi))


def towards(u) -> int:
    return int(np.argmax(DIR_TABLE[_COMPASS] @ np.asarray(u, np.float32)))


def ints(kind: int, k0: int, w: int) -> np.ndarray:
    """What move `kind` presses in tick w, in the net's own controls. k0 = compass step towards the enemy when it began."""
    k, off = KINDS[kind]
    d = _COMPASS[(k0 + off) % len(_COMPASS)]
    if k == "stand":
        return np.array([NOWHERE, 0, 0, 0])
    return np.array([d, k == "throw" and w < 10, k == "dash" and w < 2, (k == "slash" and w < 4) or (k == "walk slash" and 6 <= w < 10)], np.int64)


class Search:
    def __init__(self, env) -> None:
        if env.seat_flip.any():
            raise ValueError("the moves are tried out as the game's first player: no seat_flip")
        self.env, self.N = env, env.N
        self.sizes = [np.asarray(i["size"], np.float32) for i in env.arena_infos]
        self.bt = np.zeros((env.N, 6), np.int32)
        self.his = {}

    def _try(self, S, jobs, res) -> None:
        if FAST and jobs:
            dead = S.try_out([j[0] for j in jobs], np.stack([j[2] for j in jobs]).astype(np.float32), np.stack([j[3] for j in jobs]).astype(np.float32))
            for (e, i, *_r), (me, en) in zip(jobs, dead):
                res.setdefault((e, i), []).append((me, en and not me))
            return
        v, N = self.env.vec, self.N
        for b in range(0, len(jobs), N):
            J = jobs[b:b + N]
            A = np.zeros((H, N, 6, 5), np.float32)
            for k, (e, _i, mine, his) in enumerate(J):
                v.load_state(k, S, e)
                A[:, k, 0], A[:, k, 1] = mine, his
            me, en, over = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, bool)
            for w in range(H):
                o = v.step(A[w], self.bt)
                sx = np.asarray(o[6])[:, :2, 2] > 0
                me |= sx[:, 0] & ~over
                en |= sx[:, 1] & ~over
                over |= np.asarray(o[3]) | np.asarray(o[4])
            for k, (e, i, *_r) in enumerate(J):
                res.setdefault((e, i), []).append((me[k], en[k] and not me[k]))

    def best(self, acts: np.ndarray, logp: list[np.ndarray] | None = None, who=None) -> dict[int, dict]:
        """acts (N, 4): the net's own choice now. -> per match looked at: own / best score, the better move or None.
        The matches are left exactly as they were."""
        env, raw = self.env, self.env.raw277
        ai, cand = env.get_arena_indices(), {}
        for e in (range(self.N) if who is None else who):
            r = raw[e, 0]
            E = r[15:95].reshape(5, 16)
            E = E[E[:, 4] > 0.5]
            if not env.alive[e, 0] or not len(E):
                continue
            rel = E[0, :2] * self.sizes[int(ai[e])]
            d = float(np.hypot(*rel))
            if d > 14 and E[0, 7] > 0.5:  # far away with its disc in its hand
                continue
            u = rel / max(d, 1e-6)
            k0 = towards(u)
            own = np.repeat(np.asarray(acts[e], np.int64)[None], H, 0)
            own[EVERY:, 2:] = 0
            own[10:, 1] = 0
            M = [decode_actions(own)] + [decode_actions(np.stack([ints(i, k0, w) for w in range(H)])) for i in range(len(KINDS))]
            cand[e] = (M, [np.stack([move(o, w, -u, True) for w in range(H)]) for o in HIS], d, k0)
        if not cand:
            return {}
        S, res = env.vec.save_states(), {}
        auto = env.vec.auto_reset
        env.vec.auto_reset = False  # a finished try-out must not use up the matches' own random numbers
        self._try(S, [(e, 0, c[0][0], h) for e, c in cand.items() for h in c[1]], res)
        more = []
        for e, (M, hs, d, _k) in cand.items():
            risk = any(m for m, _ in res[(e, 0)])
            more += [(e, i + 1, M[i + 1], h) for i in range(len(KINDS)) if risk or (ATTACK and d < 9 and i in ATT) for h in hs]
        self._try(S, more, res)
        env.vec.auto_reset = auto
        for e in range(self.N):
            env.vec.load_state(e, S, e)
        out = {}
        for e, (_M, _h, d, k0) in cand.items():
            dead = {i: float(np.mean([m for m, _ in res[(e, i)]])) for i in range(len(KINDS) + 1) if (e, i) in res}
            kill = {i: float(np.mean([k for _, k in res[(e, i)]])) for i in dead}
            if SURE:
                kill = {i: float(sum(not k for _, k in res[(e, i)]) <= 1) for i in dead}
            val = {i: (kill[i] if ATTACK else 0.0) - W * dead[i] for i in dead}
            top = max(val.values())
            x = dict(own=val[0], top=top, own_dead=dead[0], min_dead=min(dead.values()), d=d, move=None)
            if top > val[0] + MARGIN:
                ties = [i - 1 for i in val if i and val[i] >= top - 1e-6]
                if logp is not None:  # equally good: the one the net already likes most
                    like = [sum(float(lp[e, a]) for lp, a in zip(logp, ints(i, k0, 0))) for i in ties]
                    i = ties[int(np.argmax(like))]
                    x["like"] = max(like)
                else:
                    i = ties[0]
                x.update(move=i, k0=k0, act=ints(i, k0, 0))
            out[e] = x
        return out


def _env(net: str, opps: list[tuple[str, float]], seed: int, N: int):
    import torch
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot import preflight as F
    from allen_bot.snapshot import SnapshotPool, pool_member
    torch.manual_seed(seed); np.random.seed(seed)
    env, p = F._duel(net, opps[0][0], N, seed, flip=0)
    if env.throw_toggle:
        raise SystemExit("a throw-toggle net does not press the button the way these answers are written")
    if len(opps) > 1:
        pool = SnapshotPool(None, "cpu", seed=seed)
        for o, _ in opps:
            pool.add_net(pool_member(o, obs_dim=env.obs_dim, device="cpu"))
        pool.fixed_weights, pool.by_time = [w for _, w in opps], True
        env.pool = pool
    env.rng = np.random.default_rng(seed)
    for e in range(N):
        env._draw_opponents(e)
    env._refresh_features(np.ones(N, bool))
    return env, p


def _ask(p, env):
    import torch
    with torch.no_grad():
        o = np.array(env.learner_obs())
        lp = [torch.log_softmax(x, -1) for x in p.actor_logits(torch.from_numpy(o))]
        a = np.stack([torch.multinomial(x.exp(), 1)[:, 0].numpy() for x in lp], -1)
    return o, a, [x.numpy() for x in lp]


def play(net, opp, seed, N=16, secs=300.0, rounds=2, on=True) -> dict:
    env, p = _env(net, [(opp, 1.0)], seed, N)
    S, cur, n, I, C, t, t0 = Search(env), [None] * N, np.zeros(N, int), [], dict(looks=0, changed=0), 0, time.time()
    while time.time() - t0 < secs and n.min() < rounds:
        _, a, lp = _ask(p, env)
        q = t % (EVERY // 2)
        if on:
            if q == 0:
                cur = [None] * N
                for e, x in S.best(a, lp).items():
                    C["looks"] += 1
                    if x["move"] is not None:
                        cur[e] = (x["move"], x["k0"]); C["changed"] += 1
            for e in range(N):
                if cur[e] is not None:
                    a[e] = ints(*cur[e], 2 * q)
        env.step(a)
        for e in np.nonzero(env.ended)[0]:
            cur[e] = None
        for i in env.pop_infos():
            n[i["env"]] += 1
            if n[i["env"]] <= rounds:
                I.append({k: i[k] for k in ("win", "draw", "ticks", "env", "arena")})
        t += 1
    return dict(net=net, opp=opp, on=on, I=I, C=C, unfinished=int(np.maximum(rounds - n, 0).sum()), secs=time.time() - t0)


def label(net, opps, seed, secs, N=24) -> dict:
    env, p = _env(net, opps, seed, N)
    S, out, t, t0 = Search(env), dict(obs=[], act=[], own=[], gain=[], like=[], opp=[], d=[], fine=0, looks=0), 0, time.time()
    while time.time() - t0 < secs:
        o, a, lp = _ask(p, env)
        if t % 7 == 6:  # about four times a second of play: neighbours are nearly the same position
            who = np.arange(N)
            k = np.where(env.is_snap[:, 1], env.snap_idx[:, 1], env.script_idx[:, 1])
            for e, x in S.best(a, lp, who).items():
                out["looks"] += 1
                if x["move"] is None:
                    out["fine"] += 1
                    continue
                for q, v in (("obs", o[e].astype(np.float16)), ("act", x["act"]), ("own", a[e]), ("gain", x["top"] - x["own"]), ("like", x["like"]), ("opp", int(k[e])), ("d", x["d"])):
                    out[q].append(v)
        env.step(a)
        env.pop_infos()
        t += 1
    return {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in out.items()}


class Labels:
    """The training side: coef x cross-entropy of the net's four choices on labelled positions, same interface as Rehearsal."""

    def __init__(self, files: list[str], coef: float, device, batch: int = 512, hold_out: float = 0.1) -> None:
        import torch
        Z = [np.load(f) for f in files]
        obs, act = np.concatenate([z["obs"] for z in Z]), np.concatenate([z["act"] for z in Z])
        g = np.concatenate([z["group"] for z in Z]) if "group" in Z[0].files else np.arange(len(obs))
        ids, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        out = np.random.default_rng(0).permutation(len(ids)) < int(len(ids) * hold_out)  # whole moments are held out, not single positions of one
        keep = np.concatenate([np.nonzero(out[inv])[0], np.nonzero(~out[inv])[0]])
        n, k = len(obs), int(out[inv].sum())
        T = lambda x, i: torch.as_tensor(x[i], device=device)
        self.test, self.obs, self.act = (T(obs, keep[:k]), T(act, keep[:k]).long()), T(obs, keep[k:]), T(act, keep[k:]).long()
        self.p = torch.as_tensor(1.0 / cnt[inv][keep[k:]], device=device, dtype=torch.float32)  # every moment counts the same, however long its move
        self.coef, self.batch = float(coef), int(batch)
        print(f"labels: {n - k} positions with a better move ({k} more held out) of {len(ids)} moments from {len(files)} files, coef {coef}", flush=True)

    @staticmethod
    def _ce(policy, obs, act):
        import torch
        lg = policy.actor_logits(obs.float())
        return -sum(torch.log_softmax(x, -1).gather(1, act[:, i:i + 1])[:, 0] for i, x in enumerate(lg))

    def kl(self, policy):
        import torch
        i = torch.multinomial(self.p, self.batch, replacement=True)
        return self._ce(policy, self.obs[i], self.act[i]).mean()

    def held_out(self, policy) -> dict:
        """On positions it never trains on: how surprised is it by the better move, and how often would it now play it."""
        import torch
        with torch.no_grad():
            ce = torch.cat([self._ce(policy, self.test[0][s:s + 4096], self.test[1][s:s + 4096]) for s in range(0, len(self.test[0]), 4096)])
        return dict(ce=float(ce.mean()), p=float((-ce).exp().mean()), rare=float((ce > 4.6).float().mean()))  # rare: gives it under 1%


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "play":
        on = a[-1] != "off"
        b = a if on else a[:-1]
        N, secs, rounds = (float(x) for x in (b[5:8] + ["16", "300", "2"][len(b) - 5:]))
        r = play(b[2], b[3], int(b[4]), int(N), secs, int(rounds), on)
        pickle.dump(r, open(b[1], "wb"))
        I = r["I"]
        print(f"{b[2]} vs {b[3]} look-ahead {'on' if on else 'off'}: {len(I)} rounds, win {np.mean([i['win'] for i in I] or [np.nan]):.3f} draw {np.mean([i['draw'] for i in I] or [np.nan]):.3f}"
              f" | unfinished {r['unfinished']} | {r['secs']:.0f} s | {r['C']}", flush=True)
    else:
        opps = [(m.rpartition(":")[0], float(m.rpartition(":")[2])) for m in a[5:]]
        r = label(a[2], opps, int(a[3]), float(a[4]))
        np.savez(a[1], **r)
        print(f"{r['looks']} looks, {len(r['act'])} with a clearly better move; the net gives it under 1%: {np.mean(r['like'] < np.log(.01)):.2f}; by opponent {np.bincount(r['opp'].astype(int), minlength=len(opps)).tolist()}", flush=True)
