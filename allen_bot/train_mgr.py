"""D78 step 3: PPO for the expert manager (custom loop; MLP policy, privileged critic).

Why not env.py / parallel_env.py: the experts are stateful per-player python objects (Juker/Mick trackers, the
net's frame stack, nav caches) that must see every tick of a whole match; the vec env batches one torch policy
over flat obs. Here each worker plays whole matches (first-to-3 duels / 5-round FFAs, tournament maps, like
sel_eval) with a Manager whose chooser samples the current numpy policy, and returns one trajectory per match.

Reward: kills only. Every kill event whose killer is our seat (incl. posthumous: our disc kills after we died)
is credited to our latest decision. No shaping. gamma per decision (0.1 s) 0.995, GAE lambda 0.95; a match is
one episode (style stats and per-expert outcomes carry across its rounds).
Critic input = manager obs + privileged context (multi-hot of the opponents' pool kinds, player count).

python -m allen_bot.train_mgr OUT_DIR ITERS [MATCHES_PER_ITER=16] [PROCS=2] [resume.pt]
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from allen_bot.manager import CUR_START, EXPERTS, NE, OBS_DIM, Manager, masked

D = os.path.expanduser("~/juker")
POOL = [("d71", "net"), ("d64", "net"), ("d66", "net"), ("lg68r2", "net"), ("mick", "mick"), ("juker", "juker"),
        ("aimbot:1.0", "aim"), ("aimbot:0.6", "aim")]
POOL_W = np.array([1.5, 1.0, 1.0, 1.0, 2.0, 2.0, 0.75, 0.75])
KINDS = [p[0] for p in POOL]
PRIV_DIM = len(POOL) + 1
# opening prior: D77 phase-1 choice frequencies are mick-heavy; mick is the maximin expert
PRIOR = np.array([0.3, 0.4, 0.3])
H = 128
GAMMA, LAM = 0.995, 0.95


def np_policy(W):
    def logits(x):
        h = (x - W["mu"]) / W["sd"]
        h = np.tanh(h @ W["W0"] + W["b0"])
        h = np.tanh(h @ W["W1"] + W["b1"])
        return h @ W["W2"] + W["b2"] + W["stick"] * x[CUR_START:CUR_START + NE]
    return logits


_CACHE: dict = {}


def _bot(spec, seed):
    from allen_bot.sel_eval import make
    key = (spec, os.getpid())
    if key not in _CACHE:
        _CACHE[key] = make(spec, seed)
    return _CACHE[key]


def play_match(args):
    """-> dict(traj=..., kills, mwin, usage, opps)"""
    W, opp_idx, arena, seed, maxt = args
    from bfu_sim.env import BoomerangFuEnv
    from training.map_info import call_round_start, wants_map_state
    from allen_bot.juker_eval import _jitter
    from allen_bot.sel_eval import _reset
    rng = np.random.default_rng(seed)
    logits = np_policy(W)
    X, A, LP, CS, CUR, R = [], [], [], [], [], []

    def chooser(x, cur, cs):
        lg = masked(logits(x), cur, cs)
        p = np.exp(lg - lg.max())
        p /= p.sum()
        a = int(rng.choice(NE, p=p))
        X.append(x)
        A.append(a)
        LP.append(float(np.log(p[a] + 1e-12)))
        CS.append(cs)
        CUR.append(cur)
        R.append(0.0)
        return a

    if "mgr" not in _CACHE:
        _CACHE["mgr"] = Manager(seed=os.getpid())
    m = _CACHE["mgr"]
    m.chooser, m.pi, m.fixed = chooser, None, None
    m._new_match(None, None)
    m._round_reset()
    m.n_acts = 0
    opps = [POOL[i][0] for i in opp_idx]
    players = [m] + [_bot(o, seed + 31 * i) if opps.count(o) == 1 else __import__("allen_bot.sel_eval", fromlist=["make"]).make(o, seed + 31 * i)
                     for i, o in enumerate(opps)]
    n = len(players)
    ffa = n > 2
    n_rounds = 5 if ffa else 9
    wins = [0] * n
    kills = [0] * n
    for r in range(n_rounds):
        seating = [(r + j) % n for j in range(n)]
        bots = [players[p] for p in seating]
        me = seating.index(0)
        rs = seed * 1000 + 1009 * r
        env = BoomerangFuEnv(arena_id=arena, active_players=n, powerups_enabled=False, combat_delay_at_start_s=1.2)
        env.reset(seed=rs, options={"arena_id": arena, "active_players": n, "powerups_enabled": False})
        _jitter(env, 3.0, rs)
        mi = env.get_map_info()
        rr = np.random.default_rng(rs + 17)
        for b in bots:
            _reset(b, int(rr.integers(0, 2**31 - 1)))
            call_round_start(b, mi)
        alive = [True] * n
        winner = None
        for _ in range(maxt):
            if not env.agents:
                break
            ms = env.get_map_state(mi)
            ob = env.get_observations_version(2)
            acts = {}
            for s, b in enumerate(bots):
                aid = f"player_{s}"
                if aid not in env.agents:
                    continue
                if wants_map_state(b):
                    b.observe_map(ms)
                acts[aid] = np.clip(np.nan_to_num(np.asarray(b.act(np.asarray(ob[aid], np.float32)), np.float32).reshape(-1)),
                                    [-1, -1, 0, 0, 0], 1)
            _, _, terms, truncs, infos = env.step(acts)
            snap = env.get_snapshot()
            for ev in snap.get("events", []):
                k, v = ev.get("killer_id"), ev.get("victim_id")
                if ev.get("type") == "kill" and isinstance(k, int) and 0 <= k < n and k != v:
                    kills[seating[k]] += 1
                    if k == me and R:
                        R[-1] += 1.0
            for p in snap.get("players", []):
                pid = int(p.get("id", -1))
                if 0 <= pid < n and alive[pid] and not p.get("alive", False):
                    alive[pid] = False
            for info in infos.values():
                if isinstance(info, dict) and info.get("winner_id") is not None:
                    winner = int(info["winner_id"])
            if all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents[:n]):
                break
        surv = [s for s in range(n) if alive[s]]
        if winner is None and len(surv) == 1:
            winner = surv[0]
        if len(surv) > 1:
            winner = None
        if winner is not None:
            wins[seating[winner]] += 1
        if not ffa and max(wins) >= 3:
            break
    m._close_round()
    if ffa:
        top = max(kills)
        mwin = kills[0] == top and kills.count(top) == 1
    else:
        top = max(wins)
        lead = [p for p in range(n) if wins[p] == top]
        mwin = lead == [0] or (len(lead) > 1 and 0 in lead and max(lead, key=lambda p: (kills[p], -p)) == 0)
    priv = np.zeros(PRIV_DIM, np.float32)
    for i in opp_idx:
        priv[i] = 1.0
    priv[-1] = n / 6.0
    usage = np.bincount(np.array(A, int), minlength=NE) if A else np.zeros(NE, int)
    return dict(x=np.array(X, np.float32).reshape(-1, OBS_DIM), a=np.array(A, np.int64), lp=np.array(LP, np.float32),
                cs=np.array(CS, bool), cur=np.array(CUR, np.int64), r=np.array(R, np.float32), priv=priv,
                kills=kills[0], mwin=bool(mwin), n=n, opps=opps, usage=usage.tolist())


def sample_setting(rng):
    u = rng.random()
    if u < 0.5:
        n_opp = 1
    elif u < 0.8:
        n_opp = int(rng.integers(2, 4))
    else:
        n_opp = 5
    p = POOL_W / POOL_W.sum()
    return [int(i) for i in rng.choice(len(POOL), size=n_opp, p=p)]


# ---------------------------------------------------------------------------------------------- learner
def build_nets(torch):
    nn = torch.nn

    class Pi(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(OBS_DIM, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh(), nn.Linear(H, NE))
            self.stick = nn.Parameter(torch.tensor(2.0))

        def __getitem__(self, i):
            return self.body[i]

        def forward(self, xn, cur1h):
            return self.body(xn) + self.stick * cur1h

    pi = Pi()
    vf = nn.Sequential(nn.Linear(OBS_DIM + PRIV_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))
    with torch.no_grad():
        pi[4].weight.mul_(0.01)
        pi[4].bias.copy_(torch.tensor(np.log(PRIOR), dtype=torch.float32))
    return pi, vf


def export(pi, mu, sd, path):
    W = {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32)}
    for i, j in ((0, 0), (1, 2), (2, 4)):
        W[f"W{i}"] = pi[j].weight.detach().numpy().T.astype(np.float32).copy()
        W[f"b{i}"] = pi[j].bias.detach().numpy().astype(np.float32).copy()
    W["stick"] = np.float32(pi.stick.item())
    np.savez(path, **W)
    return W


def gae(r, v, gamma=GAMMA, lam=LAM):
    T = len(r)
    adv = np.zeros(T, np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nv = v[t + 1] if t + 1 < T else 0.0
        d = r[t] + gamma * nv - v[t]
        last = d + gamma * lam * last
        adv[t] = last
    return adv, adv + v[:T]


def main():
    import torch
    torch.set_num_threads(1)
    out, iters = sys.argv[1], int(sys.argv[2])
    M = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    P = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    resume = sys.argv[5] if len(sys.argv) > 5 else None
    os.makedirs(out, exist_ok=True)
    arenas = [a for a in os.environ.get("ALLEN_ARENAS", "rooms,maze,enclosed").split(",") if a]
    maxt = int(os.environ.get("MAXT", "5400"))
    pi, vf = build_nets(torch)
    mu, sd = np.zeros(OBS_DIM, np.float32), np.ones(OBS_DIM, np.float32)
    it0 = 0
    if resume:
        ck = torch.load(resume, weights_only=False)
        pi.load_state_dict(ck["pi"])
        vf.load_state_dict(ck["vf"])
        mu, sd, it0 = ck["mu"], ck["sd"], ck["it"] + 1
    opt = torch.optim.Adam(list(pi.parameters()) + list(vf.parameters()), lr=3e-4)
    if resume and "opt" in ck:
        opt.load_state_dict(ck["opt"])
    rng = np.random.default_rng(1234 + it0)
    log = open(os.path.join(out, "metrics.jsonl"), "a")
    with Pool(P, maxtasksperchild=64) as pool:
        for it in range(it0, iters):
            t0 = time.time()
            W = export(pi, mu, sd, os.path.join(out, "latest.npz"))
            jobs = [(W, sample_setting(rng), arenas[int(rng.integers(len(arenas)))], int(rng.integers(1, 2**30)), maxt)
                    for _ in range(M)]
            B = list(pool.imap_unordered(play_match, jobs))
            B = [b for b in B if len(b["a"]) > 0]
            if it == 0 and not resume:  # fix the input normalisation from the prior policy's data
                allx = np.concatenate([b["x"] for b in B])
                mu, sd = allx.mean(0), allx.std(0) + 1e-3
                sd[sd < 1e-2] = 1.0
            # tensors
            Xs, Ps, As, LPs, CSs, CURs, ADV, RET = [], [], [], [], [], [], [], []
            for b in B:
                x = (b["x"] - mu) / sd
                xp = np.concatenate([x, np.repeat(b["priv"][None], len(x), 0)], 1)
                with torch.no_grad():
                    v = vf(torch.tensor(xp)).squeeze(-1).numpy()
                adv, ret = gae(b["r"], v)
                Xs.append(x); Ps.append(xp); As.append(b["a"]); LPs.append(b["lp"]); CSs.append(b["cs"])
                CURs.append(b["cur"]); ADV.append(adv); RET.append(ret)
            X = torch.tensor(np.concatenate(Xs)); XP = torch.tensor(np.concatenate(Ps))
            A = torch.tensor(np.concatenate(As)); LP0 = torch.tensor(np.concatenate(LPs))
            CS = torch.tensor(np.concatenate(CSs)); CUR = torch.tensor(np.concatenate(CURs))
            C1 = torch.nn.functional.one_hot(CUR, NE).float()
            adv = np.concatenate(ADV); RT = torch.tensor(np.concatenate(RET))
            AD = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-8))
            mask = torch.full((len(A), NE), -1e9)
            mask[torch.arange(len(A)), CUR] = 0.0
            mask[CS] = 0.0
            frac = min(1.0, it / max(1, int(0.7 * iters)))
            ent_c = 0.02 * (1 - frac) + 0.003 * frac
            free = CS.clone()  # forced steps carry no policy gradient
            N = len(A)
            stats = []
            for _ in range(4):
                perm = torch.randperm(N)
                for s in range(0, N, 1024):
                    idx = perm[s:s + 1024]
                    lg = pi(X[idx], C1[idx]) + mask[idx]
                    lsm = torch.log_softmax(lg, -1)
                    lp = lsm.gather(1, A[idx][:, None]).squeeze(1)
                    ratio = torch.exp(lp - LP0[idx])
                    f = free[idx].float()
                    nf = f.sum().clamp(min=1)
                    pl = -(torch.min(ratio * AD[idx], ratio.clamp(0.8, 1.2) * AD[idx]) * f).sum() / nf
                    p = lsm.exp()
                    ent = (-(p * torch.where(p > 0, lsm, torch.zeros_like(lsm))).sum(-1) * f).sum() / nf
                    vl = ((vf(XP[idx]).squeeze(-1) - RT[idx]) ** 2).mean()
                    loss = pl - ent_c * ent + 0.5 * vl
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(pi.parameters()) + list(vf.parameters()), 0.5)
                    opt.step()
                    stats.append((pl.item(), ent.item(), vl.item(), ((ratio - 1).abs() > 0.2).float().mean().item()))
            st = np.mean(stats, 0)
            # usage histogram per opponent kind (duels) + FFA
            hist = {}
            for b in B:
                key = b["opps"][0] if b["n"] == 2 else f"ffa{b['n']}"
                h = hist.setdefault(key, [0] * NE)
                for i in range(NE):
                    h[i] += b["usage"][i]
            hist = {k: [round(c / max(1, sum(v)), 2) for c in v] for k, v in hist.items()}
            duel = [b for b in B if b["n"] == 2]
            per_opp = {}  # duel match wins / matches per opponent
            for b in duel:
                w = per_opp.setdefault(b["opps"][0], [0, 0])
                w[0] += int(b["mwin"])
                w[1] += 1
            ffa_k = {}  # FFA kills per match, per player count
            for b in B:
                if b["n"] > 2:
                    ffa_k.setdefault(str(b["n"]), []).append(b["kills"])
            ffa_k = {k: [round(float(np.mean(v)), 2), len(v)] for k, v in ffa_k.items()}
            rec = dict(it=it, dec=N, matches=len(B), duel_mwin=round(float(np.mean([b["mwin"] for b in duel])), 3) if duel else None,
                       kills_per_match=round(float(np.mean([b["kills"] for b in B])), 3),
                       ffa_kills=round(float(np.mean([b["kills"] for b in B if b["n"] > 2])), 3) if len(duel) < len(B) else None,
                       switch_rate=round(float(np.mean(np.concatenate([b["a"] != b["cur"] for b in B]))), 4),
                       pl=round(float(st[0]), 4), ent=round(float(st[1]), 3), vl=round(float(st[2]), 4), clipfrac=round(float(st[3]), 3),
                       ent_c=round(ent_c, 4), per_opp=per_opp, ffa_kills_by_n=ffa_k, usage=hist, sec=round(time.time() - t0, 1))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            torch.save(dict(pi=pi.state_dict(), vf=vf.state_dict(), opt=opt.state_dict(), mu=mu, sd=sd, it=it),
                       os.path.join(out, "latest.pt"))
            if it % 10 == 9:
                export(pi, mu, sd, os.path.join(out, f"it{it + 1}.npz"))
    export(pi, mu, sd, os.path.join(out, "final.npz"))
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
