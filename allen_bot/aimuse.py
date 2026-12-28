"""D197: does the net still throw and slash while it cannot turn, and does the aim it chooses happen?   python -m allen_bot.aimuse NET.pt OPP SEED SECONDS
Whole rounds of its own play. A round: throws and slashes with the stick free and with it dead, how many are followed by the enemy's death within .7 s,
and how far (degrees) where he faces is from the aim he chose while the stick is dead (with --aim-lock: under 25 for a throw or a slash)."""
import sys
import time

import numpy as np


def fell(env, infos, gone):
    """The matches in which the enemy (seat 1) died in the decision just stepped; gone (N,): already dead before, kept here. Not the end of the round: that comes up to
    1.45 s after the death while a disc of the dead is in the air (D86), so counting ends within .7 s missed kills (D197)."""
    now = ~np.asarray(env.seat_alive)[:, 1].astype(bool); new = now & ~gone
    for x in infos:
        new[x["env"]] = (x["win"] > 0 or x["draw"] > 0) and not gone[x["env"]]
    gone[:] = now
    return new


def run(net, opp, seed, secs, N=32):
    import torch
    from allen_bot.lstm import Runner
    from allen_bot.menu import KIND, MOVES, SLASH, THROW, stuck
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N) if p.lstm else None; ang = np.array([a for _, a in MOVES]); rows, wins, rounds, t, stop = [], 0, 0, 0, time.time() + secs; gone = np.zeros(N, bool)
    with torch.no_grad():
        while time.time() < stop:
            t += 1; f = np.array(env.learner_obs()); o = env.obs[:, 0].copy(); u = o[:, 14:16] * env.arena_wh[env.get_arena_indices()]; x = torch.from_numpy(f)
            L = go.logits(x) if go else p.actor_logits(x); a = np.stack([torch.multinomial(torch.softmax(q, -1), 1)[:, 0].numpy() for q in L], -1); k = KIND[a[:, 0]]; st = np.asarray(stuck(f)).astype(bool)
            rel = np.arctan2(u[:, 0] * o[:, 5] - u[:, 1] * o[:, 4], (u * o[:, 4:6]).sum(1)); off = np.degrees(np.abs((ang[a[:, 0]] - rel + np.pi) % (2 * np.pi) - np.pi))
            for j in np.flatnonzero(env.alive[:, 0].astype(bool) & ((k == THROW) | (k == SLASH))): rows.append([j, t, k[j] == THROW, st[j], off[j], 0])
            env.step(a)
            if go: go.reset(env.ended)
            q = env.pop_infos(); rounds += len(q); wins += sum(x["win"] > 0 for x in q); d = fell(env, q, gone)
            for r in reversed(rows):
                if t - r[1] > 21: break
                if d[r[0]]: r[5] = 1
    R = np.array(rows, float).reshape(-1, 6); print(f"{net.split('/')[-1]} against {opp[-20:]}: {rounds} rounds, wins {wins / max(rounds, 1):.3f}")
    for name, w in (("throws", 1), ("slashes", 0)):
        for lab, s in (("stick free", 0), ("stick dead", 1)):
            m = (R[:, 2] == w) & (R[:, 3] == s); n = m.sum()
            print(f"   {name:7} {lab}: {n / max(rounds, 1):5.2f} a round, he dies after {R[m, 5].mean() if n else 0:4.0%}" + (f", over 25 degrees off the aim {(R[m, 4] > 25).mean():4.0%}" if s and n else ""))


if __name__ == "__main__":
    a = sys.argv[1:]; run(a[0], a[1], int(a[2]), float(a[3]))
