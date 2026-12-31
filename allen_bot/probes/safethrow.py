"""D275 (Allen: "a feature that says that it's extremely safe to throw against the unarmed targeted enemy"): how often is there a safe throw that the net lets go by?
  python -m allen_bot.probes.safethrow NET.pt OPP SEED SECONDS [force]
A safe moment: we have the disc and can aim (menu.stuck is false), he has none, does not dash or fall, is alive, 1.5 to 3.2 away, and no wall is between. Moments in a row (gaps up to .1 s) are one chance.
Plain: the net plays as it likes; a chance is used if a throw, slash or dash of ours begins from its start to .3 s after its end. force: in 1 of 2 chances we throw straight at him in its first decision: does he die within .7 s?"""
import json
import sys
import time

import numpy as np


def run(net, opp, seed, secs, force=False, N=32):
    import torch
    from allen_bot.aimuse import fell
    from allen_bot.lstm import Runner
    from allen_bot.menu import KIND, THROW, stuck
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N); rng = np.random.default_rng(seed)
    th = int(np.nonzero(KIND == THROW)[0][0]); kind = np.array(KIND); names = {int(k): 0 for k in np.unique(kind)}
    gone, open_, forced = np.zeros(N, bool), [None] * N, []; done, stop, t, rounds = [], time.time() + secs, 0, 0
    with torch.no_grad():
        while time.time() < stop:
            t += 1; o = np.nan_to_num(env.obs[:, 0].copy()); wh = env.arena_wh[env.get_arena_indices()]; e = o[:, 14:16] * wh; far = np.maximum(np.hypot(*e.T), 1e-3); u = e / far[:, None]; E_ = o[:, 14:]
            f = np.array(env.learner_obs()); L = go.logits(torch.from_numpy(f)); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)
            m = env.alive[:, 0].astype(bool) & (o[:, 6] > .5) & (E_[:, 7] < .5) & (E_[:, 10] < .5) & (E_[:, 13] < .5) & (E_[:, 4] > .5) & (L[0].numpy()[:, th] > -1e6) & (far > 1.5) & (far < 3.2) & ~stuck(f)
            if m.any():
                r = np.flatnonzero(m); me = env.arena_centers[env.get_arena_indices()][r] + o[r, :2] * wh[r] * .5
                m[r[env.live.cast(r, *(x.astype(np.float32) for x in (me[:, 0], me[:, 1], u[r, 0], u[r, 1], far[r] - .5)), .35)[0]]] = False
            for j in range(N):
                c = open_[j]
                if m[j]:
                    if c is None:
                        c = open_[j] = dict(at=t, last=t, used=None, dead=False)
                        if force and rng.random() < .5:
                            a[j, 0] = th; forced.append([j, t, 0])
                    c["last"] = t
                if c is not None and c["used"] is None and kind[a[j, 0]] in ATTACK:
                    c["used"] = int(kind[a[j, 0]])
            env.step(a); go.reset(env.ended); infos = env.pop_infos(); d = fell(env, infos, gone)
            for q in forced:
                if d[q[0]] and 0 <= t - q[1] <= 21: q[2] = 1
            for j in range(N):
                c = open_[j]
                if c is not None:
                    c["dead"] |= bool(d[j]) and t - c["at"] <= 21
                    if t - c["last"] > 9 or env.ended[j]:
                        done.append((c["used"], c["dead"], c["last"] - c["at"] + 1)); open_[j] = None
            rounds += len(infos)
    miss = [x for x in done if x[0] is None]
    say = dict(net=net[-24:], opp=opp[-24:], rounds=rounds, chances=round(len(done) / max(rounds, 1), 3), let_go=round(len(miss) / max(rounds, 1), 3), let_go_3plus=round(sum(x[2] >= 3 for x in miss) / max(rounds, 1), 3),
               used={str(k): sum(x[0] == k for x in done) for k in {x[0] for x in done}}, dead_when_used=round(np.mean([x[1] for x in done if x[0] is not None] or [0]), 2))
    if force: say["forced"] = len(forced); say["forced_kill"] = round(float(np.mean([q[2] for q in forced] or [0])), 3)
    print(json.dumps(say))


if __name__ == "__main__":
    from allen_bot.menu import DASH, SLASH, THROW as T_
    ATTACK = {int(DASH), int(SLASH), int(T_)}
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), "force" in sys.argv[5:])
