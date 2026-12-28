"""D204 (Allen: "a singular point where if the enemy dashed in the direction it's facing rn, or is dashing, it will end up in that X spot"): in whole rounds of the net's own play, every dash of the enemy:
does the way he faces before it tell where it goes, does it come over us, and could we have walked into slashing range of the place where it ends before he can move again?
  python -m allen_bot.dashspots run OUT.json NET.pt OPP SEED SECONDS      python -m allen_bot.dashspots show OUT.json..."""
import json
import sys
import time

import numpy as np

WALK_V, KILL, STUCK_S = 7.0, 2.75, 0.55  # units a second; a slash is sure from here; from the start of his dash until he can walk, turn or dash again


def run(out, net, opp, seed, secs, N=32):
    import torch
    from allen_bot.aimbot import P_VEL
    from allen_bot.lstm import Runner
    from allen_bot.menu import stuck
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed); go = Runner(p, N); was, last, live, done = np.ones(N, bool), None, {}, []; rounds = 0; stop = time.time() + secs
    with torch.no_grad():
        while time.time() < stop:
            f = np.array(env.learner_obs()); o = np.nan_to_num(env.obs[:, 0].copy()); wh = env.arena_wh[env.get_arena_indices()]; E = o[:, 14:]; e = E[:, :2] * wh; me = o[:, :2] * wh * .5; he = me + e; pid = np.clip(np.rint(E[:, 14]).astype(int), 0, 5)
            L = go.logits(torch.from_numpy(f)); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1); st = np.asarray(stuck(f)).astype(bool)
            al = env.alive[:, 0].astype(bool) & (E[:, 4] > .5); dash = al & (E[:, 10] > .5); v = E[:, 2:4] * P_VEL
            for j, s in list(live.items()):
                if not al[j]: live.pop(j); continue
                s["hit"] = s["hit"] or bool(o[j, 11] > .5 and not s["st0"]) or bool(E[j, 12] > .5)  # one of us two is stunned: they met
                if not dash[j]: s["x"] = he[j].tolist(); done.append(live.pop(j))
            for j in np.flatnonzero(dash & ~was):
                if last is None or np.hypot(*v[j]) < 5: continue
                d = v[j] / np.hypot(*v[j]); g = lambda q: float(np.degrees(np.arccos(np.clip(q @ d / max(np.hypot(*q), 1e-6), -1, 1))))
                live[int(j)] = dict(hit=False, st0=bool(o[j, 11] > .5), face=g(last["f"][j]), us=g(-last["e"][j]), rec=bool(last["rec"][j] > 0), he=last["he"][j].tolist(), me=me[j].tolist(), far=float(np.hypot(*last["e"][j])), his=bool(E[j, 7] > .5), ours=bool(o[j, 6] > .5), locked=bool(st[j] or o[j, 9] > .5 or o[j, 11] > .5))
            was = dash | ~al; last = dict(f=E[:, 5:7].copy(), e=e.copy(), he=he.copy(), rec=env.rec.opp_t[np.arange(N), pid].copy())
            env.step(a); go.reset(env.ended)
            for x in env.pop_infos(): rounds += 1; live.pop(x["env"], None); was[x["env"]] = True
    json.dump(dict(opp=opp, net=net, rounds=rounds, done=done), open(out, "w"), default=float); print(opp[-20:], rounds, "rounds", len(done), "dashes")


def show(files):
    D = [json.load(open(f)) for f in files]
    for opp in dict.fromkeys(d["opp"] for d in D):
        A = [s for d in D if d["opp"] == opp for s in d["done"]]; n = sum(d["rounds"] for d in D if d["opp"] == opp); print(f"{opp[-20:]}: {n} rounds, {len(A) / n:.1f} dashes a round")
        for s in A:
            h, m, x = (np.array(s[k]) for k in ("he", "me", "x")); w = x - h; k = np.clip((m - h) @ w / max(w @ w, 1e-6), 0, 1); s["len"] = float(np.hypot(*w)); s["over"] = s["hit"] or bool(np.hypot(*(h + k * w - m)) < 1.2); s["need"] = max(float(np.hypot(*(x - m))) - KILL, 0.0) / WALK_V
        for lab, g in (("all", A), ("he has no disc, we have ours", [s for s in A if not s["his"] and s["ours"]]), ("   of these recalling just before", [s for s in A if not s["his"] and s["ours"] and s["rec"]])):
            if not g: continue
            m = lambda q: f"{np.mean([bool(q(s)) for s in g]):.0%}"; can = lambda s: not s["over"] and s["need"] <= STUCK_S - .1
            print(f"  {lab} ({len(g)}, {len(g) / n:.2f} a round): faced within 25 degrees of it {m(lambda s: s['face'] < 25)}; went within 25 degrees of straight at us {m(lambda s: s['us'] < 25)}; median length {np.median([s['len'] for s in g]):.1f}; hit us or came over us {m(lambda s: s['over'])}; missed us and we could walk into range in time {m(can)}, and were free to {m(lambda s: can(s) and not s['locked'])}")


if __name__ == "__main__":
    a = sys.argv[1:]; show(a[1:]) if a[0] == "show" else run(*a[1:4], int(a[4]), float(a[5]))
