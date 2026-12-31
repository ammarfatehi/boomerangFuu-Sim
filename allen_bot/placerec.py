"""D285 (Allen: "help it generalize with a lot of bot data"): rated places for the auto router, recorded with many bots.
Several of our nets that walk where a router says meet the whole league. A match is stopped, copied once per try (rewind.py), he is sent to another place in each copy, and 2 s later the judge of his
training says what that was worth. Only a few places are tried a moment (`TRY`): a second moment teaches more than a ninth place. In the test recordings all are.

  python -m allen_bot.placerec ready OUT_DIR NET.pt..                      the nets with the standard inputs (standard.py), so that the router learns to read them
  python -m allen_bot.placerec go DIR PROCS MINUTES [SET ...]              DIR/plan.json -> DIR/SET/*.npz; goes on where it stopped; ends by itself
  python -m allen_bot.placerec swap OUT.pt NET.pt ROUTER.pt               NET with this router in place of its own: a bot like any other, for quickexam.py
  python -m allen_bot.placerec rate DIR/SET ROUTER.pt..                    recorded moments with all places tried: how good is where each router goes; the others against the first
  python -m allen_bot.placerec show DIR                                    how many moments there are, by set and net
plan.json: {"SET": {"nets": [..], "opps": [..], "rounds": 3, "tries": 6}}; tries 0 = all places. The bots of the exams (ammar, chiraag, ian and their copies) are refused."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ["BFU_SERIAL"] = "1"  # a copy of the process has no helper threads
os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball"); os.environ.setdefault("ALLEN_KEPT", "1")  # as xs.sh: without it all maps are loaded, minutes a process

import numpy as np

TRY, STEPS, GAP, PAUSES, EACH, FOES = 6, 60, 45, 8, 12, 8  # places a moment; decisions until it is rated; between two moments; moments a match; matches an enemy; enemies a job
GAMMA = .998
EXAM = ("ammar", "chiraag", "ian", "selfplay", "rival")


def pick(l: np.ndarray, rng, k: int) -> np.ndarray:
    """(n, places) his own odds, -1e8 = not there -> (n, k) places to try, -1 = none left: his own likeliest, the enemy, his disc, then others at random. k = 0: all"""
    from allen_bot.goals import DISC, ENEMY
    ok = l > -1e6; n, P = l.shape; key = np.where(ok, rng.random(l.shape), -1.)
    for c, at in ((2., np.full(n, DISC)), (3., np.full(n, ENEMY)), (4., np.where(ok, l, -np.inf).argmax(1))):
        i = np.nonzero(ok[np.arange(n), at])[0]; key[i, at[i]] = c
    m = np.argsort(-key, 1)[:, :k or P]
    return np.where(np.take_along_axis(key, m, 1) >= 0, m, -1)


def record(out: str, net: str, foes: list[str], seed: int, tries: int, pauses: int = PAUSES, each: int = EACH) -> int:
    import torch
    from allen_bot.lstm import Runner
    from allen_bot.policy import AllenPolicy
    from allen_bot.preflight import _duel
    from allen_bot.rewind import copies, dice, play_on, shared
    torch.set_num_threads(1); torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(seed)
    N = each * len(foes); env, p = _duel(net, foes, N, seed, each=each); P = env.privileged_obs()
    judge = AllenPolicy.from_checkpoint(net, obs_dim=env.obs_dim, critic_priv_dim=P.shape[-1]).eval(); run, rng, R = Runner(p, N), np.random.default_rng(seed), []
    look = lambda: torch.from_numpy(np.array(env.learner_obs()))
    for pause in range(pauses):
        with torch.no_grad():
            for _ in range(GAP + 30 * (pause == 0)):
                L = run.logits(look()); env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended); env.pop_infos()
            o = look(); L = run.logits(o)
        l = L[1].numpy(); M = pick(l, rng, tries); K = M.shape[1]; Q = shared((K, N))
        def one(k):
            def see(_, earned, over):
                with torch.no_grad(): v = judge.get_value(look(), priv=torch.from_numpy(np.array(env.privileged_obs()))).numpy()
                Q[k] = earned + np.where(over | ~np.asarray(env.current_alive()), 0, v * GAMMA ** STEPS)  # dead is worth 0 (D275)
            dice(env, 1000 * seed + pause); play_on(env, run, L, M[:, k], STEPS, GAMMA, (STEPS,), see, True)
        copies([lambda k=k: one(k) for k in range(K)])
        use = env.alive[:, 0] & ((M >= 0).sum(1) > 1)
        R.append(dict(o=o.numpy()[use].astype(np.float16), m=M[use].astype(np.int8), q=np.array(Q).T[use], l=l[use].clip(-1e8), foe=(np.arange(N) // each)[use], arena=np.asarray(env.get_arena_indices())[use]))
    tmp = out + ".part.npz"; np.savez(tmp, foes=np.array(foes), net=net, **{k: np.concatenate([r[k] for r in R]) for k in R[0]}); os.replace(tmp, out)
    return sum(len(r["m"]) for r in R)


def jobs(d: Path, names: list[str]) -> list[tuple]:
    """Sets one after the other; in a set round by round, so that whatever is there when the time is up holds every net against every enemy. The enemies are mixed anew for every net and round"""
    J = []
    for s, p in json.loads((d / "plan.json").read_text()).items():
        if names and s not in names: continue
        for x in p["opps"]:
            if any(w in Path(x).stem.lower() for w in EXAM): raise SystemExit(f"{x}: the exam's bots stay out of what is learned from")
        for r in range(p["rounds"]):
            for i, n in enumerate(p["nets"]):
                g = np.random.default_rng([len(s), r, i]).permutation(p["opps"]).tolist()
                for j in range(0, len(g), FOES):
                    J.append((str(d / s / f"{Path(n).stem}_{r}_{j // FOES}.npz"), n, g[j:j + FOES], abs(hash_(f"{s}{r}{i}{j}")) % 10 ** 6, p.get("tries", TRY)))
    return J


def hash_(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode())


def _one(a):
    t = time.time()
    try: n = record(*a)
    except Exception as e:  # one bad enemy does not end the evening
        import traceback; traceback.print_exc(); return a[0], -1, time.time() - t, repr(e)
    return a[0], n, time.time() - t, ""


def go(d: Path, procs: int, minutes: float, names: list[str]) -> None:
    from multiprocessing import get_context
    J = [j for j in jobs(d, names) if not Path(j[0]).exists()]; t0, n, bad = time.time(), 0, 0
    for j in J: Path(j[0]).parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(J)} jobs to do", flush=True); it = iter(J)
    with get_context("spawn").Pool(procs) as P:  # each gets its next job when it is through with one, and none after the time is up
        left = [P.apply_async(_one, (j,)) for _, j in zip(range(procs), it)]; done = 0
        while left:
            for r in [r for r in left if r.ready()]:
                left.remove(r); f, m, s, why = r.get(); done += 1; n += max(m, 0); bad += m < 0
                print(f"{(time.time() - t0) / 60:.1f} min  {done} of {len(J)}  {Path(f).stem}: {m} moments in {s:.0f} s {why}; {n} in all", flush=True)
                if bad > 5 and bad > done / 4: raise SystemExit("too many jobs fail")
                if (time.time() - t0) / 60 < minutes and (j := next(it, None)): left.append(P.apply_async(_one, (j,)))
            time.sleep(.2)
    print(f"RECORDED {n} moments, {bad} jobs failed, {len(J) - done} left", flush=True)


def ready(out: Path, nets: list[str]) -> None:
    import torch
    from allen_bot.standard import missing, taught
    out.mkdir(parents=True, exist_ok=True)
    for f in nets:
        sd = torch.load(f, map_location="cpu", weights_only=True); torch.save(taught(sd), out / Path(f).name); print(Path(f).name, "was taught", missing(sd))


def swap(out: str, net: str, router: str) -> None:
    """Another router into a finished net that walks where one says. A memory its own router had goes with it"""
    import torch
    from allen_bot.features import SEAT_AT
    from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_obs_dim
    from allen_bot.pushes import PUSH_AT
    from allen_bot.router import taught
    sd = torch.load(net, map_location="cpu", weights_only=True); a = {**arch_from_state_dict(sd), "router_lstm": 0}; said = torch.load(router, map_location="cpu", weights_only=True)
    if not a["router"]: raise ValueError(f"{net} has no router of its own")
    p = AllenPolicy(obs_dim=ckpt_obs_dim(sd), **a); r = p.actor_enc.router
    deaf = () if "enc.edge_input" in said["router"] else (*[SEAT_AT] * a["seat"], *PUSH_AT * a["push"])  # taught before these inputs (D269)
    taught(r, router, unheard=deaf)
    torch.save({k: v for k, v in sd.items() if not k.startswith("actor_enc.router.")} | {"actor_enc.router." + k: v for k, v in r.state_dict().items()}, out)


def rate(d: Path, routers: list[str]) -> dict:
    """What each router's place is worth over the bot's own choice, on the same moments, and the first router against each other one. The error bars count a net against an enemy as one
    measurement (moments of one match resemble each other). Each router is asked as it would sit in a bot: swap()"""
    import tempfile
    import torch
    from allen_bot.goals import GOALS
    from allen_bot.policy import AllenPolicy
    from allen_bot.routerfit import load
    files = sorted(f for f in d.glob("*_*_*.npz") if not f.name.endswith(".part.npz")); O, _, Q, L = load(files); ok = ~torch.isnan(Q); q = torch.nan_to_num(Q); O = O.float()
    own = (torch.softmax(L.masked_fill(~ok, -1e9), 1) * q).sum(1).numpy(); net = np.concatenate([np.full(len(np.load(f)["m"]), f.stem.rsplit("_", 2)[0]) for f in files]); foe = np.concatenate([np.array([Path(str(x)).stem for x in z["foes"]])[z["foe"]] for z in map(np.load, files)])
    cell = np.unique(np.char.add(np.char.add(net, " "), foe), return_inverse=True)[1]; G, out = {}, {}

    def say(name, g, at=None):
        n = np.bincount(cell); m = np.bincount(cell, g - g.mean()); e = 1.96 * float(np.sqrt((m ** 2).sum() * len(n) / max(len(n) - 1, 1))) / len(g); out[name] = float(g.mean()), e
        by = "; ".join(f"{k} {g[net == k].mean():+.3f}" for k in np.unique(net)); top = "" if at is None else " | goes to " + ", ".join(f"{GOALS[i]} {x:.0%}" for x, i in sorted(((float((at == i).mean()), i) for i in range(len(GOALS))), reverse=True)[:6])
        print(f"{name}: {g.mean():+.4f} +- {e:.4f} | {by}{top}", flush=True)
    print(f"{len(O)} moments, {len(np.unique(cell))} pairs of net and enemy. Rating over the bot's own choice:")
    say("always the enemy", q[:, 0].numpy() - own)
    for f in routers:
        with tempfile.TemporaryDirectory() as t:
            swap(f"{t}/x.pt", str(np.load(files[0])["net"]), f); r = AllenPolicy.from_checkpoint(f"{t}/x.pt", obs_dim=O.shape[1], actor_only=True).eval().actor_enc.router
        with torch.no_grad(): at = torch.cat([r.step(o, None)[0].masked_fill(~k, -1e9).argmax(1) for o, k in zip(O.split(1024), ok.split(1024))])
        G[f] = q.gather(1, at[:, None])[:, 0].numpy() - own; say(Path(f).stem, G[f], at.numpy())
    for f in routers[1:]: say(f"{Path(routers[0]).stem} against {Path(f).stem}", G[routers[0]] - G[f])
    return out


def show(d: Path) -> None:
    for s in (d / x for x in json.loads((d / "plan.json").read_text())):  # the folder may hold other things too
        c: dict = {}
        for f in sorted(s.glob("*_*_*.npz")):
            if f.name.endswith(".part.npz"): continue
            c.setdefault(f.stem.rsplit("_", 2)[0], []).append(len(np.load(f)["m"]))
        if c: print(f"{s.name}: {sum(map(sum, c.values()))} moments; " + ", ".join(f"{k} {sum(v)}" for k, v in c.items()))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "ready": ready(Path(a[1]).expanduser(), a[2:])
    elif a[0] == "swap": swap(*(str(Path(x).expanduser()) for x in a[1:4]))
    elif a[0] == "rate": rate(Path(a[1]).expanduser(), [str(Path(x).expanduser()) for x in a[2:]])
    elif a[0] == "go": go(Path(a[1]).expanduser(), int(a[2]), float(a[3]), a[4:])
    else: show(Path(a[1]).expanduser())
