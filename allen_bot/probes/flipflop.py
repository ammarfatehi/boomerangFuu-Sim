"""Row 239 (Allen: "figure out why it flip-flops"): how often does the auto router change its mind, does he still get his boomerang, and does he win more when it changes less? Nothing is trained in between.
   python -m allen_bot.probes.flipflop count NET.pt FOE.pt,FOE.pt.. SECONDS WAY[,WAY ..]      matches as in training
   python -m allen_bot.probes.flipflop exam  NET.pt FOE.pt,FOE.pt.. ROUNDS PROCS WAY[,WAY ..] wins, the same rounds for each way
   WAY: now | walkcover (D328: cover as it was) | FILE.npz (another router, see routertrain.py)   Enemies without a router of their own, else theirs changes too"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

EACH = 12


def env_of(way: str) -> dict:
    e = {"ALLEN_ARENAS": "rooms,maze,enclosed", "ALLEN_MENU_OPEN": "0", "ALLEN_RUST_BOTS": "1"}
    for x in way.split("+"):
        if x == "walkcover": e["ALLEN_COVER"] = "0"
        elif x.endswith(".npz"): e["ALLEN_ROUTER"] = os.path.expanduser(x)
        elif x != "now": raise SystemExit(f"way {x}?")
    return e


def count(net: str, foes: list, seconds: int, seed: int = 7) -> dict:
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    LIES = 9  # of a boomerang's numbers: it is on the ground
    from allen_bot.features import DISC_FEAT_DIM as W, DISC_SLICE_START as D
    from allen_bot.goals import TAKE
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    N = EACH * len(foes); env, p = _duel(net, foes, N, seed, each=EACH); run = Runner(p, N); last = np.full(N, -1); left = np.full((N, 13), -99); R = np.arange(N)
    c = dict.fromkeys("alive change back out out_change lie lie_change".split(), 0); since = np.full(N, -1); got, wait, lost = 0, [], 0
    for t in range(seconds * 30):
        with torch.no_grad():
            x = np.array(env.learner_obs()); L = run.logits(torch.from_numpy(x))
        g = env.navigator.goals.goal[:N].copy(); q = x[:, D:D + 12 * W].reshape(N, 12, W); un = x[:, 6] < .5; lie = un & ((q[..., 6] > .5) & (q[..., 7] > TAKE) & (q[..., LIES] > .5)).any(1); ch = (last >= 0) & (g >= 0) & (g != last); back = ch & (t - left[R, np.maximum(g, 0)] <= 15)
        left[R[ch], last[ch]] = t; c["alive"] += N; c["change"] += ch.sum(); c["back"] += back.sum(); c["out"] += un.sum(); c["out_change"] += (ch & un).sum(); c["lie"] += lie.sum(); c["lie_change"] += (ch & lie).sum(); last = g
        have = (since >= 0) & ~un; wait += (t - since[have]).tolist(); got += have.sum(); since[have] = -1; since[lie & (since < 0)] = t
        env.step(np.stack([torch.multinomial(torch.softmax(y, -1), 1)[:, 0].numpy() for y in L], -1)); run.reset(env.ended); e = np.asarray(env.ended, bool); lost += (since[e] >= 0).sum(); since[e] = -1; last[e] = -1; left[e] = -99; env.pop_infos()
    return dict(a_second=30 * c["change"] / c["alive"], back=c["back"] / max(c["change"], 1), a_second_lying=30 * c["lie_change"] / max(c["lie"], 1), unarmed=c["out"] / c["alive"], lying=c["lie"] / c["alive"], times=int(got + lost), fetched=float(got / max(got + lost, 1)), wait=float(np.mean(wait) / 30) if wait else 0.0)


if __name__ == "__main__":
    seed = 9700000
    if "--seed" in sys.argv: i = sys.argv.index("--seed"); seed = int(sys.argv[i + 1]); del sys.argv[i:i + 2]  # other rounds than the usual ones
    how, net, foes, n, *more = sys.argv[1:]; net = os.path.expanduser(net); foes = [os.path.expanduser(f) for f in foes.split(",")]
    if how == "one": print(json.dumps(count(net, foes, int(n)))); raise SystemExit
    ways = more[-1].split(","); d = tempfile.mkdtemp(); run = []
    for w in ways:
        cmd = ["-m", "allen_bot.probes.flipflop", "one", net, ",".join(foes), n] if how == "count" else ["-m", "allen_bot.quickexam", net, "--vs", ",".join(foes), "--maps", "rooms,maze,enclosed", "--rounds", n, "--procs", more[0], "--seed", str(seed), "--json", f"{d}/{ways.index(w)}.json"]
        run.append(subprocess.Popen([sys.executable, "-W", "ignore", *cmd], env={**os.environ, **env_of(w)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    base = None
    for w, r in zip(ways, run):
        out, err = r.communicate()
        if r.returncode: print(w, "FAILED", err[-800:]); continue
        if how == "count":
            z = json.loads(out.strip().splitlines()[-1]); print(f"{w:16s} changes a second {z['a_second']:.1f}, back to the one of half a second ago {z['back']:.0%}; while one lies there {z['a_second_lying']:.1f} | unarmed {z['unarmed']:.0%} of the time; one lay there {z['times']} times, fetched {z['fetched']:.0%}, after {z['wait']:.2f} s", flush=True)
        else:
            J = json.load(open(f"{d}/{ways.index(w)}.json")); v = {k: 100 * float(x["win"]) for k, x in J.items() if isinstance(x, dict) and "win" in x}; m = np.mean(list(v.values())); base = m if base is None else base
            print(f"{w:16s} wins {m:.1f} ({m - base:+.1f}) | " + " ".join(f"{k.split(' vs ')[-1].split('/')[-1][:9]} {x:.0f}" for k, x in v.items()), flush=True)
    print("DONE")
