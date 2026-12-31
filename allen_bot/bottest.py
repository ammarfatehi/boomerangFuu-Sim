"""How long the match bot (submission_v2.py) thinks, part by part, and the proof that a faster one plays the same. Speed work and tests only.
  python -m allen_bot.bottest record NET.npz ROUNDS.pkl [--rounds 12]     real rounds of the net against itself on the six maps: what one seat saw every tick
  python -m allen_bot.bottest time NET.npz ROUNDS.pkl [--prof]            ms a decision of every part, on those rounds
  python -m allen_bot.bottest hash NET.npz ROUNDS.pkl [--out FILE.npz]    a digest of every input and every button; --out: the net's answers too, to compare with --against
What the bot sees comes from the file, so two versions of the bot get the same rounds whatever they press."""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import hashlib
import pickle
import time

import numpy as np

MAPS = ["rooms", "maze", "enclosed", "square", "temple", "pinball"]


def weights(path: str) -> str:
    if not path.endswith(".pt"):
        return path
    from allen_bot.submission_v2 import export
    out = f"{os.environ.get('TMPDIR', '/tmp')}/bottest_{os.getpid()}.npz"
    export(path, out)
    return out


def record(net: str, out: str, rounds: int, seed: int) -> None:
    from allen_bot.submission_v2 import AllenBotV2
    from tournament.backends import SimBackend

    class Seen(AllenBotV2):
        log: list = []

        def on_round_start(self, map_info):
            super().on_round_start(map_info)
            self.now = dict(info=pickle.dumps(map_info), obs=[], state=[])
            if self.keep:
                self.log.append(self.now)

        def act(self, obs):
            self.now["obs"].append(np.array(obs, np.float32)), self.now["state"].append(pickle.dumps(self._map_state))
            return super().act(obs)
    be, bots = SimBackend(record_replays=False), [Seen(net, greedy=False, seed=k) for k in (1, 2)]
    for k in range(rounds):
        bots[0].keep, bots[1].keep = k % 2 == 0, k % 2 == 1
        for b in bots:
            b.seed = seed + k
        be.play_round(bots, MAPS[k % len(MAPS)], seed + k)
    log = [dict(r, obs=np.stack(r["obs"])) for r in Seen.log]
    pickle.dump(log, open(out, "wb"))
    print(f"{len(log)} rounds, {sum(len(r['obs']) for r in log)} ticks -> {out}")


def replay(bot, log, seen=None, most: int | None = None):
    """Feeds the rounds to the bot -> its buttons (T, 5). seen: gets the features and the net's answers of every decision"""
    out, n = [], 0
    if seen is not None:
        inner = bot.logits_from_features

        def tapped(feat):
            z = inner(feat)
            seen.append((np.array(feat, np.float32), np.concatenate([np.ravel(x) for x in z]).astype(np.float32)))
            return z
        bot.logits_from_features = tapped
    for r in log:
        bot.reset(), bot.on_round_start(pickle.loads(r["info"]))
        for o, s in zip(r["obs"], r["state"]):
            bot.observe_map(pickle.loads(s))
            out.append(bot.act(o))
            n += 1
            if most and n >= most:
                return np.stack(out)
    return np.stack(out)


def parts(bot, tm) -> None:
    from allen_bot import dashpath, features, inputfix, submission_v2 as S
    from allen_bot.livemap import LiveMap
    B = type(bot)
    for name, label in (("_decide", "the rest of deciding"), ("logits", "inputs: put together"), ("_grid_obs", "inputs: map picture"), ("logits_from_features", "rules of the menu"), ("_encode_features", "net"), ("_remember", "net")):
        tm.wrap(B, name, label)
    tm.wrap(features.FeatureExtractor, "transform", "inputs: features.py"), tm.wrap(LiveMap, "sync", "inputs: livemap")
    tm.wrap(inputfix.ObsFix, "update", "inputs: inputfix"), tm.wrap(dashpath.Dashes, "update", "inputs: dashes")
    for n in ("rollout_dash", "rollout_discs", "rollout_steered"):
        for m in (features, inputfix):
            if hasattr(m, n):
                tm.wrap(m, n, f"inputs: {n}")
    for nav in {type(z) for z in [bot._zonenav] if z is not None}:
        tm.wrap(nav, "biased_feats", "inputs: route")
    if bot._truth is not None:
        from allen_bot import maptruth
        tm.wrap(maptruth.MapTruth, "repair", "inputs: map truth"), tm.wrap(maptruth, "put_edge", "inputs: map truth")
    from allen_bot import edges, pushes
    tm.wrap(pushes, "put_push", "inputs: push"), tm.wrap(edges, "put_edges", "inputs: edge")
    tm.wrap(S, "decode_menu", "buttons from the move")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("record", "time", "hash")), ap.add_argument("net"), ap.add_argument("rounds_file")
    ap.add_argument("--rounds", type=int, default=12), ap.add_argument("--seed", type=int, default=4242), ap.add_argument("--prof", action="store_true")
    ap.add_argument("--out"), ap.add_argument("--against"), ap.add_argument("--most", type=int, default=0, help="ticks")
    a = ap.parse_args()
    net = weights(a.net)
    if a.what == "record":
        return record(net, a.rounds_file, a.rounds, a.seed)
    from allen_bot.submission_v2 import AllenBotV2
    log = pickle.load(open(a.rounds_file, "rb"))
    bot = AllenBotV2(net, greedy=False)
    if a.what == "hash":
        seen: list = []
        acts = replay(bot, log, seen, a.most or None)
        feat, z = np.stack([s[0] for s in seen]), np.stack([s[1] for s in seen])
        h = lambda x: hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()[:12]
        print(f"{len(acts)} ticks, {len(feat)} decisions: inputs {h(feat)} answers {h(z)} buttons {h(acts)}")
        if a.out:
            np.savez(a.out, feat=feat, z=z, acts=acts)
        if a.against:
            b = np.load(a.against)
            same = b["feat"].shape == feat.shape
            print(f"against {a.against}: inputs {'the same bits' if same and np.array_equal(b['feat'], feat) else 'DIFFERENT in columns ' + str(np.unique(np.nonzero(b['feat'] != feat)[1])[:20]) if same else 'OTHER SHAPE'}; "
                  f"answers at most {np.abs(b['z'] - z).max():.2e} apart; buttons differ on {(b['acts'] != acts).any(-1).sum()} of {len(acts)} ticks")
        return
    replay(bot, log[:1], most=200)  # everything is loaded and warm
    pc = time.perf_counter
    t, start = [], []
    if not a.prof:
        for r in log:  # as the harness sees it: act() alone, the thinking ticks
            info = pickle.loads(r["info"])
            b = pc(); bot.reset(), bot.on_round_start(info); start.append(pc() - b)
            for k, (o, s) in enumerate(zip(r["obs"], r["state"])):
                bot.observe_map(pickle.loads(s))
                b = pc(); bot.act(o); b = pc() - b
                if k % bot.frame_skip == 0:
                    t.append(b)
        t = np.array(t) * 1e3
        print(f"a decision: mean {t.mean():.3f} ms, half under {np.median(t):.3f}, 95% under {np.percentile(t, 95):.3f}, the slowest {t.max():.1f}  ({len(t)} decisions, {len(log)} rounds; every second tick is one)")
        print(f"start of a round: {np.mean(start) * 1e3:.0f} ms on average, at most {np.max(start) * 1e3:.0f}")
        from allen_bot.speedtest import Timers
        tm = Timers()
        parts(bot, tm)
        replay(bot, log)
        n = tm.n["inputs: put together"]
        for k, v in sorted(tm.t.items(), key=lambda kv: -kv[1]):
            print(f"  {v / n * 1e3:7.3f} ms {tm.n[k] / n:5.2f}x  {k}")
        return
    import cProfile
    import pstats
    prof = cProfile.Profile()
    prof.enable(), replay(bot, log), prof.disable()
    pstats.Stats(prof).strip_dirs().sort_stats("tottime").print_stats(40)


if __name__ == "__main__":
    main()
