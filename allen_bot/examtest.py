"""Where the exam's time goes, and a fingerprint of its results: python -m allen_bot.examtest NET.pt|NET.npz GAMES [OPP,OPP] [--prof]     (measurement only)

Plays the real games of mickcheese.py in this process and splits a game into our bot (feature code, net), the opponent and the simulator. The digest
covers winner, length and causes of death of every game: equal digests = the same games.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time

for k, v in dict(OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", ALLEN_BIAS_DIR="1", ALLEN_RUST_BOTS="1", ALLEN_MENU_OPEN="0",
                 ALLEN_ARENAS="rooms,maze,enclosed,square,temple,pinball").items():
    os.environ.setdefault(k, v)
os.environ.setdefault("FLD", os.path.expanduser("~/bfu-field"))


def main() -> None:
    from pathlib import Path

    from allen_bot import field_eval as F, mickcheese as X, submission_v2 as S
    from tournament.submissions import find_submissions
    net, n = sys.argv[1], int(sys.argv[2])
    who = (sys.argv[3] if len(sys.argv) > 3 and sys.argv[3][0] != "-" else "ammar,chiraag,self").split(",")
    if net.endswith(".pt"):
        S.export(net, f"/tmp/examtest_{os.getpid()}.npz")
        net = f"/tmp/examtest_{os.getpid()}.npz"
    subs = {e["name"]: f'{e["path"]}|{e["spec"]}' for e in find_submissions(Path(X.FIELD))[0] if e["owner"] != "allen"}
    subs["Juker"], subs["Mick"] = "juker", "mick"
    opps = [next(o for o in subs if w in o.lower()) for w in who]
    s0 = int(os.environ.get("SEED0", 9700000))
    t = {}

    def timed(o, m, label):
        f = getattr(o, m)

        def g(*a, **k):
            b = time.perf_counter()
            r = f(*a, **k)
            t[label] = t.get(label, 0.0) + time.perf_counter() - b
            return r
        setattr(o, m, g)
    X.go((net, opps[0], subs[opps[0]], 1, 1))  # loads everything
    be, prof = F._C["be"], None
    timed(be._env, "step", "simulator")
    if "--prof" in sys.argv:
        import cProfile
        prof = cProfile.Profile()
    else:
        timed(S.AllenBotV2, "logits_from_features", "  of it the net")
    h, ticks, t0 = hashlib.sha1(), 0.0, time.perf_counter()
    done = set()
    if prof:
        prof.enable()
    for k in range(n):
        for o in opps:
            r = X.go((net, o, subs[o], k, s0 + 7 * k)) if o in done else None
            if r is None:  # first game of an opponent: make it, then hang the clocks on it
                done.add(o)
                r = X.go((net, o, subs[o], k, s0 + 7 * k))
                if not prof:
                    timed(F._C[("o", subs[o])], "act", f"opponent {o[:14]}")
                    if len(done) == 1:
                        timed(F._C[("m", net)], "act", "our bot")
            h.update(repr(r[2:]).encode())
            ticks += r[7] * 60
    s = time.perf_counter() - t0
    if prof:
        prof.disable()
        import pstats
        pstats.Stats(prof).strip_dirs().sort_stats("tottime").print_stats(45)
    print(f"{n} x {len(opps)} games in {s:.1f} s, {ticks:.0f} ticks: {s / ticks * 1e3:.3f} ms a tick, {ticks / 60 / s:.1f}x real time   digest {h.hexdigest()[:16]}")
    for k, v in sorted(t.items(), key=lambda kv: -kv[1]):
        print(f"  {v / s * 100:5.1f}%  {v / ticks * 1e3:7.3f} ms a tick  {k}")


if __name__ == "__main__":
    main()
