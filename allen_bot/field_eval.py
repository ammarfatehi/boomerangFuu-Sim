"""Score a bot against the real tournament field in the tournament harness (D84).

Usage: python -m allen_bot.field_eval AGENT [--field DIR] [--rounds 240] [--procs 8] [--greedy] [--opps a,b]
  AGENT: checkpoint .pt (exported on the fly; sampled unless --greedy) | weights .npz | mick | juker
  --field: folder of submission folders (each with bot.json), e.g. a copy of the release branch's
           submissions/. Default: $ALLEN_FIELD or ~/bfu-field. Our own Mick and Juker are always added.
Every pairing plays `rounds` single rounds through `tournament.backends.SimBackend` (1.2 s disc delay,
1.5 spawn offsets, 5400-tick cap), seats alternating, on the six event duel maps. Prints one JSON line
per opponent and a summary line with the mean round win rate.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

EVENT_DUEL_MAPS = ["rooms", "maze", "enclosed", "square", "temple", "pinball"]
_C: dict = {}


def _make(spec: str, seed: int, greedy: bool):
    if spec == "mick":
        from allen_bot.mickbot import MickBot
        return MickBot(seed=seed)
    if spec == "juker":
        from allen_bot.juker import Juker
        return Juker(seed=seed)
    if spec.endswith(".npz"):
        from allen_bot.submission_v2 import AllenBotV2
        return AllenBotV2(weights_path=spec, seed=seed, greedy=greedy)
    path, _, bot_spec = spec.partition("|")  # a field submission: "folder|abs spec"
    if path not in sys.path:
        sys.path.insert(0, path)
    from training.agents import load_agent
    return load_agent(bot_spec)


def _round(a):
    me, opp, k, seed, greedy = a
    from tournament.backends import SimBackend

    arena = EVENT_DUEL_MAPS[(k // 2) % len(EVENT_DUEL_MAPS)]
    be = _C.setdefault(("be", arena), SimBackend(record_replays=False))
    key = ("opp", opp)
    if key not in _C:  # field bots are built once per process, like the tournament runner does
        _C[key] = _make(opp, seed + 101, True)
    A, B = _make(me, seed, greedy), _C[key]
    seat = k % 2
    r = be.play_round([A, B] if seat == 0 else [B, A], arena, seed)
    return (float(r.winner_seat == seat), float(r.winner_seat is None), r.ticks, arena, seat, bool(r.timed_out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("agent")
    ap.add_argument("--field", default=os.environ.get("ALLEN_FIELD", os.path.expanduser("~/bfu-field")))
    ap.add_argument("--rounds", type=int, default=240)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--opps", default="", help="comma list of opponent names to keep (default: all)")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    me = a.agent
    if me.endswith(".pt"):
        from allen_bot.submission_v2 import export
        me = os.path.join(tempfile.mkdtemp(), "me.npz")
        export(a.agent, me)
    from tournament.submissions import find_submissions

    opps = {"Mick (ours)": "mick", "Juker (ours)": "juker"}
    if Path(a.field).is_dir():
        ents, _ = find_submissions(Path(a.field))
        for e in ents:
            if e["owner"] != "allen":
                opps[e["name"]] = f'{e["path"]}|{e["spec"]}'
    else:
        print(f"note: no field folder at {a.field}; scoring vs our own bots only", flush=True)
    if a.opps:
        keep = {x.strip().lower() for x in a.opps.split(",")}
        opps = {n: s for n, s in opps.items() if any(k in n.lower() for k in keep)}
    res, means = {}, []
    with get_context("spawn").Pool(a.procs) as pool:
        for name, spec in opps.items():
            R = pool.map(_round, [(me, spec, k, a.seed + 7 * k, a.greedy) for k in range(a.rounds)], chunksize=4)
            n = len(R)
            w = sum(r[0] for r in R) / n
            row = dict(opp=name, rounds=n, win=round(w, 3), ci95=round(1.96 * math.sqrt(max(w * (1 - w), 1e-9) / n), 3),
                       draw=round(sum(r[1] for r in R) / n, 3), timeouts=sum(r[5] for r in R),
                       seat0=round(sum(r[0] for r in R if r[4] == 0) / max(1, sum(r[4] == 0 for r in R)), 3),
                       seat1=round(sum(r[0] for r in R if r[4] == 1) / max(1, sum(r[4] == 1 for r in R)), 3),
                       maps={m: round(sum(r[0] for r in R if r[3] == m) / max(1, sum(r[3] == m for r in R)), 2) for m in EVENT_DUEL_MAPS})
            res[name] = row
            means.append(w)
            print(json.dumps(row), flush=True)
    summ = dict(agent=a.agent.split("runs/")[-1], greedy=a.greedy, mean_win=round(sum(means) / max(1, len(means)), 3),
                per_opp={n: r["win"] for n, r in res.items()})
    print("FIELD", json.dumps(summ), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summ, "rows": res}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
