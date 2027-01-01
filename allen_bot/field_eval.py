"""Score a bot against the real tournament field in the tournament harness (D84).

Usage: python -m allen_bot.field_eval AGENT [--field DIR] [--rounds 240] [--procs 8] [--mode both] [--opps a,b]
  AGENT: checkpoint .pt (exported on the fly) | weights .npz | mick | juker
  --mode: how a net picks actions: sampled (as in training), greedy (AllenBotV2's own default) or both. They can score
          very differently; the summary names the better one, which is the one to deploy.
  --field: folder of submission folders (each with bot.json), e.g. a copy of the release branch's
           submissions/. Default: $ALLEN_FIELD or ~/bfu-field. Our own Mick and Juker are always added.
Every pairing plays `rounds` single rounds through `tournament.backends.SimBackend` (1.2 s disc delay,
1.5 spawn offsets, 5400-tick cap), seats alternating, on six duel maps (--maps rooms,maze,enclosed: the tournament's
three, the same rounds as in the exam on six, the others left out; row 218). Prints one JSON line
per opponent and a summary line with the mean round win rate.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from allen_bot.gate import _ci

EVENT_DUEL_MAPS = ["rooms", "maze", "enclosed", "square", "temple", "pinball"]
_C: dict = {}


def sd_backend(be):
    """ALLEN_SD=1.5: matches in `be` start sudden death at 1.5 s (D145: the endgame alone). Unset: the real 45 s."""
    if os.environ.get("ALLEN_SD") and be._env is None:
        import functools
        from bfu_sim.env import BoomerangFuEnv, _load_constants_cached, _resolve_default_data_dir
        c = json.loads(_load_constants_cached(_resolve_default_data_dir() / "game_constants.json")[0])
        c["competition_rules"]["sudden_death_start_s"] = float(os.environ["ALLEN_SD"])
        p = os.path.join(tempfile.mkdtemp(), "game_constants.json")
        with open(p, "w") as f:
            json.dump(c, f)
        be._env_cls = functools.partial(BoomerangFuEnv, constants_path=p)
    return be


def _make(spec: str, seed: int, greedy: bool):
    if spec == "mick" or spec.startswith("mick:"):  # mick:cd,disc = with these from sense.py
        from allen_bot.mickbot import MickBot
        return MickBot(seed=seed, **({"shared": spec[5:]} if spec[5:] else {}))
    if spec == "juker":
        from allen_bot.juker import Juker
        return Juker(seed=seed)
    if spec.endswith(".npz"):
        from allen_bot.submission_v2 import AllenBotV2
        bots = [AllenBotV2(weights_path=x, seed=seed, greedy=greedy) for x in spec.split("+")]
        if len(bots) > 1:  # D131: several nets vote; each button's chances are averaged. Same inputs only (no toggle, no recall inputs)
            assert all(b.rec is None and b.toggle is None and b.memory is None for b in bots), "a vote needs nets with the same inputs"
            fs = [b.logits_from_features for b in bots]
            bots[0].logits_from_features = lambda f: _vote([g(f) for g in fs])
            first = bots[0].reset

            def reset(*a, **k):  # all of them forget the round before
                for b in bots[1:]:
                    b.reset(*a, **k)
                return first(*a, **k)
            bots[0].reset = reset
        return bots[0]
    path, _, bot_spec = spec.partition("|")  # a field submission: "folder|abs spec"
    if path not in sys.path:
        sys.path.append(path)  # after the repo, like the tournament runner
    from training.agents import load_agent
    return load_agent(bot_spec)


def _vote(ls: list) -> list[np.ndarray]:
    """Logits per net and button -> logits of the averaged chances."""
    def soft(z):
        e = np.exp(z - z.max())
        return e / e.sum()
    return [np.log(np.mean([soft(z[k]) for z in ls], 0) + 1e-12) for k in range(len(ls[0]))]


def _round(a):
    me, opp, k, seed, greedy = a
    from tournament.backends import SimBackend

    arena = EVENT_DUEL_MAPS[(k // 2) % len(EVENT_DUEL_MAPS)]
    if ("be", arena) not in _C:
        _C[("be", arena)] = sd_backend(SimBackend(record_replays=False))
    be = _C[("be", arena)]
    key, mkey = ("opp", opp), ("me", me, greedy)
    if key not in _C:  # bots are built once per process, like the tournament runner does
        _C[key] = _make(opp, seed + 101, True)
    if mkey not in _C:
        _C[mkey] = _make(me, seed, greedy)
    A, B = _C[mkey], _C[key]
    A.seed = seed  # our bots reseed from this in reset()
    seat = k % 2
    r = be.play_round([A, B] if seat == 0 else [B, A], arena, seed)
    return (float(r.winner_seat == seat), float(r.winner_seat is None), r.ticks, arena, seat, bool(r.timed_out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("agent")
    ap.add_argument("--field", default=os.environ.get("ALLEN_FIELD", os.path.expanduser("~/bfu-field")))
    ap.add_argument("--rounds", type=int, default=240)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--mode", choices=("sampled", "greedy", "both"), default="both")
    ap.add_argument("--opps", default="", help="comma list of opponent names to keep (default: all)")
    ap.add_argument("--maps", default="", help="comma list of maps; empty: all six, as every score before 2027-01-01")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    me = a.agent
    if me.endswith(".pt"):
        from allen_bot.submission_v2 import export
        d = tempfile.mkdtemp()
        me = "+".join(os.path.join(d, f"me{i}.npz") for i in range(len(a.agent.split("+"))))
        for ck, out_npz in zip(a.agent.split("+"), me.split("+")):
            export(ck, out_npz)
    from tournament.submissions import find_submissions

    opps = {"Mick (ours)": "mick", "Juker (ours)": "juker"}
    if Path(a.field).is_dir():
        ents, problems = find_submissions(Path(a.field))
        for p in problems:
            print(f"field problem: {p}", flush=True)
        for e in ents:
            if e["owner"] != "allen":
                opps[e["name"]] = f'{e["path"]}|{e["spec"]}'
    else:
        print(f"note: no field folder at {a.field}; scoring vs our own bots only", flush=True)
    if a.opps:
        keep = {x.strip().lower() for x in a.opps.split(",")}
        opps = {n: s for n, s in opps.items() if any(k in n.lower() for k in keep)}
    modes = ["scripted"] if a.agent.split(":")[0] in ("mick", "juker") else ["sampled", "greedy"] if a.mode == "both" else [a.mode]
    out: dict = {}
    a.rounds = max(12, round(a.rounds / 12) * 12)  # both seats on all maps equally often
    from allen_bot.quickexam import available, exam, numbers_on
    numbers = numbers_on(a.maps, a.rounds)
    quick = me.endswith(".npz") and "+" not in me and os.environ.get("ALLEN_OLD_EXAM") != "1" and available()  # the same rounds, side by side: a fifth of the time
    if quick:
        got: dict = {}
        for (m, o, k, _), w, why, t in exam({**{m: ("net", me, m == "greedy") for m in modes}, **{o: ("bot", spec) for o, spec in opps.items()}},
                                            [(m, o, k, a.seed + 7 * k) for m in modes for k in numbers for o in opps], a.procs, 8):
            got.setdefault((m, o), []).append((float(w == k % 2), float(w is None), t, EVENT_DUEL_MAPS[(k // 2) % len(EVENT_DUEL_MAPS)], k % 2, w is None and why == [None, None]))
    with contextlib.nullcontext() if quick else get_context("spawn").Pool(a.procs) as pool:
        for mode in modes:
            res = {}
            for name, spec in opps.items():
                R = got[mode, name] if quick else pool.map(_round, [(me, spec, k, a.seed + 7 * k, mode == "greedy") for k in numbers], chunksize=4)
                n = len(R)
                w = sum(r[0] for r in R) / n
                row = dict(opp=name, mode=mode, rounds=n, win=round(w, 3), ci95=round(_ci(w, n), 3),
                           draw=round(sum(r[1] for r in R) / n, 3), timeouts=sum(r[5] for r in R),
                           seat0=round(sum(r[0] for r in R if r[4] == 0) / max(1, sum(r[4] == 0 for r in R)), 3),
                           seat1=round(sum(r[0] for r in R if r[4] == 1) / max(1, sum(r[4] == 1 for r in R)), 3),
                           maps={m: round(sum(r[0] for r in R if r[3] == m) / max(1, sum(r[3] == m for r in R)), 2) for m in EVENT_DUEL_MAPS if any(r[3] == m for r in R)})
                res[name] = row
                print(json.dumps(row), flush=True)
            out[mode] = dict(mean_win=round(sum(r["win"] for r in res.values()) / max(1, len(res)), 3),
                             per_opp={n: r["win"] for n, r in res.items()}, rows=res)
    best = max(out, key=lambda m: out[m]["mean_win"])
    summ = dict(agent=a.agent.split("runs/")[-1], best_mode=best, **{m: {k: o[k] for k in ("mean_win", "per_opp")} for m, o in out.items()})
    print("FIELD", json.dumps(summ), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summ, "modes": out}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
