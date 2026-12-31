"""Ends a training that is obviously bad (IDEAS rows 169, 178). `bfu start` looks at every run of a plan once a minute; `cut = false` in the plan turns it off.
Allen, 2026-12-30: "If they are clearly worse than our existing ones, then we should just kill the run"; 2026-12-31: "we should keep something ongoing where we cut runs that are obviously bad".

  python -m allen_bot.curvewatch RUN_DIR ...      what it would say about these runs, finished or not

Win rate = the mean over the opponents (`opp/win`), averaged over the last quarter million steps before every half million. Two marks in a row, never before 1.5M:
  normal pay    GAP points or more under the middle of the NEAR most similar finished runs with the same opponents, length, maps and kind of start on this machine, and further than
                their own spread (3 x MAD); AT_ONCE points under it, one mark is enough. Fewer than FOUR of them: nothing is said
  special pay   (--bias: practice bots; many good ones look bad for millions of steps, SK_118 37% at 3M, 87% at the end, so others are no measure)  FALL points under its own best,
                or FARM points under it while its rounds got LONG times longer than at the start, SECONDS s at least: it collects pay and does not finish the round (D268)
Tried on December's finished runs, each against the others: of 271 with normal pay 13 are cut, 3 of these ended within 3 points of the middle (NB_s1, TH_s5, OV_s5). Of 154 with special pay the first
rule takes 6, none of which came back; the second was fitted to the three bots that farmed, so what it does to new ones is not known.
A cut run keeps its checkpoints and resume.pt."""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

HALF, FIRST = 500_000, 1_500_000
GAP, MAD, FOUR = 10.0, 3 * 1.4826, 4
AT_ONCE = 20.0  # so far under the middle one mark is enough
NEAR = 16  # of the runs of the same kind, those whose other settings are most like this one's: the recipes of early December were weaker
NO_SETTING = {"seed", "out", "stop_at", "init", "env_vars", "snapshot_every", "workers"}
FALL, FARM, LONG, SECONDS = 20.0, 10.0, 2.3, 22.0
WORD = "clearly worse"  # how STOPPED.txt begins; bfu_there.py knows a cut by it


def curve(run: str | Path) -> dict[int, tuple[float, float]]:
    """{mark: (win rate in percent, seconds a round)}, only marks that are complete"""
    v: dict[int, list] = {}
    last = 0
    with open(Path(run) / "metrics.jsonl") as f:
        for x in f:
            if not x.endswith("\n"):
                break  # half written
            try:
                r = json.loads(x)
            except ValueError:
                continue
            last, w, s = r.get("step", last), r.get("opp/win"), r.get("opp/seconds")
            m = -(-last // HALF) * HALF
            if w and None not in w and m - HALF / 2 < last <= m:
                v.setdefault(m, []).append((100 * sum(w) / len(w), sum(s) / len(s) if s and None not in s else 0.0))
    return {m: (sum(a for a, _ in x) / len(x), sum(b for _, b in x) / len(x)) for m, x in v.items() if last >= m}


def settings(run: str | Path) -> dict:
    try:
        return json.loads((Path(run) / "args.json").read_text())
    except (OSError, ValueError):
        return {}


def kind(a: dict) -> tuple:
    """Runs with the same one can be held against each other. Nets called final.pt go by the run they are of."""
    name = lambda p: "/".join(str(p).split("/")[-2:]) if str(p).endswith("final.pt") else str(p).split("/")[-1]
    return (tuple(map(name, a.get("pool_ckpts") or [])), tuple(a.get("pool_weights") or []), bool(a.get("init")), a.get("total"), a.get("active_players"), (a.get("env_vars") or {}).get("ALLEN_ARENAS"))


def others(run: str | Path, src: Path) -> list[dict]:
    """The curves of the finished runs of the same kind; copies of one run count once"""
    run = Path(run).resolve()
    a, out, seen = settings(run), [], set()
    if not a.get("pool_ckpts") or a.get("bias"):
        return []
    for d in src.glob("*/runs/xs/*/"):
        if d.resolve() == run or d.name.startswith(("TRY_", "SM")) or not (d / "final.pt").exists() or (d / "STOPPED.txt").exists():
            continue
        b = settings(d)
        if b.get("bias") or kind(b) != kind(a):
            continue
        try:
            c = curve(d)
        except OSError:
            continue
        if c and (k := tuple(sorted(c.items()))) not in seen:
            seen.add(k)
            out.append((sum(a.get(x) != b.get(x) for x in {*a, *b} - NO_SETTING), len(out), c))
    out.sort()
    return [c for far, _, c in out if far <= out[min(NEAR, len(out)) - 1][0]]


def verdict(c: dict, refs: list[dict], special: bool = False) -> str:
    """Why to end it, or "" """
    marks, low, best = sorted(c), 0, 0.0
    for m in marks:
        w, s = c[m]
        why = ""
        if special:
            s0 = c[marks[0]][1]
            if best - w >= FALL:
                why = f"wins {w:.0f}%, it had {best:.0f}%"
            elif best - w >= FARM and s0 and s >= max(SECONDS, LONG * s0):
                why = f"wins {w:.0f}%, it had {best:.0f}%, and its rounds last {s:.0f} s instead of {s0:.0f}: it collects its pay and does not finish the round"
            best = max(best, w)
        elif len(v := [q[m][0] for q in refs if m in q]) >= FOUR:
            mid = statistics.median(v)
            if mid - w >= max(GAP, MAD * statistics.median(abs(x - mid) for x in v)):
                why = f"wins {w:.0f}%, the middle of {len(v)} runs like it had {mid:.0f}% there"
                low += mid - w >= AT_ONCE
        low = low + 1 if why and m >= FIRST else 0
        if low >= 2:
            return f"{WORD} at {m / 1e6:.1f}M: {why}"
    return ""


class Watch:
    """Looks at one run again and again"""

    def __init__(self, run: str | Path, src: Path) -> None:
        self.run, self.src, self.refs, self.seen = Path(run), src, None, 0

    def look(self) -> str:
        f = self.run / "metrics.jsonl"
        if not f.exists() or not (a := settings(self.run)):
            return ""
        c = curve(self.run)
        if not c or max(c) < FIRST or max(c) == self.seen:
            return ""
        self.seen = max(c)
        if self.refs is None or len(self.refs) < FOUR:
            self.refs = others(self.run, self.src)
        return verdict(c, self.refs, bool(a.get("bias")))


if __name__ == "__main__":
    for r in sys.argv[1:]:
        n = others(r, Path(os.environ.get("BFU_SRC") or Path.home() / "src"))
        print(Path(r).name, "|", verdict(curve(r), n, bool(settings(r).get("bias"))) or "goes on", f"| {len(n)} runs like it")
