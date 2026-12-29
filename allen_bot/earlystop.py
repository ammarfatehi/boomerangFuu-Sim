"""D210: ends an exploiter run that is going nowhere (Allen: "kill it early so that if it drops below like 40% win rate [...] not just like a quick spike, but [...] it's clearly going down").
The win rate is that of the last 400 rounds against the frozen net, compared with the one half a million steps before; two such numbers differ by .035 (sd) by luck alone at most.
  a normal bot   stops below 40% when it has lost 8 points or more in that time (from 0.6M), or gained less than 3 (from 1.2M); also when it fought fewer than 150 rounds by 1M: it stands off
  a bot that pays for its dashes falls at first (RW_1: 4% at 0.4M, 33% at 3M), so it gets up to 6M and is looked at once a million from 2M on: it stops below 40% unless it gained 3 points in
                 the last million, and it is done at 65%
  D216: with a second enemy only the rounds against our net count (opp/first); and a bot whose rounds begin in its own situation is never stopped as good, for that situation may be a gift.
  D221: a bot that ends its run while it still climbs gets a second leg (rwq.sh): in round 2 RW_70 went from 8% to 56% in 6M and was still climbing, RW_67 stood at 73% when its 2M were over
  python -m allen_bot.earlystop RUN_DIR normal|long [GOOD]     (ends with the trainer)
  python -m allen_bot.earlystop RUN_DIR rising                 exit 0: a second leg is worth it"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

M = 1_000_000


def against(d: dict) -> tuple[float, int]:
    w = d.get("opp/first") or [None, 0]
    return (w[0], w[1]) if w[0] is not None else (d["train/win"], d.get("train/episodes_window", 0))


def decide(recs: list[dict], kind: str, good: float = .65) -> str | None:
    """recs: metrics.jsonl so far -> why to stop now, or None"""
    r = [(d["step"], *against(d)) for d in recs if "train/win" in d]
    if not r:
        return None
    step, win, n = r[-1]; back = lambda s: next((w for t, w, k in reversed(r) if t <= s and k >= 400), None)  # only full windows compare
    if kind == "long":
        if step < 2 * M or len(r) < 2 or r[-2][0] // M == step // M or n < 400:
            return None
        old = back(step - M)
        if win >= good:
            return f"GOOD {win:.2f} at {step / M:.1f}M"
        return f"BAD {win:.2f} at {step / M:.1f}M, {old:.2f} a million before" if win < .40 and old is not None and win - old < .03 else None
    if step >= M and n < 150:
        return f"BAD stands off: {n:.0f} rounds by {step / M:.1f}M"
    old = back(step - M // 2)
    if step < .6 * M or n < 400 or win >= .40 or old is None:
        return None
    if old - win >= .08 or (step >= 1.2 * M and win - old < .03):
        return f"BAD {win:.2f} at {step / M:.1f}M, {old:.2f} half a million before"
    return None


def rising(recs: list[dict]) -> bool:
    """Wins half of its rounds or more at the end of its run, and 3 points more than a million steps before."""
    r = [(d["step"], *against(d)) for d in recs if "train/win" in d]
    if not r or r[-1][2] < 400: return False
    step, win, _ = r[-1]; old = next((w for t, w, k in reversed(r) if t <= step - M and k >= 400), None)
    return old is not None and win >= .50 and win - old >= .03


def replay(recs: list[dict], kind: str, good: float = .65) -> str | None:
    return next((x for x in (decide(recs[:i], kind, good) for i in range(1, len(recs) + 1)) if x), None)


def main() -> None:
    if sys.argv[2] == "rising":
        d = Path(sys.argv[1]); sys.exit(0 if (d / "final.pt").exists() and not (d / "STOPPED.txt").exists() and rising([json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.endswith("}")]) else 1)
    from allen_bot.preflight import _stop
    d, kind, good = Path(sys.argv[1]), sys.argv[2], float((sys.argv[3:] or [.65])[0]); find = lambda: subprocess.run(["pgrep", "-f", f"allen_bot.train_ppo .*--out runs/xs/{d.name} "], capture_output=True, text=True).stdout.split()
    t0 = time.time(); seen = 0
    while time.time() - t0 < 4 * 3600:
        time.sleep(10); pid = find()
        if not pid:
            if seen or time.time() - t0 > 900:
                return
            continue
        seen = 1; f = d / "metrics.jsonl"; recs = [json.loads(x) for x in f.read_text().splitlines() if x.endswith("}")] if f.exists() and f.stat().st_mtime > t0 - 60 else []
        done = getattr(main, "done", 0)
        for i in range(done + 1, len(recs) + 1):
            why = decide(recs[:i], kind, good)
            if why:
                (d / "STOPPED.txt").write_text(why + "\n"); _stop(int(pid[0])); print(d.name, why, flush=True); return
        main.done = len(recs)


if __name__ == "__main__":
    main()
