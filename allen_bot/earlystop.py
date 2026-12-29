"""D210: ends an exploiter run that is going nowhere (Allen: "kill it early so that if it drops below like 40% win rate [...] not just like a quick spike, but [...] it's clearly going down").
The win rate is that of the last 400 rounds against the frozen net, compared with the one half a million steps before; two such numbers differ by .035 (sd) by luck alone at most.
  a normal bot   stops below 40% when it has lost 8 points or more in that time (from 0.6M), or gained less than 3 (from 1.2M); also when it fought fewer than 150 rounds by 1M: it stands off
  a bot that pays for its dashes falls at first (RW_1: 4% at 0.4M, 33% at 3M), so it gets up to 6M and is looked at once a million from 2M on: it stops below 40% unless it gained 3 points in
                 the last million, and it is done at 65%
  python -m allen_bot.earlystop RUN_DIR normal|long     (ends with the trainer)"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

M = 1_000_000


def decide(recs: list[dict], kind: str) -> str | None:
    """recs: metrics.jsonl so far -> why to stop now, or None"""
    r = [(d["step"], d["train/win"], d.get("train/episodes_window", 0)) for d in recs if "train/win" in d]
    if not r:
        return None
    step, win, n = r[-1]; back = lambda s: next((w for t, w, k in reversed(r) if t <= s and k >= 400), None)  # only full windows compare
    if kind == "long":
        if step < 2 * M or len(r) < 2 or r[-2][0] // M == step // M or n < 400:
            return None
        old = back(step - M)
        if win >= .65:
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


def replay(recs: list[dict], kind: str) -> str | None:
    return next((x for x in (decide(recs[:i], kind) for i in range(1, len(recs) + 1)) if x), None)


def main() -> None:
    from allen_bot.preflight import _stop
    d, kind = Path(sys.argv[1]), sys.argv[2]; find = lambda: subprocess.run(["pgrep", "-f", f"allen_bot.train_ppo .*--out runs/xs/{d.name} "], capture_output=True, text=True).stdout.split()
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
            why = decide(recs[:i], kind)
            if why:
                (d / "STOPPED.txt").write_text(why + "\n"); _stop(int(pid[0])); print(d.name, why, flush=True); return
        main.done = len(recs)


if __name__ == "__main__":
    main()
