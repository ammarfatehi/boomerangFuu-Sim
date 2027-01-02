"""No training on slow code (Allen, 2026-12-30: "make them use the speedups it should always have speedups").

Every training folder is a copy of the code from some day, and most runs of 29 December still trained without the speedups merged that morning: nothing ever looked.
LEVEL is the number of the newest speedup in this code. Each machine remembers the highest number it has seen (~/.bfu_speedups, written by pcsync.sh and macsync.sh), and
a training on older code does not start: xs.sh asks before anything else (`python -m allen_bot.speedups check`), train_ppo.py asks again. xs.sh also refuses when the Rust
paths are missing, for then everything runs on slow numpy without a word.
  python -m allen_bot.speedups note     this machine has seen this code's level (not while trainings wait in older folders: `bfu speedup` brings it to them first);
                                        lists the folders that are behind and were used in the last days
ALLEN_OLD_CODE=1: train on old code on purpose."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

LEVEL = 43  # raise it with every merged speedup ("Speed N" in DESIGN_LOG.md)
HERE = Path(__file__).resolve().parent


def seen_file() -> Path:
    return Path(os.environ.get("ALLEN_SPEEDUPS_FILE") or Path.home() / ".bfu_speedups")


def seen() -> int:
    try:
        return int(seen_file().read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 0


def check(rust: bool = False) -> None:
    """Stops the program when this code is older than the newest speedup this machine has seen."""
    if os.environ.get("ALLEN_OLD_CODE", "0") == "1":
        return
    if LEVEL < seen():
        raise SystemExit(f"OLD CODE, training not started: {HERE} has speedup {LEVEL}, this machine already had {seen()}. "
                         "Bring the folder up to date with allen_bot/pcsync.sh or macsync.sh (ALLEN_OLD_CODE=1: train on it on purpose).")
    if rust:
        from allen_bot import fastnet, fastpath
        from allen_bot.rustcore import core
        ways = hasattr(core(), "AllenWays")  # Speed 22
        if not (fastpath.available() and fastnet.available() and ways):
            raise SystemExit(f"SLOW SIMULATOR, training not started: fast paths {fastpath.available()}, fast nets {fastnet.available()}, fast ways {ways}. "
                             "Build it (pcsync.sh NAME sim) or copy bfu_sim/_sim_core*.so from a folder that has it (ALLEN_OLD_CODE=1: train like this on purpose).")


def level_of(folder: Path) -> int:
    """The speedup level of a training folder; folders from before this file are told by what they contain."""
    a = folder / "allen_bot"
    try:
        return int(re.search(r"^LEVEL = (\d+)", (a / "speedups.py").read_text(encoding="utf-8"), re.M).group(1))
    except (OSError, AttributeError):
        pass
    if (a / "metal_lstm.py").exists():
        return 8
    try:
        return 7 if "class Together" in (a / "cardplay.py").read_text(encoding="utf-8") else 0
    except OSError:
        return 0


def behind(src: Path, days: float = 3.0) -> list[tuple[Path, int]]:
    """Training folders below the level this machine has seen, with a run in the last days."""
    out = []
    for f in sorted(src.glob("*/allen_bot/train_ppo.py")):
        d = f.parent.parent
        runs = [p.stat().st_mtime for p in d.glob("runs/xs/*")]
        if runs and time.time() - max(runs) < days * 86400 and level_of(d) < seen():
            out.append((d, level_of(d)))
    return out


def in_line(src: Path) -> list[str]:
    """Folders below this code's level in which a training waits for its turn, or a plan still has some to start: they would be refused when their turn comes. The folders of `bfu test` stand in the line as well, but train nothing."""
    try:
        from allen_bot import trainq as q
        ps = q.processes()
        with q.locked():
            f = {Path(t["folder"]) for t in q.tickets(ps) if t["state"] != "run" or t["kind"] != "train"}
        for x in (Path.home() / ".bfu_runs").glob("*.json"):  # bfu_there.py
            p = json.loads(x.read_text())
            if p.get("pid") in ps and abs(ps[p["pid"]][1] - p.get("born", 0)) < 120:
                f.add(src / f"bfu-{p['name']}")
        return sorted(d.name for d in f if d.parent == src and not d.name.startswith("bfu-test-") and level_of(d) < LEVEL)
    except Exception as e:  # no queue here, as in the tests or on Windows
        print(f"speedups: the queue does not answer ({type(e).__name__})")
        return []


def note(src: Path | None = None) -> None:
    src = src or HERE.parent.parent
    if LEVEL > seen() and (w := in_line(src)):
        print(f"speedups: this code has {LEVEL}, this machine stays at {seen()} until the trainings that wait in {', '.join(w)} have it too: bfu speedup")
        return
    if LEVEL > seen():
        f = seen_file()
        tmp = f.with_name(f.name + f".{os.getpid()}")
        tmp.write_text(f"{LEVEL}\n")
        os.replace(tmp, f)
    print(f"speedups: this code has {LEVEL}, this machine has seen {seen()}")
    old = behind(src)
    if old:
        print("BEHIND, bring them up to date before their next training: " + ", ".join(f"{d.name} ({n})" for d, n in old))


if __name__ == "__main__":
    {"check": lambda: check(rust=True), "note": note}[sys.argv[1]]()
