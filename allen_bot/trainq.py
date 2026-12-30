"""One line for all trainings of a machine (Allen, 2026-12-30: "Build both", the faster check and one shared queue).

Every session used to write its own waiting: for another session's job file, for "nobody trains here", for free memory. From the evening of 29 December to the next afternoon no training
ran in 10 of 18.5 hours, and in 3.6 of those hours one was waiting. Now xs.sh asks here, so whoever starts a training is in the line:
start all runs at once (`&`, or one job each), every one begins when a place is free. Do not wait for other sessions' files any more.

  python3 allen_bot/trainq.py                                   what runs, what waits, until when there is work
  python3 allen_bot/trainq.py take train|check NAME --pid PID [--total N]     waits for its turn (xs.sh does this). Prints how many processes it may use.
  python3 allen_bot/trainq.py give train|check --pid PID        done (a ticket also ends with its process)

A machine has 2 places for trainings and 1 for the checks around them. A training needs 4.5 GB free (Linux) and starts at least 90 s after the last one, which by then has taken its memory.
Who is next: trials (1M decisions at most), then QUEUE_FIRST=1, then the folder that has fewer trainings running, then who came first.
Trainings that did not ask (older folders) are seen and take a place too. ALLEN_QUEUE=off: do not ask. ALLEN_QUEUE_SLOTS, ALLEN_QUEUE_GB: other numbers.
Only the standard library, and nothing from allen_bot: it also has to run when a build is broken."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

TRIAL = 1_000_000  # decisions
SETTLE = 90  # s until a training has the memory it needs
CHECK_GB = ((3.5, 4), (1.8, 2))  # free memory -> processes a check may use


def home() -> Path:
    return Path(os.environ.get("ALLEN_QUEUE_DIR") or Path.home() / ".bfu_queue")


def slots(kind: str) -> int:
    return int(os.environ.get("ALLEN_QUEUE_SLOTS", 2)) if kind == "train" else 1


def free_gb() -> float:
    """What can still be taken; not measured on a Mac (no limit of 12 GB there)."""
    try:
        return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1)) / 1e6
    except (OSError, AttributeError):
        return 999.0


def processes() -> dict[int, tuple[int, float, str]]:
    """pid -> (parent, start, command)"""
    out = {}
    r = subprocess.run(["ps", "-axo", "pid=,ppid=,lstart=,command="], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})
    for line in r.stdout.splitlines():
        p = line.split(None, 7)
        if len(p) == 8:
            with contextlib.suppress(ValueError):
                out[int(p[0])] = (int(p[1]), time.mktime(time.strptime(" ".join(p[2:7]))), p[7])
    if os.getpid() not in out:
        raise RuntimeError(f"ps shows nothing useful: {r.stderr.strip()[:200]}")
    return out


@contextlib.contextmanager
def locked():
    import fcntl
    home().mkdir(parents=True, exist_ok=True)
    with open(home() / "lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def save(t: dict) -> None:
    f = home() / f"{t['kind']}-{t['pid']}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(t))
    os.replace(tmp, f)


def tickets(ps: dict) -> list[dict]:
    """All that are alive, the oldest first. A ticket ends with the process it belongs to (the same number can come back: the start has to fit; WSL's clock moves a little)."""
    out = []
    for f in home().glob("*-*.json"):
        try:
            t = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        p = ps.get(t["pid"])
        if p and abs(p[1] - t["born"]) < 120:
            out.append(t)
        else:
            f.unlink(missing_ok=True)
    return sorted(out, key=lambda t: t["t"])


def strangers(ps: dict, mine: list[dict]) -> list[tuple[int, float, str]]:
    """Trainings that run without a ticket: (pid, start, name)"""
    trainer = lambda c: re.match(r"\S*python\S* (-\S+ )*(\S+ )?-m allen_bot\.train_ppo ", c) is not None
    held, out = {t["pid"] for t in mine if t["kind"] == "train" and t["state"] == "run"}, []
    for pid, (up, born, cmd) in ps.items():
        if not trainer(cmd) or trainer(ps.get(up, (0, 0, ""))[2]):
            continue
        above, k = pid, 0
        while above in ps and above not in held and k < 20:
            above, k = ps[above][0], k + 1
        if above not in held:
            m = re.search(r"--out (\S+)", cmd)
            out.append((pid, born, Path(m.group(1)).name if m else "?"))
    return out


def turn(me: dict, all_: list[dict], ps: dict, now: float, gb: float) -> tuple[int, str]:
    """(processes it may use, "") when it is my turn, else (0, why not)"""
    same = [t for t in all_ if t["kind"] == me["kind"]]
    run, wait = [t for t in same if t["state"] == "run"], [t for t in same if t["state"] == "wait"]
    if me["kind"] == "check":
        if len(run) >= slots("check"):
            return 0, f"the check of {run[0]['name']} is running"
        if wait and wait[0]["pid"] != me["pid"]:
            return 0, f"{wait[0]['name']} came first"
        n = next((n for need, n in CHECK_GB if gb >= need), 0)
        return n, "" if n else f"{gb:.1f} GB free, {CHECK_GB[-1][0]} needed"
    other = strangers(ps, all_)
    if len(run) + len(other) >= slots("train"):
        return 0, "running: " + ", ".join([t["name"] for t in run] + [x[2] for x in other])
    first = min(wait, key=lambda t: (t["total"] > TRIAL, not t["first"], sum(r["folder"] == t["folder"] for r in run), t["t"]))
    if first["pid"] != me["pid"]:
        return 0, f"{first['name']} is next"
    last = max([t["since"] for t in run] + [x[1] for x in other], default=0)
    if now - last < SETTLE:
        return 0, "the last one is still taking its memory"
    need = float(os.environ.get("ALLEN_QUEUE_GB", 4.5))
    return (1, "") if gb >= need else (0, f"{gb:.1f} GB free, {need:g} needed")


def take(kind: str, name: str, pid: int, total: int = 0, every: float = 5.0) -> int:
    """Waits until it is this one's turn -> processes it may use. 0: its owner is gone"""
    say = lambda s: print(f"queue {time.strftime('%H:%M')}: {name} {s}", file=sys.stderr, flush=True)
    ps = processes()
    if pid not in ps:
        return 0
    t0 = time.time()
    me = dict(kind=kind, name=name, folder=os.getcwd(), pid=pid, born=ps[pid][1], t=t0, total=total, first=os.environ.get("QUEUE_FIRST") == "1", state="wait", since=t0)
    with locked():
        save(me)
    told = None
    while True:
        ps = processes()
        with locked():
            all_ = tickets(ps)
            if all(t["pid"] != pid or t["kind"] != kind for t in all_):
                return 0
            n, why = turn(me, all_, ps, time.time(), free_gb())
            if n:
                save({**me, "state": "run", "since": time.time()})
        if n:
            if time.time() - t0 > 60:
                say(f"has its turn after {(time.time() - t0) / 60:.0f} min")
            return n
        if told is None or time.time() - told > 600:  # now and then, not at every change
            say(f"waits ({kind}): {why}")
            told = time.time()
        time.sleep(every)


def give(kind: str, pid: int) -> None:
    with locked():
        (home() / f"{kind}-{pid}.json").unlink(missing_ok=True)


def progress(t: dict) -> tuple[float, float] | None:
    """(share done, decisions a second) of a training that runs, from its last lines"""
    f = Path(t["folder"]) / "runs/xs" / t["name"] / "metrics.jsonl"
    try:
        with open(f, "rb") as h:
            h.seek(max(0, f.stat().st_size - 20000))
            last = [json.loads(x) for x in h.read().decode(errors="replace").splitlines()[1:] if '"sps"' in x and x.endswith("}")][-1]
        return last["step"] / max(1, t["total"]), last["sps"]
    except (OSError, ValueError, IndexError, KeyError):
        return None


def status() -> str:
    ps, now = processes(), time.time()
    with locked():
        all_ = tickets(ps)
    out, left = [], []
    run = [t for t in all_ if t["kind"] == "train" and t["state"] == "run"]
    for pid, born, n in strangers(ps, all_):
        with contextlib.suppress(OSError):
            m = re.search(r"--total (\d+)", ps[pid][2])
            run.append(dict(name=n, folder=os.readlink(f"/proc/{pid}/cwd") if Path("/proc").is_dir() else "?", total=int(m.group(1)) if m else 0, since=born))
    far = [progress(t) for t in run]
    speed = [p[1] for p in far if p]
    v = sum(speed) / len(speed) if speed else 5000.0
    for t, p in zip(run, far):  # one that has not said anything yet: as fast as the others
        left.append((1 - p[0]) * t["total"] / p[1] / 60 if p else max(0.0, t["total"] / v / 60 - (now - t["since"]) / 60))
        out.append(f"trains   {t['name']:14s} {Path(t['folder']).name:14s} " + (f"{p[0]:4.0%}, about {left[-1]:.0f} min left" if p else f"since {(now - t['since']) / 60:.0f} min") + ("" if "pid" in t else "   (did not ask)"))
    for t in all_:
        if t["kind"] == "train" and t["state"] == "wait":
            left.append(t["total"] / v / 60)
            out.append(f"waits    {t['name']:14s} {Path(t['folder']).name:14s} {t['total'] / 1e6:g}M, about {left[-1]:.0f} min once it runs; {turn(t, all_, ps, now, free_gb())[1] or 'starts now'}")
    out += [f"{'checks  ' if t['state'] == 'run' else 'to check'} {t['name']:14s} {Path(t['folder']).name}" for t in all_ if t["kind"] == "check"]
    if not any(x.startswith(("trains", "waits")) for x in out):
        return "\n".join(out + ["nothing trains, the next ones are being checked" if out else "nothing trains and nothing waits: the machine is free"])
    end = sum(left) / slots("train") if len(left) > 1 else sum(left)
    return "\n".join(out + [f"work for about {max([end, *left[:slots('train')]], default=0) / 60:.1f} h more ({free_gb():.1f} GB free)"])


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do")
    for do in ("take", "give"):
        a = sub.add_parser(do)
        a.add_argument("kind", choices=("train", "check"))
        if do == "take":
            a.add_argument("name")
            a.add_argument("--total", type=int, default=0)
        a.add_argument("--pid", type=int, required=True)
    a = ap.parse_args()
    if a.do is None:
        print(status())
    elif os.environ.get("ALLEN_QUEUE") == "off":
        print(4 if a.do == "take" else "")
    elif a.do == "take":
        n = take(a.kind, a.name, a.pid, a.total)
        print(n)
        return 0 if n else 1
    else:
        give(a.kind, a.pid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
