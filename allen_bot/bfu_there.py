"""The half of `bfu` (bfu.py) that works on the training machine, the PC's WSL or the laptop. Nobody calls this by hand: see TOOLS.md.

  report                 what runs, waits, died and is wrong here, as JSON (sent over stdin, so it needs no folder there)
  args PLAN.json         the arguments every run of a plan would get, as xs.sh works them out, as JSON
  run PLAN.json          the runner behind `bfu start`: trials, checks, the runs, their scores
  stop PLAN              ends a plan and all it started
  pause / resume [MIN]   halts the trainings while somebody plays; resume waits until nobody has had the game open for MIN minutes

Only the standard library: `report` also has to work where a build is broken."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

HOME = Path.home()
SRC = Path(os.environ.get("BFU_SRC") or HOME / "src")
RUNS = Path(os.environ.get("BFU_RUNS") or HOME / ".bfu_runs")  # one file a plan: what was asked, and how far it is
MAC = sys.platform == "darwin"
VENV = SRC / "bfu-train/.venv" if MAC else HOME / ".venvs/bfu"
LOOK = 60  # s between two looks at the curves of the runs
STUCK = 300  # s without a new line of numbers before a training counts as stuck
DAY = 86400
PORT = 8765
EXAM = 10  # rounds a second of an exam, about
SPEED = 6500 if MAC else 4500  # steps/s of one training while two run, until one was seen
LOW = 50  # % of the laptop's battery, as in battery.sh


def beside(name: str):
    """A module of this folder, by its path: this file runs with `python -I`, which does not look here."""
    import importlib.util
    s = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def queue():
    """trainq.py, from beside this file, or from the text that came along with it"""
    if "TRAINQ" not in globals():
        return beside("trainq")
    m = types.ModuleType("trainq")
    m.__file__ = "/nowhere/trainq.py"
    exec(globals()["TRAINQ"], m.__dict__)
    return m


def sh(*cmd: str, t: float = 8) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=t).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def battery() -> int | None:
    """How full, or None on a charger and on a machine without a battery. Training goes on without the charger down to LOW (Allen, 2026-12-30); xs.sh pauses there by itself (battery.sh)."""
    b = sh("pmset", "-g", "batt") if MAC else ""
    return int(m.group(1)) if b and "AC Power" not in b and (m := re.search(r"(\d+)%", b)) else None


def heat() -> dict | None:
    """Is the laptop so hot that it slows itself down? macOS tells everybody its level: 0 fine, 1 moderate, 2 heavy, 3 and 4 worse. 2027-01-01: at 2 with the lid closed its fast cores ran at 1.4 to 2.0 of
    4.5 GHz and two flagships made 1,650 steps/s each instead of 3,500, for half an hour before anybody saw it"""
    m = re.search(r"thermalpressurelevel (\d+)", sh("notifyutil", "-g", "com.apple.system.thermalpressurelevel")) if MAC else None
    if not m or int(m[1]) < 2:
        return None
    return dict(level=int(m[1]), shut='"AppleClamshellState" = Yes' in sh("ioreg", "-r", "-k", "AppleClamshellState", "-d", "1"))


def empty() -> bool:
    b = battery()
    return b is not None and b <= LOW


def save(f: Path, d: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, f)


def load(f: Path) -> dict:
    try:
        return json.loads(Path(f).read_text())
    except (OSError, ValueError):
        return {}


def tail(f: Path, n: int = 20000) -> str:
    try:
        with open(f, "rb") as h:
            h.seek(max(0, f.stat().st_size - n))
            return h.read().decode(errors="replace")
    except OSError:
        return ""


def numbers(d: Path) -> dict | None:
    """The last line of numbers a training wrote"""
    for x in reversed(tail(d / "metrics.jsonl").splitlines()):
        if '"sps"' in x and x.startswith("{") and x.endswith("}"):
            with contextlib.suppress(ValueError):
                return json.loads(x)
    return None


def ticks() -> tuple[int, int] | None:
    """(busy, all) ticks of all cores since the start of the machine. In WSL only what Linux does itself; on Windows everything, WSL too (compared with the counter of Hyper-V: 92.7 and 93)."""
    import ctypes
    with contextlib.suppress(OSError, ValueError, AttributeError):
        if os.name == "nt":
            idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
            ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, (idle, kernel, user)))
            return kernel.value + user.value - idle.value, kernel.value + user.value  # kernel has the idle time in it
        if MAC:
            lib, b, n = ctypes.CDLL("/usr/lib/libSystem.B.dylib"), (ctypes.c_uint * 4)(), ctypes.c_uint(4)
            lib.mach_host_self.restype = ctypes.c_uint
            if lib.host_statistics(lib.mach_host_self(), 3, b, ctypes.byref(n)):
                return None
            return sum(b) - b[2], sum(b)  # user, system, idle, nice
        x = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
        return sum(x) - x[3] - x[4], sum(x)
    return None


def gpu() -> int | None:
    s = sh("ioreg", "-r", "-d", "1", "-c", "IOAccelerator", t=4) if MAC else sh("nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", t=4)
    m = re.search(r'"Device Utilization %"=(\d+)' if MAC else r"(\d+)", s)
    return int(m.group(1)) if m else None


def memory() -> tuple[float, float] | None:
    """(used, all) GB"""
    with contextlib.suppress(OSError, ValueError, AttributeError):
        if not MAC:
            t = Path("/proc/meminfo").read_text()
            free, all_ = (int(re.search(k + r":\s+(\d+)", t).group(1)) / 1024**2 for k in ("MemAvailable", "MemTotal"))
            return round(all_ - free, 1), round(all_, 1)
        v = sh("vm_stat")
        page = int(re.search(r"page size of (\d+)", v).group(1))
        n = sum(int(re.search(k + r":\s+(\d+)", v).group(1)) for k in ("Pages active", "Pages wired down", "Pages occupied by compressor"))
        return round(n * page / 1024**3, 1), round(int(sh("sysctl", "-n", "hw.memsize")) / 1024**3, 1)
    return None


def busy(f: Path, see_gpu: bool = True) -> dict:
    """{cpu, gpu}: % in use, the mean of the last three minutes. f keeps the earlier looks; without one it takes a second."""
    old = [x for x in load(f).get("seen", []) if 0 <= time.time() - x["at"] < 180]
    look = lambda: dict(at=time.time(), t=ticks(), gpu=gpu() if see_gpu else None)
    x = look()
    old = [o for o in old if o["t"] and x["t"] and x["t"][1] > o["t"][1] and x["t"][0] >= o["t"][0]]  # not from before a restart
    if not old or x["at"] - old[0]["at"] < 1:
        old.append(x)
        time.sleep(1)
        x = look()
    if x["at"] - old[-1]["at"] > 10 or len(old) == 1:
        with contextlib.suppress(OSError):
            save(f, dict(seen=[*old, x]))
    a, b, g = old[0]["t"], x["t"], [o["gpu"] for o in [*old, x] if o["gpu"] is not None]
    return dict(cpu=round(100 * (b[0] - a[0]) / max(1, b[1] - a[1])) if a and b else None, gpu=round(sum(g) / len(g)) if g else None)


def forecast(q, r: dict, now: float) -> None:
    """Where every run of every plan stands (`now` of the plan: state, step, sps, win, ends), when each run and plan is through (`ends`), and the speed of the machine.
    Everybody who shows a job takes it from here (bfu_jobs.py)."""
    live, line, mine = {(x["folder"], x["name"]): x for x in r["runs"]}, [], set()
    for p in r["plans"]:
        folder, p["now"] = f"bfu-{p['name']}", {}
        p["size"] = p.get("stop_at") or p.get("steps") or max([x["total"] for x in r["runs"] if x["folder"] == folder], default=0)
        for i, (n, k) in enumerate((p.get("runs") or {}).items()):
            x, last = live.get((folder, n)), numbers(SRC / folder / "runs/xs" / n) or {}
            step, w, size = max(last.get("step", 0), (x or {}).get("step", 0)), [v for v in last.get("opp/win") or [] if v is not None], k.get("size") or p["size"] or (x or {}).get("total", 0)
            s = k["state"]
            if s not in ("done", "cut", "failed"):
                s = "stopped" if not p["alive"] else "waits" if not x else ("paused" if x.get("halted") else "trains") if x["state"] == "trains" else "last check" if size and step >= .98 * size else "waits"
            y = dict(folder=folder, name=n, size=size, state=s, step=size if s == "done" else step, sps=x["sps"] if x and s == "trains" else 0, since=(x or {}).get("since", now), first=bool(x and x.get("first")),
                     asked=(x or {}).get("asked", now + i), win=100 * sum(w) / len(w) if w else None, ends=None)
            p["now"][n] = y
            mine.add((folder, n))
            if s in ("trains", "last check", "waits"):
                line.append(y)
    for k, x in live.items():
        if k not in mine:
            s = ("paused" if x.get("halted") else "trains") if x["state"] == "trains" else "last check" if x["total"] and x["step"] >= .98 * x["total"] else "waits"
            line.append(dict(folder=k[0], name=k[1], size=x["total"], state=s, step=x["step"], sps=x["sps"], since=x["since"], first=x.get("first"), asked=x.get("asked", now)))
    seen = sorted(x["sps"] for x in line if x["state"] == "trains" and x["sps"] > 500 and x["step"] >= q.WARM)
    r["speed"] = sum(x["sps"] for x in line if x["state"] == "trains")
    f = RUNS / "machine/speed.json"
    usual = load(f).get("sps") or SPEED
    if seen:
        usual = round(.8 * usual + .2 * seen[len(seen) // 2])
        with contextlib.suppress(OSError):
            save(f, dict(sps=usual))
    q.play(line, now, usual)
    for y in line:
        if x := live.get((y["folder"], y["name"])):
            x["ends"] = y["ends"]
    for p in r["plans"]:
        c = p.get("score") or {}
        p["exam"] = len(c.get("vs", "").split(",")) * c.get("rounds", 0) * len(p["now"]) / EXAM if p["alive"] else 0
        t = [y["ends"] for y in p["now"].values() if y["ends"]]
        if (at := p.get("keep_best_at")) and p["now"] and all(k.get("size") for k in p["runs"].values()):  # the best one still has the rest of its way before it
            few = p.get("keep_best") or 1
            p["exam"] = p["exam"] * few / len(p["now"]) + few * max(0, p["size"] - at) / usual
        p["ends"] = (max(t, default=now) + p["exam"]) if p["alive"] and (t or p["exam"]) else None
    r["ends"] = max([x["ends"] for x in line if x["ends"]] + [p["ends"] for p in r["plans"] if p["ends"]], default=None)


def cwd(pid: int) -> str:
    if Path("/proc").is_dir():
        with contextlib.suppress(OSError):
            return os.readlink(f"/proc/{pid}/cwd")
        return ""
    return next((x[1:] for x in sh("lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn").splitlines() if x.startswith("n")), "")


def below(pid: int, ps: dict) -> list[int]:
    kids: dict[int, list[int]] = {}
    for p, (up, _, _) in ps.items():
        kids.setdefault(up, []).append(p)
    out, todo = [], [pid]
    while todo:
        k = kids.get(todo.pop(), [])
        out += k
        todo += k
    return out


# ---------------------------------------------------------------------------------------------------------------- report
def why_ended(d: Path) -> str:
    """The reason a run without a finished net gives, in one line"""
    if (d / "STOPPED.txt").exists():
        return "stopped by its checks: " + " ".join(tail(d / "STOPPED.txt", 400).split())[:200]
    lines = [x.strip() for x in tail(d / "train.log", 6000).splitlines() if x.strip()]
    bad = [x for x in lines if re.search(r"Error|Killed|refus|abort", x)]
    if lines:
        return "died: " + (bad or lines)[-1][:200]
    return "ended before the training began" + (": " + " ".join(tail(d / "preflight.txt", 300).split())[-160:] if (d / "preflight.txt").exists() else "")


WINDOWS = "/mnt/d"  # the disk of the PC's Linux is a file on that drive (D:\WSL). It grows, never shrinks by itself, and with the drive full nothing in Linux can be written: all trainings died of it on Jan 2


def disk() -> tuple[int, str]:
    """-> (GB that can still be written, where that is when it is not simply "the disk")"""
    free = {"": shutil.disk_usage(HOME).free}
    if not MAC and os.path.ismount(WINDOWS):
        free[f" on drive {WINDOWS[-1].upper()}:, which holds the disk of Linux"] = shutil.disk_usage(WINDOWS).free
    where = min(free, key=lambda k: free[k])
    return round(free[where] / 1e9), where


def report(hours: float = 24) -> dict:
    q, now = queue(), time.time()
    ps = q.processes()
    with q.locked():
        tickets = q.tickets(ps)
    out: dict = dict(mac=MAC, battery=battery(), empty=empty(), hot=heat(), runs=[], ended=[], plans=[], jobs=[], look=[])
    mem, swap = q.free_gb()
    out["free_gb"] = None if mem > 900 else round(mem, 1)
    out["use"] = {**busy(RUNS / "machine/use.json"), "memory": memory(), "cores": os.cpu_count()}
    out["disk_gb"], out["disk_at"] = disk()
    if MAC:
        out["awake"] = any(re.match(r"(\S*/)?caffeinate\b", c) for _, _, c in ps.values())
    seen = set()

    def add(name, folder, state, total=0, why="", since=now, pid=0, **more):
        d = Path(folder) / "runs/xs" / name
        step, sps = q.pace(d)
        r = dict(name=name, folder=Path(folder).name, state=state, total=total, why=why, since=since, step=step, sps=sps if state == "trains" else 0, **more)
        if state == "trains":
            f = d / "metrics.jsonl"
            r["quiet"] = round(now - max(f.stat().st_mtime if f.exists() else 0, since))  # one that goes on from its save has lines from before it waited
            stop = re.search(r"--stop-at (\d+)", ps.get(pid, (0, 0, ""))[2])
            r["total"] = min(total or 10**12, int(stop.group(1)) if stop else 10**12) % 10**12
            if r["quiet"] > STUCK:
                r["sps"] = 0
            r["hung"] = re.findall(r"^\S+ (\d+:\d+):\d+ HUNG", "\n".join(x for x in tail(d / "hung.txt", 20000).splitlines()), re.M)  # awake.py started it again at these times
            if tree := below(pid, ps):
                r["gb"] = 0 if MAC else round(q.taken(pid, ps), 1)
            r["halted"] = any(ps[p][2].startswith(q.PAUSED) for p in (pid, *tree) if p in ps and "train_ppo" in ps[p][2])
            if r.get("halted"):
                r["sps"] = 0
        out["runs"].append(r)
        seen.add((r["folder"], name))

    trainer = {}  # xs.sh -> its trainer
    for p, (up, _, c) in ps.items():
        if "allen_bot.train_ppo" in c and "allen_bot.train_ppo" not in ps.get(up, (0, 0, ""))[2]:
            trainer[up] = p
    training = {(t["folder"], t["name"]) for t in tickets if t["kind"] == "train"}  # Speed 11: its check may go on beside it
    for t in tickets:
        if t["kind"] == "check" and (t["folder"], t["name"]) in training:
            continue
        if t["kind"] == "train" and t["state"] == "run":
            add(t["name"], t["folder"], "trains", t["total"], since=t["since"], pid=trainer.get(t["pid"], t["pid"]))
        elif t["kind"] == "train":
            add(t["name"], t["folder"], "waits", t["total"], q.turn(t, tickets, ps, now, (mem, swap))[1] or "starts now", asked=t["t"], first=bool(t.get("first")))
        else:
            add(t["name"], t["folder"], "is checked" if t["state"] == "run" else "waits for its check", t["total"], "" if t["state"] == "run" else q.turn(t, tickets, ps, now, (mem, swap))[1] or "starts now", since=t["since"], asked=t["t"], first=bool(t.get("first")))
    for pid, (up, born, c) in ps.items():  # trainings that did not ask the queue, and halted ones
        if not re.match(r"\S*python\S* (-\S+ )*(\S+ )?-m allen_bot\.train_ppo ", c.replace(q.PAUSED, "", 1)) or "allen_bot.train_ppo" in ps.get(up, (0, 0, ""))[2]:
            continue
        name = Path(m.group(1)).name if (m := re.search(r"--out (\S+)", c)) else "?"
        if not any(r["name"] == name for r in out["runs"]):
            add(name, cwd(pid), "trains", int(m.group(1)) if (m := re.search(r"--total (\d+)", c)) else 0, since=born, pid=pid)
            if c.startswith(q.PAUSED):
                out["runs"][-1].update(halted=True, sps=0)
    alive = {m.group(1) for _, _, c in ps.values() if (m := re.search(r"xs\.sh (\S+)", c))}
    for d in SRC.glob("*/runs/xs/*/"):
        with contextlib.suppress(OSError):
            f = [x.stat().st_mtime for x in (d / "metrics.jsonl", d / "STOPPED.txt", d / "manifest.txt", d / "final.pt") if x.exists()]
            if not f or now - max(f) > hours * 3600 or (d.parents[2].name, d.name) in seen or d.name in alive or not (d / "manifest.txt").exists() or re.search(r"stopped|refused|old|bak", d.name) or d.parents[2].name.startswith("bfu-test-") or "everything fits together" in tail(d / "train.log", 300):
                continue  # the last three: moved aside by hand, a folder of `bfu test`, a look before the trials (Speed 12)
            said = " ".join(tail(d / "STOPPED.txt", 300).split())
            early = said if re.match(r"GOOD|clearly worse|style lost|collapsed", said) else ""  # earlystop.py, curvewatch.py: the run gave its answer early
            ok = (d / "final.pt").exists() and not (d / "STOPPED.txt").exists() or bool(early)
            g = [x for x in tail(d / "preflight.txt", 20000).splitlines() if re.match(r"FAIL |GATE FAIL|.*ERROR", x) and "directions do the same" not in x and "offered in" not in x]  # those two: true of every net with a menu
            out["ended"].append(dict(name=d.name, folder=d.parents[2].name, ok=ok, early=early, at=max(f), why="" if ok else why_ended(d), step=(numbers(d) or {}).get("step", 0), check="; ".join(x[:110] for x in g[-2:])))
    out["ended"].sort(key=lambda r: r["at"])
    for f in sorted(RUNS.glob("*.json")):
        p = load(f)
        if p and now - f.stat().st_mtime < 7 * DAY:
            here = p.get("pid") in ps and abs(ps[p["pid"]][1] - p.get("born", 0)) < 120
            out["plans"].append({**{k: p.get(k) for k in ("name", "why", "state", "say", "runs", "scores", "commit", "arms", "differs", "steps", "stop_at", "keep_best_at", "keep_best", "score")}, "alive": here, "at": f.stat().st_mtime, **(size_of(load(SRC / f"bfu-{p['name']}" / "plan.json")) if here else {})})
    forecast(q, out, now)
    jobs = HOME / ".bgjobs"
    for f in jobs.glob("*.pid") if jobs.is_dir() else []:
        with contextlib.suppress(OSError, ValueError):
            rc, log = f.with_suffix(".rc"), f.with_suffix(".log")
            pid = int(f.read_text())
            if rc.exists():
                code, at = rc.read_text().strip(), rc.stat().st_mtime
            elif pid in ps:
                code, at = "runs", now
            else:
                code, at = "gone", log.stat().st_mtime
            if now - at < hours * 3600:
                out["jobs"].append(dict(name=f.stem, rc=code, at=at, last=" ".join(tail(log, 300).split())[-140:]))
    with contextlib.suppress(OSError):
        import socket
        socket.create_connection(("127.0.0.1", PORT), .5).close()
        out["game"] = players()
    out["paused_for_play"] = load(RUNS / "paused").get("pids", [])
    out["look"] = trouble(out)
    return out


def trouble(r: dict) -> list[str]:
    """What somebody has to look at, worst first"""
    out, now = [], time.time()
    go = [x for x in r["runs"] if x["state"] == "trains" and not x.get("halted")]
    if go and r["empty"]:
        out.append(f"the battery is at {r['battery']}% and {', '.join(x['name'] for x in go)} still {'train' if len(go) > 1 else 'trains'}: older folders do not pause by themselves")
    if h := r.get("hot"):
        out.append(f"the laptop is too hot and slows itself down (heat level {h['level']} of 4{', its lid is closed' if h['shut'] else ''}): everything on it takes longer. Only Allen can help: lid open, on something hard, air around it")
    if go and r["mac"] and not r.get("awake"):
        out.append("no keep-awake command runs: the laptop falls asleep when nobody uses it")
    for x in go:
        if x.get("quiet", 0) > STUCK:
            out.append(f"{x['name']} ({x['folder']}) has not moved for {x['quiet'] // 60} min, at {x['step']:,} steps")
    planned = {n for p in r["plans"] for n in (p.get("runs") or {})}
    for p in r["plans"]:
        if p["state"] not in ("done", "failed", "checked") and not p["alive"]:
            out.append(f"plan {p['name']}: its runner is gone, it was at: {p['state']}, {p.get('say') or ''}")
        elif p["state"] == "failed" and now - p["at"] < DAY:
            out.append(f"plan {p['name']} FAILED: {p.get('say')}")
    out += [f"{x['name']} ({x['folder']}) {x['why']}" for x in r["ended"] if not x["ok"] and x["name"] not in planned and now - x["at"] < DAY / 2]
    if r["free_gb"] is not None and r["free_gb"] < 1.2:
        out.append(f"only {r['free_gb']} GB of memory left")
    if r["disk_gb"] < 40:  # the Linux disk grew by 30 GB a day
        out.append(f"only {r['disk_gb']} GB left{r.get('disk_at') or ' of disk'}: at 0 everything there dies")
    return out


def players() -> int:
    """How many pages have the game open here"""
    if MAC:
        return len([x for x in sh("lsof", "-nP", f"-iTCP:{PORT}", "-sTCP:ESTABLISHED").splitlines()[1:] if re.search(rf":{PORT}->", x)])
    return len([x for x in sh("ss", "-Htn", "state", "established", f"( sport = :{PORT} )").splitlines() if x.strip()])


# ---------------------------------------------------------------------------------------------------------------- start
def flags(args: list[str]) -> dict[str, str]:
    """--flag values ... -> {flag: "values"}; the last one counts, as for argparse"""
    out, i = {}, 0
    while i < len(args):
        j = i + 1
        while j < len(args) and not re.match(r"--[a-z]", args[j]):
            j += 1
        if args[i].startswith("--"):
            out[args[i]] = " ".join(args[i + 1:j])
        i = j
    return out


def surroundings(run: dict) -> dict[str, str]:
    """The environment xs.sh gets for a run: nothing of it is left to the defaults of the machine"""
    e = {k: v for k, v in os.environ.items() if not k.startswith(("ALLEN_", "BFU_")) and k not in KNOBS}
    e.update({k: os.path.expanduser(str(v)) if k == "INIT" else str(v) for k, v in run["env"].items()})
    e.update(BFU_START="1", SKIP_EVAL="1", PATH=f"{VENV}/bin:{e['PATH']}", VIRTUAL_ENV=str(VENV), POOL=" ".join(re.sub(r"(^|:)~/", lambda m: f"{m.group(1)}{HOME.as_posix()}/", x) for x in run["pool"]),
             POOLW="--pool-live" if "--pool-live" in run["args"] else "--pool-weights " + " ".join(f"{w:g}" for w in run["pool"].values()), EXTRA=" ".join(run["args"]))
    e.update({k: os.environ[k] for k in ("BFU_RUNS", "BFU_SRC") if k in os.environ})
    return e


KNOBS = ("POOL POOLW INIT ENVS WORKERS T MB EPOCHS CRITIC_EXTRA ENT LR KL LAMBDA PUSH OLD_INPUTS ARENAS EXTRA GATE_OPP SKIP_EVAL GATE_N GATE_WARN PREFLIGHT NAV IDEA D73 GATE_LATER GATE_ONLY QUEUE_FIRST LEAGUE LOOK RESUME NO_SHARE").split()


def files_missing(run: dict) -> list[str]:
    want = [re.sub(r"^[a-z]+:", "", x) if x.startswith("past:") else x for x in run["pool"]] + [run["env"].get("INIT", "")]
    return [x for x in want if x.endswith((".pt", ".npz")) and not Path(os.path.expanduser(x)).exists()]


def asked(plan: dict) -> dict:
    """{run: {flags, missing files}} by xs.sh itself, so that its own defaults and additions are in"""
    def ask(n: str, r: dict) -> dict:
        miss = files_missing(r)
        p = None if miss else subprocess.run(["bash", "allen_bot/xs.sh", n, str(plan["steps"])], env={**surroundings(r), "ARGS_ONLY": "1"}, capture_output=True, text=True, timeout=90)
        lines = p.stdout.splitlines() if p else []
        return dict(missing=miss, flags=flags(lines[lines.index("ARGS") + 1:]) if "ARGS" in lines else {}, error="" if p is None or "ARGS" in lines else (p.stdout + p.stderr).strip()[-400:])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6 if MAC else 3) as many:  # 15 runs one after the other: 86 s (Speed 12)
        return dict(zip(plan["runs"], many.map(ask, plan["runs"], plan["runs"].values())))


def got(run: str) -> dict:
    """The settings the training wrote down itself"""
    a = load(Path("runs/xs") / run / "args.json")
    e = a.pop("env_vars", {}) or {}
    return {**{"--" + k.replace("_", "-"): v for k, v in a.items()}, **{k: v for k, v in e.items() if k.startswith("ALLEN_")}}


APART = {"--out", "--seed", "--total", "--stop-at", "--no-resume", "--init", "ALLEN_LOOK"}  # differ between any two runs, or are looked at by themselves


def not_the_test(test: list[str], differs: list[str]) -> list[str]:
    """What differs although it is not the test. Other opponents ("--pool") are two arguments of the training, and how many there is room for follows from them"""
    return [k for k in differs if k not in test and not ("--pool" in test and k in ("--pool-ckpts", "--pool-weights", "--snapshot-max", "--pool-family")) and not ("--pool-split" in test and k in ("--pool-groups", "--pool-family"))]


def not_as_asked(want: dict[str, str], a: dict) -> list[str]:
    """Flags the training did not take over"""
    out = []
    for k, v in want.items():
        if k in APART or k not in a:
            continue
        w = v.split()
        have = a[k] if isinstance(a[k], list) else [a[k]]
        same = (a[k] is True) if not w else len(w) == len(have) and all(x == str(y) or _num(x) is not None and _num(x) == _num(y) for x, y in zip(w, have))
        if not same and not (isinstance(a[k], dict) or k == "--reward"):
            out.append(f"{k}: asked for {v or 'on'}, got {a[k]}")
    return out


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def apart(a: dict, b: dict) -> list[str]:
    return sorted(k for k in {*a, *b} - APART if a.get(k) != b.get(k))


def size_of(plan: dict) -> dict:
    """What its speed hangs on (bfu_move.RATE): the size of its net, with its minibatches if they are small, and its games"""
    r = next(iter((plan.get("runs") or {}).values()), None)
    if not r:
        return {}
    e, f = r["env"], flags(r["args"])
    mb = int(e.get("MB", 1024))
    big = f.get("--arch", "").split()[:1] == ["768"]
    return dict(kind="1x" if not big else "4x" if mb > 512 else "4x512" if mb > 256 else "4x256", envs=int(e.get("ENVS", 384)))


def same_kind(r: dict) -> str:
    """Two runs with the same answer train by the same code: they differ at most in the numbers of pay and learning, the seed and the weights of a start net of the same size.
    What the look (`Runner.look`) cannot find in one, a trial of the other finds."""
    f, numbers = Path(os.path.expanduser(r["env"].get("INIT", ""))), ("--bias", "--reward", "--seed", "ENT", "LR", "KL", "LAMBDA", "INIT", "IDEA")
    kind = {k: "" if k in numbers else str(v) for k, v in {**r["env"], **flags(r["args"])}.items()}
    return json.dumps([kind, round(f.stat().st_size / 1e5) if f.is_file() else str(f)], sort_keys=True)


class Runner:
    def __init__(self, plan: dict) -> None:
        self.p, self.f = plan, RUNS / f"{plan['name']}.json"
        q = queue()
        self.s = {**{k: plan.get(k) for k in ("name", "why", "commit", "arms", "differs", "steps", "stop_at", "keep_best_at", "keep_best", "score")}, "folder": os.getcwd(), "pid": os.getpid(), "born": q.processes()[os.getpid()][1],
                  "state": "begins", "say": "", "runs": {n: dict(arm=r["arm"], seed=r["seed"], state="planned") for n, r in plan["runs"].items()}, "scores": None}
        self.tell()

    def tell(self, state: str | None = None, say: str | None = None) -> None:
        if state:
            self.s["state"] = state
        if say is not None:
            self.s["say"] = say
            print(time.strftime("%H:%M"), state or "", say, flush=True)
        save(self.f, self.s)

    def fail(self, say: str) -> int:
        self.tell("failed", say)
        return 1

    def go(self, name: str, run: dict, total: int, **more: str) -> subprocess.Popen:
        Path("out").mkdir(exist_ok=True)
        with open(f"out/{name}.log", "w") as log:
            return subprocess.Popen(["bash", "allen_bot/xs.sh", name, str(total)], env={**surroundings(run), **more}, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def cut(self, left: dict[str, subprocess.Popen], watch: dict) -> None:
        """Ends the runs that are obviously bad (curvewatch.py). A look that breaks is said once and never ends the plan."""
        ps = None
        for n, p in left.items():
            try:
                why = watch[n].look()
            except Exception as e:  # noqa: BLE001
                if not self.s["runs"][n].get("unwatched"):
                    self.s["runs"][n]["unwatched"] = f"{type(e).__name__}: {e}"[:200]
                    self.tell(say=f"{n} is not watched any more, the look at its curve broke: {self.s['runs'][n]['unwatched']}")
                continue
            if not why:
                continue
            ps = ps or queue().processes()
            tree = below(p.pid, ps)
            mine = [x for x in tree if "allen_bot.train_ppo" in ps[x][2]]
            if mine:
                (Path("runs/xs") / n / "STOPPED.txt").write_text(why + "\n")  # first: xs.sh looks for it when its trainer ends
                for x in {*mine, *(y for m in mine for y in below(m, ps))}:
                    with contextlib.suppress(OSError):
                        os.kill(x, signal.SIGTERM)

    def all_of(self, jobs: dict[str, subprocess.Popen], done, watch: dict | None = None) -> None:
        left, looked = dict(jobs), time.time()
        while left:
            time.sleep(3)
            if watch and time.time() - looked > LOOK:
                self.cut(left, watch)
                looked = time.time()
            for n, p in list(left.items()):
                if p.poll() is not None:
                    del left[n]
                    done(n, p.returncode)

    def kinds(self) -> dict[str, str]:
        """{arm: its first run}"""
        first = {}
        for n, r in self.p["runs"].items():
            first.setdefault(r["arm"], n)
        return first

    def look(self, want: dict) -> str:
        """Every arm by its real start, up to the first round, without a place in the line: "" or what is wrong, in seconds. The trials found the same after 8 minutes, most of it waiting (Speed 12).
        The opponents and the state of the folder are looked at once per kind and pool: the 55 arms of gen 1 loaded the same 78 nets 55 times, 16 minutes (Speed 17)."""
        first = self.kinds()
        self.tell("trial", f"looks whether everything fits together: {', '.join(first)}")
        names, bad, jobs = {f"TRY_{n}": n for n in first.values()}, [], {}
        whole, many = {}, 4 if MAC else 2
        for t, n in names.items():
            r = self.p["runs"][n]
            whole.setdefault((same_kind(r), json.dumps(r["pool"], sort_keys=True), r["env"].get("POOL")), t)
        todo = sorted(names, key=lambda t: t not in whole.values())
        while todo or jobs:
            while todo and len(jobs) < many + (todo[0] not in whole.values()):  # one more of the small ones
                t = todo.pop(0)
                jobs[t] = self.go(t, self.p["runs"][names[t]], self.p["steps"], LOOK="1" if t in whole.values() else "2", PREFLIGHT="off")
            time.sleep(.5)
            for t in [t for t, p in jobs.items() if p.poll() is not None]:
                rc, d = jobs.pop(t).returncode, Path("runs/xs") / t
                if rc or not (d / "args.json").exists():
                    bad.append(f"{names[t]} cannot start (exit {rc}): {why_ended(d)}" + ("" if (d / "train.log").exists() else " " + " ".join(tail(Path(f"out/{t}.log"), 400).split())[-300:]))
                elif x := not_as_asked(want[names[t]]["flags"], got(t)):
                    bad.append(f"{names[t]} does not train what was asked: " + "; ".join(x))
        return " / ".join(bad) or self.compare(names)

    def trials(self, want: dict) -> str:
        """A short run of every kind of settings: "" or what is wrong. Not of every arm: the look before has built each of them up to its first round and compared them all.
        Gen 1 (2026-12-31) had 55 arms of 3 kinds: 55 trials, one after the other, held up its first run for 45 minutes."""
        first = {same_kind(self.p["runs"][n]): n for n in reversed(self.kinds().values())}
        first = {self.p["runs"][n]["arm"]: n for n in reversed(first.values())}
        self.tell("trial", f"a short run of {len(first)} kind{'s' * (len(first) > 1)}: {', '.join(first)}")
        jobs, bad, names = {}, [], {f"TRY_{n}": n for n in first.values()}
        for t, n in names.items():
            r = self.p["runs"][n]
            jobs[t] = self.go(t, {**r, "args": [x for x in _without(r["args"], "--stop-at")] + ["--stop-at", str(self.p["trial"])]}, self.p["steps"], PREFLIGHT="off", QUEUE_FIRST="1")
            time.sleep(2)

        def done(t: str, rc: int) -> None:
            d = Path("runs/xs") / t
            if rc or not (d / "final.pt").exists():
                bad.append(f"the trial of {names[t]} failed (exit {rc}): {why_ended(d)}" + ("" if (d / "train.log").exists() else " " + " ".join(tail(Path(f"out/{t}.log"), 400).split())[-300:]))
            elif x := not_as_asked(want[names[t]]["flags"], got(t)):
                bad.append(f"{names[t]} does not train what was asked: " + "; ".join(x))
        self.all_of(jobs, done)
        for t in names if not bad else ():
            shutil.rmtree(Path("runs/xs") / t, ignore_errors=True)
        return " / ".join(bad)

    def compare(self, names: dict[str, str]) -> str:
        """What the arms wrote down themselves, {folder: run}: do they differ, and only in the test?"""
        a, arms = {t: got(t) for t in names}, list(names)
        for t in arms[1:]:
            d = apart(a[arms[0]], a[t]) + ["--init"] * (self.p["runs"][names[t]]["env"].get("INIT") != self.p["runs"][names[arms[0]]]["env"].get("INIT"))
            if not d:
                return f"{names[arms[0]]} and {names[t]} trained with the same settings: there is nothing to compare"
            if odd := not_the_test(self.p["test"], d):
                return f"{names[t]} differs from {names[arms[0]]} in more than the test: " + ", ".join(f"{k} {a[arms[0]].get(k)} / {a[t].get(k)}" for k in odd)
        self.s["differs"] = {names[t]: {k: [a[arms[0]].get(k), a[t].get(k)] for k in apart(a[arms[0]], a[t])} for t in arms[1:]}
        for t in names:
            shutil.rmtree(Path("runs/xs") / t, ignore_errors=True)
        return ""

    def run(self) -> int:
        watch = beside("curvewatch").Watch if self.p.get("cut", True) else None  # now, not after the trials: if it does not load, that is said at once
        want = asked(self.p)
        if x := [f"{n}: " + ("not here: " + ", ".join(w["missing"]) if w["missing"] else w["error"]) for n, w in want.items() if w["missing"] or w["error"]]:
            return self.fail("; ".join(x))
        if self.p.get("keep_best_at") and load(Path("out/pick.json")):  # chosen already, and this plan goes on
            self.p["trial"] = 0
        out = {n: why for n in self.p["runs"] if (self.p.get("cut", True) or self.p.get("style_every")) and (why := cut_for(Path("runs/xs") / n))}
        todo = {n: r for n, r in self.p["runs"].items() if n not in out and not ((Path("runs/xs") / n / "final.pt").exists() and not (Path("runs/xs") / n / "STOPPED.txt").exists())}
        for n in self.p["runs"]:
            if n not in todo:
                self.s["runs"][n].update(state="cut", why=out[n]) if n in out else self.s["runs"][n].update(state="done")
        if lost := [n for n, r in todo.items() if str(r["env"].get("RESUME", "0")) == "1" and not (Path("runs/xs") / n / "resume.pt").exists()]:  # xs.sh would start from nothing and say nothing
            return self.fail(f"RESUME = 1, but there is no runs/xs/{lost[0]}/resume.pt here to go on from")
        if todo and (bad := self.look(want)):
            return self.fail(bad)
        if todo and self.p["trial"] and (bad := self.trials(want)):
            return self.fail(bad)
        if self.p.get("style_every"):
            return self.in_stages(want)
        on = {}
        if self.p.get("keep_best_at"):
            if bad := self.best_of(want):
                return self.fail(bad)
            todo, on = {n: r for n, r in self.p["runs"].items() if self.s["runs"][n]["state"] == "goes on"}, {"RESUME": "1"}
        if todo:
            self.tell("runs", f"{len(todo)} runs, they take turns with everybody else's")
            jobs = {}
            for n, r in todo.items():
                jobs[n] = self.go(n, r, self.p["steps"], **on)
                self.s["runs"][n]["state"] = "in line"
                time.sleep(3)
            self.tell()

            def done(n: str, rc: int) -> None:
                d = Path("runs/xs") / n
                ok = rc == 0 and (d / "final.pt").exists()
                if self.p.get("cut", True) and (why := cut_for(d)):
                    self.s["runs"][n].update(state="cut", why=why)
                    return self.tell(say=f"{n}: cut, {why}")
                x = not_as_asked(want[n]["flags"], got(n)) if ok else []
                self.s["runs"][n].update(state="done" if ok and not x else "failed", why="; ".join(x) if x else "" if ok else why_ended(d))
                self.tell(say=f"{n}: {self.s['runs'][n]['state']} {self.s['runs'][n]['why']}")
            self.all_of(jobs, done, {n: watch(Path("runs/xs") / n, SRC) for n in jobs} if watch else None)
        if bad := [n for n, r in self.s["runs"].items() if r["state"] not in ("done", "cut")]:
            return self.fail("; ".join(f"{n} {self.s['runs'][n].get('why')}" for n in bad))
        gone = [n for n, r in self.s["runs"].items() if r["state"] == "cut"]
        if len(gone) == len(self.s["runs"]):
            self.tell("done", "every run was cut as clearly worse, there is nothing to score")
            return 0
        if self.p.get("score") and (bad := self.score()):
            return self.fail(bad)
        self.tell("done", "all done" + (f", {'not the best, ended early' if self.p.get('keep_best_at') else 'cut as clearly worse'}: {', '.join(gone)}" if gone else "") + (f", judge them: bfu judge {self.p['name']}" if self.p.get("score") else ""))
        return 0

    def in_stages(self, want: dict) -> int:
        """Row 225 (Allen, 2027-01-01: "checkpoints at every 10 million steps. And at each checkpoint, we should check if the bot is keeping its playstyle. And if it's not, we prune the training"):
        every run trains `style_every` further, then asks for its place in the line again, behind all others; meanwhile boxes.py looks whether it still has the style its arm names. A style counts as lost
        only if a second look with other rounds says so too. One that has collapsed (`fallen`) ends the same way (Allen, 2027-01-02: "pruning bots that are like collapsing or like ditching their playstyle"). Each net that keeps it stays as stages/RUN_10M.pt; `bfu league stages PLAN` puts them in. out/stages.json: what came out."""
        every, steps, runs, f, jobs = self.p["style_every"], self.p["steps"], self.p["runs"], Path("out/stages.json"), {}
        Path("stages").mkdir(exist_ok=True)
        book = {n: load(f).get(n, []) for n in runs}
        net = lambda n, at: Path("stages") / f"{n}_{at // 1_000_000}M.pt"
        fate = lambda n, **k: (self.s["runs"][n].update(**k), self.tell())

        def train(n: str) -> None:
            at, d = (book[n][-1]["at"] if book[n] else 0) + every, Path("runs/xs") / n
            if at > steps:
                return fate(n, state="done", why="")
            if (d / "final.pt").exists() and not net(n, at).exists() and (numbers(d) or {}).get("step", 0) >= at:  # this runner died before it put the net away
                shutil.move(d / "final.pt", net(n, at))
            if net(n, at).exists():  # trained already, and the plan was started again before the look
                return look(n, at, 0)
            go_on = {"RESUME": "1"} if (d / "resume.pt").exists() else {}
            fate(n, state="in line", why="")
            jobs[n] = self.go(n, {**runs[n], "args": _without(runs[n]["args"], "--stop-at") + ["--stop-at", str(at)]}, steps, GATE_LATER="1", **go_on, **({"PREFLIGHT": "off"} if book[n] else {})), at, None

        def look(n: str, at: int, nth: int) -> None:
            e, out = runs[n]["env"], f"out/style_{n}_{at // 1_000_000}M_{nth}.json"
            cmd = STAGE.format(run=n, out=out, parent=e["INIT"], net=net(n, at).as_posix(), seeds=" ".join(str(11 + 2 * nth + i) for i in (0, 1)), maps=e.get("ARENAS", "rooms,maze,enclosed"), style=self.p["says"][runs[n]["arm"]]["style"])
            env = {**os.environ, "PYTHONPATH": ".", "OMP_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "PATH": f"{VENV}/bin:{os.environ['PATH']}", **{k: str(v) for k, v in e.items() if k.startswith("ALLEN_")}}
            with open(f"out/style_{n}.log", "a") as log:
                jobs[n] = subprocess.Popen(["bash", "-c", cmd], env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL), at, (nth, out)

        self.tell("runs", f"{len(runs)} runs in steps of {every / 1e6:g}M, each as long as it keeps its style")
        bad = []
        for n in runs:
            if self.s["runs"][n]["state"] != "cut":
                train(n)
                time.sleep(3)
        while jobs:
            time.sleep(3)
            for n, (p, at, seen) in list(jobs.items()):
                if p.poll() is None:
                    continue
                del jobs[n]
                d = Path("runs/xs") / n
                if seen is None:
                    if p.returncode or not (d / "final.pt").exists() or (x := not_as_asked(want[n]["flags"], got(n))):
                        bad.append(n)
                        fate(n, state="failed", why=why_ended(d) if p.returncode or not (d / "final.pt").exists() else "; ".join(x))
                        continue
                    (shutil.copy if at + every > steps else shutil.move)(d / "final.pt", net(n, at))  # with a final.pt a run counts as finished
                    look(n, at, 0)
                    continue
                seen_by = load(Path(seen[1])).get("nets", {})
                r = next((v for k, v in seen_by.items() if Path(k).name == net(n, at).name), None)
                if p.returncode or r is None:
                    bad.append(n)
                    fate(n, state="failed", why=f"the look at its style broke: {' '.join(tail(Path(f'out/style_{n}.log'), 400).split())[-250:]}")
                    continue
                start = next((v["win"] for k, v in seen_by.items() if Path(k).name != net(n, at).name and "win" in v), None)  # the net it began from, in the same rounds
                weak = fallen(r["win"], start, [x["win"] for x in book[n]])
                if (r["strays"] or weak) and seen[0] == 0:
                    look(n, at, 1)
                    continue
                book[n].append(dict(at=at, net=net(n, at).as_posix(), lost=r["strays"] + weak, box=r["box"], win=r["win"], start=start, kills=r["kills"], kinds=r["kinds"], dashes=r["dashes"]))
                save(f, book)
                if r["strays"] or weak:
                    why = f"{LOST if r['strays'] else FELL} at {at / 1e6:g}M: {'; '.join(r['strays'] + weak)}"
                    (d / "STOPPED.txt").write_text(why + "\n")
                    fate(n, state="cut", why=why)
                    self.tell(say=f"{n}: {why}")
                else:
                    self.tell(say=f"{n}: keeps its style at {at / 1e6:g}M, {r['win']:.0f}% won against the four")
                    train(n)
        if bad:
            return self.fail("; ".join(f"{n} {self.s['runs'][n].get('why')}" for n in bad))
        self.tell("done", f"all done: {sum(not x['lost'] for b in book.values() for x in b)} nets kept their style, {sum(k['state'] == 'cut' for k in self.s['runs'].values())} of {len(runs)} runs ended early")
        return 0

    def best_of(self, want: dict) -> str:
        """Several runs of one recipe up to keep_best_at, then only the best (or the best `keep_best`) goes on (Allen, 2026-12-31: "Should 'start 3, keep the best at 3M' become the rule for flagships from scratch?" "sure").
        Best: wins plus the share of kills by a bounced or recalled disc, against two of the league. Nets from nothing that lack those kills at 3M stay weak (D284)."""
        at, runs, f, few = self.p["keep_best_at"], self.p["runs"], Path("out/pick.json"), self.p.get("keep_best") or 1
        ended = lambda n: (Path("runs/xs") / n / "final.pt").exists() and not (Path("runs/xs") / n / "STOPPED.txt").exists()
        if not f.exists():
            for n in runs:
                self.s["runs"][n].update(size=at, state="done" if ended(n) else "in line")
            self.tell("runs", f"{len(runs)} runs up to {at / 1e6:g}M, then the best {'of them goes on alone' if few == 1 else f'{few} of them go on'}")
            jobs, bad = {}, []
            for n, r in runs.items():
                if not ended(n):
                    saved = {"RESUME": "1"} if (Path("runs/xs") / n / "resume.pt").exists() else {}  # it died on the way, and the plan was started again (RS_2, whose card never answered, D294)
                    jobs[n] = self.go(n, {**r, "args": _without(r["args"], "--stop-at") + ["--stop-at", str(at)]}, self.p["steps"], GATE_LATER="1", **saved)
                    time.sleep(3)

            def done(n: str, rc: int) -> None:
                x = not_as_asked(want[n]["flags"], got(n)) if rc == 0 and ended(n) else [why_ended(Path("runs/xs") / n)]
                self.s["runs"][n].update(state="failed" if x else "done", why="; ".join(x))
                bad.extend(f"{n}: {y}" for y in x)
                self.tell()
            self.all_of(jobs, done)
            if bad:
                return " / ".join(bad)
            self.tell("scores", f"which of the {len(runs)} is the best at {at / 1e6:g}M")
            env = {**os.environ, "PYTHONPATH": ".", "OMP_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "PATH": f"{VENV}/bin:{os.environ['PATH']}"}
            nets = {str(Path("runs/xs") / n / "final.pt"): n for n in runs}
            r = subprocess.run(["python", "-W", "ignore", "-m", "allen_bot.boxes", "3", "out/early.json", *nets, "--foes", *(f"past:{os.path.expanduser('~/.bfu/league')}/{x}.pt" for x in JUDGES), "--seeds", "61", "62"], env=env,
                               capture_output=True, text=True)
            if r.returncode:
                return f"could not see which one is the best: {(r.stdout + r.stderr).strip()[-300:]}"
            seen = {nets[k]: dict(win=round(v["win"], 1), far=round(v["share"]["bounce"] + v["share"]["recall"], 1)) for k, v in load(Path("out/early.json"))["nets"].items()}
            save(f, dict(best=best_seen(seen), go_on=best_seen(seen, few), at=at, seen=seen))
        p = load(f); best = p.get("go_on") or [p["best"]]
        say = lambda n: f"{p['seen'][n]['win']:.0f}% won, {p['seen'][n]['far']:.0f}% of the kills by bounce or recall"
        for n in runs:
            if n not in best:
                self.s["runs"][n].update(state="cut", size=at, why=f"not the best of {len(runs)} at {at / 1e6:g}M: {say(n)}; {p['best']}: {say(p['best'])}")
        for n in best:
            d, k = Path("runs/xs") / n, self.s["runs"][n]
            if not (d / "first.pt").exists():
                (d / "final.pt").rename(d / "first.pt")  # with a final.pt a run counts as finished
            k.pop("size", None)
            k.update(state="done" if ended(n) else "goes on", why="")
        self.tell(say="; ".join(f"{n}: {say(n)}" for n in best) + f": the best {len(best)} of {len(runs)}")
        return ""

    def score(self) -> str:
        c = self.p["score"]
        left = [n for n, r in self.s["runs"].items() if r["state"] == "done"]
        self.tell("scores", f"{len(left)} nets, {c['rounds']} rounds against each of {c['vs']}")
        env = {**os.environ, "PYTHONPATH": ".", "OMP_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "PATH": f"{VENV}/bin:{os.environ['PATH']}"}
        nets, out = [], Path("out") / f"score_{self.p['name']}.json"
        Path("nets/x").mkdir(parents=True, exist_ok=True)
        for n in left:
            d, net = Path("runs/xs") / n, f"nets/x/{n}.pt"
            end = (numbers(d) or {}).get("step", 0) / 1e6
            late = sorted((int(m.group(1)), str(f)) for f in d.glob("ckpt_*M.pt") if (m := re.match(r"ckpt_(\d+)M\.pt", f.name)) and int(m.group(1)) < end - .5)
            files = [f for _, f in late[max(0, len(late) - c["average"] + 1):]] * (c["average"] > 1) + [str(d / "final.pt")]
            r = subprocess.run(["python", "-W", "ignore", "-m", "allen_bot.avgnet", net, *files], env=env, capture_output=True, text=True)
            if r.returncode:
                return f"could not average {n}: {r.stderr.strip()[-200:]}"
            self.s["runs"][n]["net"] = [str(Path(net).resolve()), len(files)]
            nets.append(net)
        ways: dict[str, list[str]] = {}  # a net plays with the ALLEN_ settings it was trained with (D314: one arm of a test with ALLEN_LOOSE=0): nets of other settings in an exam of their own, the same rounds
        for n, net in zip(left, nets):
            ways.setdefault(json.dumps({k: str(v) for k, v in self.p["runs"][n]["env"].items() if k.startswith("ALLEN_")}, sort_keys=True), []).append(net)
        cmd = ["--vs", ",".join(os.path.expanduser(x) for x in c["vs"].split(",")), "--rounds", str(c["rounds"]), "--seed", str(c["seed"]), "--procs", str(c["procs"] or scorers())]
        if len(maps := {r["env"].get("ARENAS", "") for r in self.p["runs"].values()}) == 1 and "" not in maps and '"--maps"' in Path("allen_bot/quickexam.py").read_text(encoding="utf-8"):
            cmd += ["--maps", *maps]  # scored on the maps it trains on (row 218)
        q = queue()
        for _ in range(720):  # beside the trainings of others, never into the last memory
            if q.free_gb()[0] >= 2.5:
                break
            time.sleep(10)
        got = {}
        for i, (way, group) in enumerate(ways.items() or [("{}", [])]):
            part = out.with_suffix(f".{i}.json")
            with open(f"out/score_{self.p['name']}.log", "a" if i else "w") as log:
                jobs = {"score": subprocess.Popen(["nice", "-n", "5", "python", "-W", "ignore", "-m", "allen_bot.quickexam", *group, "--json", str(part), *cmd], env={**env, **json.loads(way)}, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)}
            if MAC:
                subprocess.Popen(["bash", "allen_bot/battery.sh", "watch", str(jobs["score"].pid)], stdout=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
            rc = []
            self.all_of(jobs, lambda n, r: rc.append(r))
            if rc[0] or not part.exists():
                return "the scoring broke: " + " ".join(tail(Path(f"out/score_{self.p['name']}.log"), 400).split())[-250:]
            got.update(load(part))
        save(out, got)
        self.s["scores"] = str(out.resolve())
        return ""


def scorers() -> int:
    """Processes of a scoring job whose plan names no number. The rounds are the same with any (Speed 36)"""
    return getattr(queue(), "MANY", 4) if MAC else 4


LOST, FELL = "style lost", "collapsed"  # how STOPPED.txt begins when a run ended at a look at its style
FALL = 15  # points of wins
STAGE = r"""P=$(python3 -I allen_bot/trainq.py take check style_{run} --pid $$ --total 0); [[ $P =~ ^[1-9]$ ]] || P=2
trap 'python3 -I allen_bot/trainq.py give check --pid $$ > /dev/null' EXIT
python -W ignore -m allen_bot.boxes $P {out} {parent} {net} --seeds {seeds} --maps {maps} --style '{style}'"""  # the parent plays again each time: the same dice, and its own numbers stand beside


JUDGES = ("GA_walk", "SA_119")  # of the league: the early sign was measured against these two (D284)


def best_seen(seen: dict[str, dict], few: int = 0) -> str | list[str]:
    """The run with the most wins and bounce or recall kills together, both in %; with `few` the list of that many best"""
    line = sorted(seen, key=lambda n: -(seen[n]["win"] + seen[n]["far"]))
    return line[:few] if few else line[0]


def cut_for(d: Path) -> str:
    """Why curvewatch.py ended this run, or "" """
    said = " ".join(tail(d / "STOPPED.txt", 300).split())
    return said if said.startswith(("clearly worse", LOST, FELL)) else ""


def fallen(win: float, start: float | None, before: list[float]) -> list[str]:
    """Has a run in steps collapsed? FALL points or more under the net it began from or under its own best look, or under half of it. One save differs from the next by up to 8 (D306), and a bot paid for
    its style gives up some wins for it (the squisher: 55 -> 48), so less than that is no collapse.
    At the first look (nothing in before) only the half counts: new opponents, inputs and pay may cost it at first, nobody has measured how much."""
    top = max([x for x in (start, *before) if x is not None], default=win)
    return [f"wins {top:.0f}% -> {win:.0f}%"] if before and win <= top - FALL or win < top / 2 else []


def _without(args: list[str], flag: str) -> list[str]:
    out, skip = [], False
    for x in args:
        skip = x == flag or skip and not x.startswith("--")
        if not skip:
            out.append(x)
    return out


def scores(f: str) -> dict:
    """A score file of quickexam without its single rounds: what `bfu judge` needs"""
    return {k: {**{x: v[x] for x in ("rounds", "win", "half", "draw") if x in v}, "first": v["games"][0]["seed"] if v.get("games") else None}
            for k, v in load(Path(os.path.expanduser(f))).items() if isinstance(v, dict) and " vs " in k}


def stop(name: str) -> str:
    """Ends a plan: its runner, its runs, their workers. What is saved stays, and the same plan can go on from the finished runs."""
    f = RUNS / f"{name}.json"
    p, ps = load(f), queue().processes()
    if not p:
        return "no such plan"
    if not (p.get("pid") in ps and abs(ps[p["pid"]][1] - p.get("born", 0)) < 120):
        return f"it does not run: {p.get('state')}, {p.get('say')}"
    tree = [p["pid"], *below(p["pid"], ps)]  # the runner first, or it would report its runs as dead
    for sig in (signal.SIGKILL, signal.SIGCONT):
        for x in tree:
            with contextlib.suppress(OSError):
                os.kill(x, sig)
    save(f, {**p, "state": "failed", "say": "stopped by hand"})
    return f"stopped {name}: {len(tree)} processes"


# ---------------------------------------------------------------------------------------------------------------- play
def pause() -> list[int]:
    """Halts every training that runs, and remembers which: one that was halted before stays as it is"""
    q = queue()
    ps = q.processes()
    tops = [p for p, (_, _, c) in ps.items() if re.match(r"\S*python\S* (-\S+ )*(\S+ )?-m allen_bot\.(train_ppo|gate|quickexam|preflight) ", c)]
    todo = sorted({x for p in tops for x in [p, *below(p, ps)] if not ps[x][2].startswith(q.PAUSED)})
    old = [p for p in load(RUNS / "paused").get("pids", []) if p in ps]
    save(RUNS / "paused", dict(pids=sorted({*old, *todo}), at=time.time()))
    for p in todo:
        with contextlib.suppress(OSError):
            os.kill(p, signal.SIGSTOP)
    return todo


def resume(minutes: float = 0) -> int:
    """All that `pause` halted goes on, once nobody has had the game open for so many minutes"""
    last = time.time()
    while minutes and time.time() - last < minutes * 60:
        if not (RUNS / "paused").exists():
            return 0  # somebody else let them go on
        if players():
            last = time.time()
            pause()  # also what began in the meantime
        time.sleep(10)
    while empty():  # its battery.sh believes it is halted already
        time.sleep(30)
    pids = load(RUNS / "paused").get("pids", [])
    for p in pids:
        with contextlib.suppress(OSError):
            os.kill(p, signal.SIGCONT)
    (RUNS / "paused").unlink(missing_ok=True)
    return len(pids)


def main(a: list[str]) -> int:
    if a[0] == "report":
        print(json.dumps(report(*map(float, a[1:]))))
    elif a[0] == "args":
        print(json.dumps(asked(load(Path(a[1])))))
    elif a[0] == "run":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        r = Runner(load(Path(a[1])))
        try:
            return r.run()
        except Exception as e:  # never silent: whoever waits for this plan has to hear of it
            r.fail(f"the runner itself broke: {type(e).__name__}: {e}")
            raise
    elif a[0] == "scores":
        if not (s := scores(a[1])):
            raise SystemExit(f"{a[1]} is not there, or has no scores of quickexam in it")
        print(json.dumps(s))
    elif a[0] == "stop":
        print(json.dumps(stop(a[1])))
    elif a[0] == "pause":
        print(len(pause()))
    elif a[0] == "resume":
        print(resume(float(a[1]) if len(a) > 1 else 0))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
