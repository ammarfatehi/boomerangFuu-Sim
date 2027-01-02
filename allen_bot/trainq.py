"""One line for all trainings of a machine (Allen, 2026-12-30: "Build both", the faster check and one shared queue).

Every session used to write its own waiting: for another session's job file, for "nobody trains here", for free memory. From the evening of 29 December to the next afternoon no training
ran in 10 of 18.5 hours, and in 3.6 of those hours one was waiting. Now xs.sh asks here, so whoever starts a training is in the line:
start all runs at once (`&`, or one job each), every one begins when a place is free. Do not wait for other sessions' files any more.

  python3 allen_bot/trainq.py                                   what runs, what waits, until when there is work
  python3 allen_bot/trainq.py take train|check NAME --pid PID [--total N] [-- the arguments of train_ppo]     waits for its turn (xs.sh does this). Prints how many processes it may use.
  python3 allen_bot/trainq.py give train|check --pid PID        done (a ticket also ends with its process)

A machine has 2 places for trainings and 1 for the checks around them. A training starts when what it will take (`need`: by its workers and the nets in its pool, about 4.2 GB; code whose workers keep the weights of their opponents, before cardplay.let_go: 4.3 with 7 bots, 6.7 with 46)
fits into the free memory, less what the runs that go already will still take, and 1 GB of memory and swap stays over (Linux). And at least 90 s after the last one.
(The first version asked for 4.5 GB whatever the run: on 2026-12-30 at 16:00 it let two leagues of 46 in, 13.4 GB, and WSL hung for 7 minutes.)
Checks: first those with QUEUE_FIRST=1 (xs.sh sets it for the last check of a finished training), then those of trainings to come, then scoring jobs (no --total). Beside a check that has gone on for
4 minutes one of a training may go, if the memory is there: on 2026-12-31 five finished trainings waited 1 to 2 hours for a check of 1 minute, behind one scoring job (Speed 14).
Several checks at once go where no training waits and there are processors for them (`room`): at the end of gen 1 eight checks of 4 minutes went one by one on a PC that was 76% idle (Speed 26).
On a Mac a scoring job gets 8 processes (`MANY`), not 4: its processor is two thirds idle beside two trainings (Speed 36).
Who is next: trials (1M decisions at most), then QUEUE_FIRST=1, then the folder that has fewer trainings running, then who came first.
Trainings that did not ask (older folders) are seen and take a place too. ALLEN_QUEUE=off: do not ask. ALLEN_QUEUE_SLOTS: other places; ALLEN_QUEUE_GB: this much has to be free, whatever the run.
Only the standard library, and nothing from allen_bot: it also has to run when a build is broken."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

TRIAL = 1_000_000  # decisions
PAUSED = "(halted) "
CHECKS = 90  # s a training needs beside its steps, about: loading, its last check
WARM = 200_000  # decisions until the speed of a training says anything: it begins at a tenth
SETTLE = 90  # s until a training has the memory it needs
LONG = 240  # s: a check that has held the place for longer (a scoring job takes an hour or two) keeps the checks of trainings waiting no more (Speed 14)
CHECK_TAKES = {4: 1.3, 2: 1.0}  # GB a check takes, by its processes (measured on 2026-12-31: the gate)
MANY = 8  # processes of a scoring job on a Mac, .45 GB each. A third less time with the same rounds, and the trainings beside it lose as many steps in all as with 4. Not for a training's own checks: gate.py plays other rounds with more than 4, and is no faster
BEFORE_TAKES = {4: 3.2, 2: 1.9}  # the check before a run, which measures the opponents, 20 at a time in each process
SPARE = 0.5  # GB of memory that a check leaves
BUSY = 7  # processes of a training: 6 workers and the trainer
OVER = 1.0  # GB of memory and swap that have to stay free
CARD, WIDE, WAS = 8.0, (1.75, 0.0014), (2.2, 0.0033)  # GB of the desktop's card for all 4x nets (10, less Windows and a margin); what one takes, and each row of its minibatches: 1,024 of them 3.2 GB, 256 2.1 (3.05 and 1.91 seen); before Speed 40: 5.6 and 3.0
SMALL, FULL = 2.2, 9.0  # GB of that card: one training with a smaller net (1.96 to 2.5 seen), and all that is on it, trials too. Above it the card loses a job now and then, and who waits for that one hangs (D304)
GAMES, GAME = 384, 0.0005  # GB a game beyond these: 1,536 of them took .5 GB more in the trainer (TRY_BIG_1, which the kernel killed on 2026-12-31)
SHARES = 0.19  # GB a worker holds by itself where all are copies of one process (cores.crew): 6 workers and 14 bots 3.2 GB in all instead of 4.4 (Speed 12)
TRAINER, WORKER, NET, GONE = 1.85, 0.38, 0.0103, 0.0007  # GB: the trainer, a worker, and each net of the pool in each worker (measured with swap: 7 bots 4.3 GB, 46 bots 6.7, 6 workers); a net whose weights were let go


def home() -> Path:
    return Path(os.environ.get("ALLEN_QUEUE_DIR") or Path.home() / ".bfu_queue")


def slots(kind: str) -> int:
    return int(os.environ.get("ALLEN_QUEUE_SLOTS", 2)) if kind == "train" else 1


def cores() -> int:
    """Processes that this machine works off side by side. A Mac's slowest cores are left to whoever sits at it."""
    n = os.cpu_count() or 4
    return n if Path("/proc").is_dir() else n * 2 // 3


def room(all_: list[dict], ps: dict, run: list[dict]) -> bool:
    """May one more check go beside those that `run`? Only if no training waits for the machine, and with a processor for everybody (Speed 26)"""
    trains = [t for t in all_ if t["kind"] == "train"]
    if any(t["state"] != "run" for t in trains):
        return False
    return BUSY * (len(trains) + len(strangers(ps, all_))) + sum(min(t.get("procs", 4), 4) for t in run) + 4 <= cores()


def twin(t: dict, run: list[dict]) -> bool:
    """A check that would measure the same opponents with the same net as one that goes already: when that is through, it finds the numbers in the book"""
    return "net" in t and any(r.get("net") == t["net"] and r["folder"] == t["folder"] for r in run)


def free_gb() -> tuple[float, float]:
    """(memory, swap) that can still be taken; not measured on a Mac (no limit of 12 GB there)."""
    try:
        t = Path("/proc/meminfo").read_text()
        return tuple(int(re.search(k + r":\s+(\d+)", t).group(1)) / 1e6 for k in ("MemAvailable", "SwapFree"))
    except (OSError, AttributeError):
        return 999.0, 999.0


DRIVES = Path("/mnt")  # the disk of the PC's Linux is a file on a Windows drive (X:\WSL). It grows, never shrinks by itself, and with the drive full nothing in Linux can be written: all trainings died of it on 2027-01-02
DISK_LEAST = 15  # GB: with less than that no training begins


def disk() -> tuple[int, str]:
    """-> (GB that can still be written, where that is when it is not simply "the disk")"""
    free = {"": shutil.disk_usage(Path.home()).free}
    if sys.platform != "darwin" and DRIVES.is_dir():
        on = {f.parents[2] for f in DRIVES.glob("?/WSL/*/ext4.vhdx")} or {d for d in (DRIVES / "c",) if d.is_dir()}  # where nobody moved it, Windows keeps it on C:
        free.update({f" on drive {d.name.upper()}:, which holds the disk of Linux": shutil.disk_usage(d).free for d in on})
    where = min(free, key=lambda k: free[k])
    return round(free[where] / 1e9), where


def lets_go(args: list[str]) -> bool:
    """Whether the workers of this folder's code drop their opponents' weights (cardplay.let_go) in such a run. This file is also copied into older folders, so it looks at the code beside it."""
    f = Path(__file__).with_name("cardplay.py")
    code = f.read_text(encoding="utf-8") if f.exists() else ""
    never = {"--overlap", "--rewind", "--oracle-actor", "--no-rollout-workers"} | (set() if "def played(" in code else {"--own-router", "--router-from"})  # Speed 13
    return "def let_go(" in code and os.environ.get("ALLEN_CARD_PLAY", "1") != "0" and not never & set(args)


def shares() -> bool:
    """Whether the workers of this folder's code share what they load (cores.crew; Linux only)."""
    f = Path(__file__).with_name("parallel_env.py")
    return sys.platform == "linux" and os.environ.get("ALLEN_CREW", "1") != "0" and f.exists() and "ctx = crew(" in f.read_text(encoding="utf-8")


def need(args: list[str], net: float = NET, worker: float = WORKER) -> float:
    """GB a training with these arguments will take in all. net: for each opponent's net in a worker; a past self ("self") always keeps its weights"""
    def after(flag):
        at = args.index(flag) + 1 if flag in args else len(args)
        return args[at:next((i for i in range(at, len(args)) if args[i].startswith("--")), len(args))]
    scripted = lambda x: x in ("mickbot", "juker", "jukers") or x.startswith(("aimbot:", "fighter:", "commit:"))
    w, g = after("--workers"), after("--envs")
    return TRAINER + max(0, (int(g[0]) if g and g[0].isdigit() else GAMES) - GAMES) * GAME + (int(w[0]) if w and w[0].isdigit() else 6) * (worker + sum(NET if x == "self" else net for x in after("--pool-ckpts") if not scripted(x)))


def whole(args: list[str]) -> bool:
    """A training of more than 1,024 games with the 4x net took 12 to 16 GB on the laptop; two of them put 21 GB into the swap (D294). It gets the machine for itself."""
    g = args[args.index("--envs") + 1] if "--envs" in args[:-1] else ""
    return g.isdigit() and int(g) > 1024


def wide(args: list[str], was: bool = False) -> float:
    """GB of the desktop's card that a 4x net (a trunk of 768) takes, 0 for a smaller one. Two with minibatches of 1,024 want more than it has: they waited ten times as long for it and made 4,500 steps a
    second together, one alone 5,000 to 5,600 (D294). Beside a smaller net one is fine, and two with small batches are too: 5,260 together, one alone 3,300 (Speed 38). With the code of Speed 40 any two
    have room: 10,500 together. A Mac's card uses the machine's own memory."""
    after = lambda f: args[args.index(f) + 1] if f in args[:-1] else ""
    a, m = after("--arch"), after("--minibatch-size")
    if sys.platform != "linux" or not a.isdigit() or int(a) < 768:
        return 0
    base, row = WAS if was or not Path(__file__).with_name("cuda_lstm.py").exists() else WIDE  # this copy of the file lies in the folder that trains
    return round(base + row * (int(m) if m.isdigit() else 1024), 1) if int(a) == 768 else CARD


def on_card(t: dict, ps: dict) -> float:
    """What the net of a ticket takes there. The tickets of older copies of this file only say that it is a 4x one: their command says the rest"""
    w = t.get("wide") or 0
    return max((wide(c.split(), True) for c in cmds(t["pid"], ps) if "--minibatch-size" in c), default=0) or round(WAS[0] + WAS[1] * 1024, 1) if w is True else w


def has_room(me: dict, run: list[dict], ps: dict) -> bool:
    """Is there room for it on the desktop's card beside these? A trial takes as much as its training: of 6 trials that made it too full, two ended with a job that the card lost; of 130 others none (D304)"""
    if sys.platform != "linux" or not run:
        return True
    gb = lambda t: on_card(t, ps) or SMALL
    big = [gb(t) for t in run if t.get("wide")]
    return gb(me) + sum(map(gb, run)) <= FULL and not (me.get("wide") and big and gb(me) + sum(big) > CARD)


def own_args() -> list[str]:
    """An xs.sh from before this passes no arguments, but its settings are in the environment."""
    return ["--workers", os.environ.get("WORKERS", "6"), "--pool-ckpts", *os.environ.get("POOL", "").split()]


def taken(pid: int, ps: dict) -> float:
    """GB that this process and all below it hold, swap included. Without /proc: everything it will ever need."""
    if not Path("/proc/meminfo").exists():
        return 999.0
    below = {}
    for p, (up, _, _) in ps.items():
        below.setdefault(up, []).append(p)
    todo, kb = [pid], 0
    while todo:
        p = todo.pop()
        todo += below.get(p, [])
        with contextlib.suppress(OSError):
            kb += sum(int(x) for x in re.findall(r"^(?:Pss_Anon|SwapPss):\s+(\d+)", Path(f"/proc/{p}/smaps_rollup").read_text(), re.M))  # workers share a part (cores.crew): each has its share of it
    return kb / 1e6


def to_come(all_: list[dict], ps: dict) -> float:
    """GB that everything that runs will still take: a run that has just begun holds little yet"""
    s = 0.0
    for t in all_:
        if t["state"] == "run":
            all_of_it = t.get("need") or CHECK_TAKES.get(t.get("procs", 4), 2.0) if t["kind"] == "check" else t.get("need") or max([need(c.split()) for c in cmds(t["pid"], ps)], default=need(["--workers", "6"]))
            s += max(0.0, all_of_it - taken(t["pid"], ps))
    return s + sum(max(0.0, need(ps[pid][2].split()) - taken(pid, ps)) for pid, _, _ in strangers(ps, all_))


def cmds(pid: int, ps: dict) -> list[str]:
    """The trainings right below this process (a ticket of an older trainq.py does not say what its run needs)"""
    return [c for up, _, c in ps.values() if up == pid and "allen_bot.train_ppo" in c]


def processes() -> dict[int, tuple[int, float, str]]:
    """pid -> (parent, start, command); PAUSED before the command of one that was halted (kill -STOP)"""
    out = {}
    r = subprocess.run(["ps", "-axo", "pid=,ppid=,stat=,lstart=,command="], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})
    for line in r.stdout.splitlines():
        p = line.split(None, 8)
        if len(p) == 9:
            with contextlib.suppress(ValueError):
                out[int(p[0])] = (int(p[1]), time.mktime(time.strptime(" ".join(p[3:8]))), PAUSED * p[2].startswith("T") + p[8])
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
    """Trainings that run without a ticket: (pid, start, name). A halted one takes no place: one on the laptop has been halted since 27 December, for good."""
    trainer = lambda c: re.match(r"\S*python\S* (-\S+ )*(\S+ )?-m allen_bot\.train_ppo ", c) is not None
    held, out = {t["pid"] for t in mine if t["kind"] == "train" and t["state"] == "run"}, []
    for pid, (up, born, cmd) in ps.items():
        if not trainer(cmd) or trainer(ps.get(up, (0, 0, ""))[2].replace(PAUSED, "", 1)):
            continue
        above, k = pid, 0
        while above in ps and above not in held and k < 20:
            above, k = ps[above][0], k + 1
        if above not in held:
            m = re.search(r"--out (\S+)", cmd)
            out.append((pid, born, Path(m.group(1)).name if m else "?"))
    return out


def turn(me: dict, all_: list[dict], ps: dict, now: float, free: tuple[float, float]) -> tuple[int, str]:
    """(processes it may use, "") when it is my turn, else (0, why not)"""
    same = [t for t in all_ if t["kind"] == me["kind"]]
    run, wait = [t for t in same if t["state"] == "run"], [t for t in same if t["state"] == "wait"]
    if me["kind"] == "check":
        # one more, and only of a training. Not beside another training's check: since those take 5 minutes there were two of them most of the time, 5.3 GB, and with the swap full both trainings lost a third of their speed (Speed 24)
        more = room(all_, ps, run)
        beside = not more and 0 < len(run) == slots("check") and any(now - t["since"] >= LONG and t["total"] < 1000 for t in run)
        if len(run) >= slots("check") and not more and not (beside and me["total"] > 0) or twin(me, run):
            return 0, "running: " + ", ".join(t["name"] for t in run)
        wait = [t for t in wait if (t["total"] > 0 or not beside) and not twin(t, run)]
        if wait and wait[0]["pid"] != me["pid"]:
            return 0, f"{wait[0]['name']} comes first"
        gb, takes = free[0] - to_come(all_, ps), lambda n: me.get("need") or (BEFORE_TAKES if me.get("before") else CHECK_TAKES)[n]
        spare = 0.0 if me.get("need") else SPARE  # who named a number has thought of it
        n = next((n for n in CHECK_TAKES if gb >= takes(n) + spare and gb + free[1] >= takes(n) + OVER), 0)
        if n == 4 and free[0] >= 900 and not (run or me["total"] or me.get("need")):  # 900: a Mac
            n = MANY
        return n, "" if n else f"{gb:.1f} GB and {free[1]:.1f} of swap free, {takes(2) + spare:.1f} and in all {takes(2) + OVER:.1f} needed"
    if (had := disk())[0] < DISK_LEAST:
        return 0, f"only {had[0]} GB left{had[1] or ' of disk'}, {DISK_LEAST} needed"
    other = strangers(ps, all_)
    # One trial goes beside the full trainings: it is over in half a minute, and a whole plan waits for it (Speed 12)
    short = sum(0 < t["total"] <= TRIAL for t in run)
    long_, trial = len(run) - short + len(other), 0 < me["total"] <= TRIAL
    if long_ + short > slots("train") if trial else long_ + max(short - 1, 0) >= slots("train"):
        return 0, "running: " + ", ".join([t["name"] for t in run] + [x[2] for x in other])
    if not trial and (big := [t["name"] for t in run if t["total"] > TRIAL and (me.get("whole") or t.get("whole"))] + [x[2] for x in other if me.get("whole")]):
        return 0, f"running: {', '.join(big)}, and one of the two needs the machine for itself"
    if not has_room(me, run, ps):
        return 0, f"running: {', '.join(t['name'] for t in run)}, and beside them it does not fit on the card"
    wait = [t for t in wait if has_room(t, run, ps)]  # a smaller one goes past them
    first = min(wait, key=lambda t: (t["total"] > TRIAL, not t["first"], sum(r["folder"] == t["folder"] for r in run), t["t"]))
    if first["pid"] != me["pid"]:
        return 0, f"{first['name']} is next"
    last = max([t["since"] for t in run] + [x[1] for x in other], default=0)
    if now - last < SETTLE and free[0] < 900:  # not on a Mac: 34 GB, and not measured
        return 0, "the last one is still taking its memory"
    late = to_come(all_, ps)
    gb, fixed = free[0] - late, os.environ.get("ALLEN_QUEUE_GB")
    least = float(fixed) if fixed else me.get("need") or need(["--workers", "6"])
    if gb < least:
        return 0, f"{gb:.1f} GB free" + (f" (the runs that go take {late:.1f} more)" if late >= 0.1 else "") + f", {least:.1f} needed"
    return (1, "") if fixed or gb + free[1] >= least + OVER else (0, f"{gb:.1f} GB and {free[1]:.1f} of swap free, {least + OVER:.1f} needed")


def take(kind: str, name: str, pid: int, total: int = 0, args: list[str] | None = None, every: float = 5.0, gb: float = 0.0, again=None) -> int:
    """Waits until it is this one's turn -> processes it may use. 0: its owner is gone. gb: a check that needs more memory than others. QUEUE_BEFORE=1: the check that measures the opponents (an older copy of this file does not know it and takes no harm). again: called now and then while it waits (`anew`)"""
    say = lambda s: print(f"queue {time.strftime('%H:%M')}: {name} {s}", file=sys.stderr, flush=True)
    ps = processes()
    if pid not in ps:
        return 0
    t0 = time.time()
    if args and "--stop-at" in args[:-1]:  # it ends there, whatever its schedule says
        total = min(total or 10**12, int(args[args.index("--stop-at") + 1]))
    me = dict(kind=kind, name=name, folder=os.getcwd(), pid=pid, born=ps[pid][1], t=t0, total=total, first=os.environ.get("QUEUE_FIRST") == "1", state="wait", since=t0)
    before = kind == "check" and os.environ.get("QUEUE_BEFORE") == "1"
    if kind == "check":
        me["t"] += -86400 if me["first"] else 0 if total > 0 else 86400  # checks go by age alone, also in the older copies of this file that wait there
        me |= ({"need": gb} if gb else {}) | ({"before": True, "net": os.environ.get("QUEUE_NET", "")} if before else {})
    if kind == "train":
        args = args or own_args()
        me["need"] = round(need(args, GONE if lets_go(args) else NET, SHARES if shares() else WORKER), 2)
        me |= ({"whole": True} if whole(args) else {}) | ({"wide": wide(args)} if wide(args) else {})
    with locked():
        if old := next((t for t in tickets(ps) if t["pid"] == pid and t["kind"] == kind and t["state"] == "wait" and t["name"] == name), None):  # it waits already, and went on with a newer copy of this file
            me, t0 = {**me, **{k: old[k] for k in ("t", "since", "first") if k in old}}, old["since"]
        save(me)
    told = None
    while True:
        ps = processes()
        if me.get("wide"):
            me["wide"] = wide(args)  # a speedup that came while it waited may make it smaller
        with locked():
            all_ = tickets(ps)
            if all(t["pid"] != pid or t["kind"] != kind for t in all_):
                return 0
            n, why = turn(me, all_, ps, time.time(), free_gb())
            if n:
                save({**me, "state": "run", "since": time.time(), "procs": n} | ({"need": BEFORE_TAKES[n]} if before and not gb else {}))
        if n:
            if time.time() - t0 > 60:
                say(f"has its turn after {(time.time() - t0) / 60:.0f} min")
            return n
        if told is None or time.time() - told > 600:  # now and then, not at every change
            say(f"waits ({kind}): {why}")
            told = time.time()
        time.sleep(every)
        if again:
            again()


def first(kind: str, pid: int) -> None:
    """To the front of its line, if it still waits there: somebody waits for it now (a run that is trained and stood behind the first checks of runs that were not, 2 hours: AURORA, 2026-12-31)"""
    with locked():
        f = home() / f"{kind}-{pid}.json"
        t = json.loads(f.read_text()) if f.exists() else {}
        if t.get("state") == "wait" and not t["first"]:
            save({**t, "first": True, "t": t["t"] - 86400 * (kind == "check")})


def give(kind: str, pid: int) -> None:
    with locked():
        (home() / f"{kind}-{pid}.json").unlink(missing_ok=True)


def pace(d: Path) -> tuple[int, int]:
    """(steps, steps a second over its last two minutes) of the run in folder d; (0, 0) when it has not written any. The `sps` in the file is the mean since its start, halts and all."""
    f = d / "metrics.jsonl"
    try:
        with open(f, "rb") as h:
            h.seek(max(0, f.stat().st_size - 300_000))
            rows = [x for x in h.read().decode(errors="replace").splitlines() if '"sps"' in x and x.startswith("{") and x.endswith("}")]
        last = json.loads(rows[-1])
        old = [(int(m.group(1)), float(m.group(2))) for x in rows[:-1] if (m := re.search(r'"step": (\d+).*?"time": ([\d.]+)', x))]
    except (OSError, ValueError, IndexError):
        return 0, 0
    old = [(s, t) for s, t in old if 0 < last.get("time", 0) - t <= 120 and s < last["step"]]
    return last["step"], round((last["step"] - old[0][0]) / (last["time"] - old[0][1]) if old else last["sps"])


def play(line: list[dict], now: float, speed: float) -> None:
    """Puts `ends` into every one of the line: when it is through, by letting the rules of turn() run on (memory left out: nobody knows it beforehand).
    Each has folder, name, size, state (trains, paused, last check, waits) and what is known of: step, sps, since, first, asked. A paused one never ends. speed: of a training that has not begun.
    The only place that works this out: `bfu status`, the page for Allen and status() below all take it from here."""
    busy, wait = [], []
    for x in line:
        x["ends"] = None
        if x["state"] == "trains":
            x["ends"] = now + CHECKS + (max(0, x["size"] - x["step"]) / (x.get("sps") if x.get("sps") and x["step"] >= WARM else speed) if x.get("step") else max(0.0, x["size"] / speed - (now - x.get("since", now))))
            busy.append((x["ends"], x["folder"]))
        elif x["state"] == "waits":
            wait.append(x)
    for i, x in enumerate(sorted((x for x in line if x["state"] == "last check"), key=lambda x: x.get("asked", now))):
        x["ends"] = now + CHECKS * (i + 1)  # one at a time
    free = max([now, *(x["ends"] for x in line if x["state"] == "trains" and 0 < x["size"] <= TRIAL)])
    busy = [(x["ends"], x["folder"]) for x in line if x["state"] == "trains" and not 0 < x["size"] <= TRIAL]
    for x in sorted((x for x in wait if 0 < x["size"] <= TRIAL), key=lambda x: (not x.get("first"), x.get("asked", now))):  # one after the other, beside the full ones
        x["ends"] = free = free + x["size"] / speed + CHECKS
        wait.remove(x)
    while wait:
        busy.sort()
        at = now
        while len(busy) >= slots("train"):
            at = max(now, busy.pop(0)[0])
        x = min(wait, key=lambda x: (x["size"] > TRIAL, not x.get("first"), sum(f == x["folder"] for _, f in busy), x.get("asked", now)))
        wait.remove(x)
        x["ends"] = at + x["size"] / speed + CHECKS
        busy.append((x["ends"], x["folder"]))


def status() -> str:
    ps, now = processes(), time.time()
    with locked():
        all_ = tickets(ps)
    out = []
    run = [t for t in all_ if t["kind"] == "train" and t["state"] == "run"]
    for pid, born, n in strangers(ps, all_):
        with contextlib.suppress(OSError):
            m = re.search(r"--total (\d+)", ps[pid][2])
            run.append(dict(name=n, stray=pid, folder=os.readlink(f"/proc/{pid}/cwd") if Path("/proc").is_dir() else "?", total=int(m.group(1)) if m else 0, since=born))
    wait = [t for t in all_ if t["kind"] == "train" and t["state"] == "wait"]
    far = [pace(Path(t["folder"]) / "runs/xs" / t["name"]) for t in run]
    speed = [p[1] for p in far if p[1] and p[0] >= WARM]
    line = [dict(folder=t["folder"], name=t["name"], size=t["total"], state="trains", step=p[0], sps=p[1], since=t["since"]) for t, p in zip(run, far)]
    line += [dict(folder=t["folder"], name=t["name"], size=t["total"], state="waits", first=t.get("first"), asked=t["t"]) for t in wait]
    play(line, now, sum(speed) / len(speed) if speed else 5000.0)  # one that has not said anything yet: as fast as the others
    end = lambda x: f"{(x['ends'] - now) / 60:.0f} min"
    for t, p, x in zip(run, far, line):
        out.append(f"trains   {t['name']:14s} {Path(t['folder']).name:14s} " + (f"{p[0] / max(1, t['total']):4.0%}, {p[1]:,}/s, done in about {end(x)}" if p[0] else f"since {(now - t['since']) / 60:.0f} min") + (f", {took:.1f} GB" if (took := taken(t.get("pid", t.get("stray")), ps)) < 900 else "") + ("" if "pid" in t else "   (did not ask)"))
    for t, x in zip(wait, line[len(run):]):
        out.append(f"waits    {t['name']:14s} {Path(t['folder']).name:14s} {t['total'] / 1e6:g}M, {t.get('need') or 0:.1f} GB, done in about {end(x)}; {turn(t, all_, ps, now, free_gb())[1] or 'starts now'}")
    out += [f"{'checks  ' if t['state'] == 'run' else 'to check'} {t['name']:14s} {Path(t['folder']).name:14s} " + (f"since {(now - t['since']) / 60:.0f} min" if t["state"] == "run" else turn(t, all_, ps, now, free_gb())[1] or "starts now") for t in all_ if t["kind"] == "check"]
    if not any(x.startswith(("trains", "waits")) for x in out):
        return "\n".join(out + ["nothing trains, the next ones are being checked" if out else "nothing trains and nothing waits: the machine is free"])
    return "\n".join(out + [f"work for about {max(x['ends'] - now for x in line) / 3600:.1f} h more" + (f" ({gb:.1f} GB free)" if (gb := free_gb()[0]) < 900 else "")])


def anew():
    """Whoever waits goes on with the newest rules: `bfu speedup` puts a newer trainq.py into folders that wait, and until Speed 38 only what started later read it. Same process, same place in the line."""
    me = Path(__file__).resolve()
    look = lambda: me.read_bytes() if me.is_file() else b""
    was = look()

    def again() -> None:
        if (now := look()) and now != was:
            try:
                compile(now, str(me), "exec")
            except (SyntaxError, ValueError):
                return
            sys.stdout.flush(), sys.stderr.flush()
            os.execv(sys.executable, [sys.executable, "-I", str(me), *sys.argv[1:]])
    return again


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do")
    for do in ("take", "give", "first"):
        a = sub.add_parser(do)
        a.add_argument("kind", choices=("train", "check"))
        if do == "take":
            a.add_argument("name")
            a.add_argument("--total", type=int, default=0)
        a.add_argument("--pid", type=int, required=True)
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    if a.do is None:
        print(status())
    elif os.environ.get("ALLEN_QUEUE") == "off":
        print(4 if a.do == "take" else "")
    elif a.do == "take":
        n = take(a.kind, a.name, a.pid, a.total, argv[cut + 1:], again=anew())
        print(n)
        return 0 if n else 1
    else:
        (give if a.do == "give" else first)(a.kind, a.pid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
