"""Calculations of the robot sessions stay on 4 of this PC's 16 threads while bots train on it (D310).

Allen, 2027-01-01, asked "Tie robot programs to 4 of the PC's 16 threads while bots train?": "Yes, limit them". Four programs that sliced at once took 11 threads, and the 300M run made 3,000 steps/s
instead of 9,700: its six workers wait for the slowest one. Low priority does not help there, fewer threads do (cores.aside).
What counts: a program of TOOLS that takes half a thread or more and that a Claude session of a robot project started (every such program carries that session's number). Nothing else: not Allen's own
programs, not ours, no window of Bambu Studio that only stands open. Nothing is stopped or slowed in another way, and with the last training each gets its threads back.
It lives in the board's process (bfu_board.loop). `bfu limit off` switches it off, `bfu limit on` on again."""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path

from bfu_jobs import home, load, save

PROJECTS = ("humanoid",)  # the robot sessions' folders, as Claude names them below ~/.claude/projects
NOT_ROBOT = ("local_0e4498e3-add4-49ea-8981-f9a5ae1aaf98",)  # sessions in such a folder that do something else: the reels
TOOLS = re.compile(r"(python|pythonw|bambu-studio|orca-slicer|ccx\w*|gmsh|openscad\w*|freecad\w*)\.exe$", re.I)
THREADS, HEAVY, EVERY = 4, 0.5, 3.0  # threads they share, threads one takes to count, s between two looks
OLD = 900  # s: an answer about the PC's trainings that is older says nothing any more
PROJECTS_AT = Path.home() / ".claude" / "projects"


def theirs(session: str) -> bool:
    """Is this Claude session one of a robot project?"""
    return bool(re.fullmatch(r"[\w-]{8,}", session)) and any(any(p in f.parent.name for p in PROJECTS) for f in PROJECTS_AT.glob(f"*/{session}.jsonl"))


def trains(now: float) -> bool | None:
    """Does a bot train on this PC? As the board saw it last; None: it has not seen the PC for too long"""
    s = load(home() / "state.json"); pc = (s.get("machines") or {}).get("pc")
    if not isinstance(pc, dict):
        return None if now - s.get("at", 0) < OLD else False
    return now - s.get("at", 0) < OLD and any(x.get("state") == "trains" and not x.get("halted") for x in pc.get("runs", []))


class Limit:
    """Who is limited: {pid: (when it was born, the threads it had)}. It is written down, so the next process can give them back"""

    def __init__(self, ps=None):
        if ps is None:
            import psutil as ps
        self.ps, self.file, self.off = ps, home() / "limit.json", home() / "limit_off"
        self.held = {int(k): tuple(v) for k, v in load(self.file).get("held", {}).items()}
        self.robot: dict[str, bool] = {}
        self.spent: dict[tuple, tuple[float, float]] = {}  # (pid, born) -> (when, its seconds of processor time)
        self.no: set = set()  # not theirs, never asked again
        n = ps.cpu_count() or 1
        self.few = list(range(n - THREADS, n)) if n >= 12 else None
        self.sure = 0.0  # when the board last saw what trains here

    def _mine(self, p) -> bool:
        e = p.environ(); s = e.get("CLAUDE_CODE_SESSION_ID", "")
        if e.get("CLAUDE_CODE_HOST_SESSION_ID") in NOT_ROBOT:
            return False
        if s not in self.robot:
            self.robot[s] = bool(s) and theirs(s)
        return self.robot[s]

    def _keep(self, p, born: float) -> None:
        had = p.cpu_affinity()
        if set(had) <= set(self.few):  # a child of a limited one begins like this: it gets all threads back as well
            had = list(range(self.ps.cpu_count()))
        else:
            p.cpu_affinity(self.few)
        self.held[p.pid] = (born, had)

    def look(self, now: float) -> None:
        alive, was = set(), dict(self.held)
        for p in self.ps.process_iter(["pid", "name", "create_time"]):
            pid, name, born = p.info["pid"], p.info["name"] or "", p.info["create_time"]
            key = pid, born
            if not TOOLS.fullmatch(name) or key in self.no:
                continue
            alive.add(key)
            if self.held.get(pid, (None,))[0] == born:
                continue
            try:
                t = sum(p.cpu_times()[:2]); at, before = self.spent.get(key, (born, 0.0)); self.spent[key] = now, t
                if now - at < 0.5 or (t - before) / (now - at) < HEAVY:
                    continue
                if self._mine(p):
                    self._keep(p, born)
                else:
                    self.no.add(key)
            except (self.ps.Error, OSError):  # it has ended, or belongs to the system
                continue
        self.held = {k: v for k, v in self.held.items() if (k, v[0]) in alive}
        self.spent = {k: v for k, v in self.spent.items() if k in alive}
        if self.held != was:
            self._write(now)

    def free(self, now: float) -> None:
        """All of them get their threads back"""
        if not self.held:
            return
        for pid, (born, had) in self.held.items():
            try:
                p = self.ps.Process(pid)
                if p.create_time() != born:  # another one has its number now
                    continue
                for c in [p, *p.children(recursive=True)]:  # what it started began with its few threads
                    if set(c.cpu_affinity()) <= set(self.few):
                        c.cpu_affinity(list(had))
            except (self.ps.Error, OSError):
                pass
        self.held, self.spent = {}, {}
        self._write(now)

    def _write(self, now: float) -> None:
        save(self.file, dict(at=now, held={k: list(v) for k, v in self.held.items()}))

    def step(self, now: float) -> None:
        t = False if self.off.exists() or self.few is None else trains(now)
        if t is not None:
            self.sure = now
        elif now - self.sure > OLD:
            t = False
        if t:
            self.look(now)
        elif t is False:
            self.free(now)


def start(stop: threading.Event) -> threading.Thread | None:
    """In the board's process, until `stop` is set"""
    try:
        it = Limit()
    except ImportError:  # no psutil
        return None

    def run():
        while not stop.is_set():
            try:
                it.step(time.time())
            except Exception as e:  # noqa: BLE001  the board goes on
                save(home() / "limit_wrong.json", dict(at=time.time(), wrong=f"{type(e).__name__}: {e}"[:500]))
            stop.wait(EVERY)
    t = threading.Thread(target=run, name="limit", daemon=True); t.start()
    return t


def says(now: float) -> str:
    """One line for `bfu status` and `bfu limit`; empty: nobody is limited"""
    if (home() / "limit_off").exists():
        return "robot programs: no limit (switched off; `bfu limit on`)"
    n = len(load(home() / "limit.json").get("held", {}))
    return f"robot programs: {n} of them on {THREADS} threads while bots train here (Allen's yes, D310; `bfu limit off` ends it)" if n else ""


def limit(a, bfu) -> int:
    """bfu limit [on|off]"""
    f = home() / "limit_off"
    if a.what == "off":
        f.parent.mkdir(parents=True, exist_ok=True); f.touch()
        Limit().free(time.time())
    elif a.what == "on":
        f.unlink(missing_ok=True)
    print(says(time.time()) or "robot programs: none of them calculates while bots train here")
    return 0
