"""Robot programs on 4 threads while bots train here (D310): the right ones, only then, and they get their threads back. No real program is touched: a made-up psutil"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace as N

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bfu_jobs as A  # noqa: E402
import bfu_limit as L  # noqa: E402

NOW, ROBOT, OURS = 1_800_000_000.0, "478a0207-robot", "4153b819-ours"


class Gone(Exception):
    pass


class Prog:
    host = "local_robot"

    def __init__(self, ps, pid, name="python.exe", session=ROBOT, busy=3.0, born=NOW - 10, cpus=range(16), kids=()):
        self.ps, self.pid, self.info, self.session, self.busy, self.born = ps, pid, dict(pid=pid, name=name, create_time=born), session, busy, born
        self.cpus, self.kids, self.asked = list(cpus), list(kids), 0
        ps.all[pid] = self

    def create_time(self): return self.born
    def cpu_times(self): return (self.busy * (self.ps.now - self.born), 0.0, 0.0, 0.0)
    def children(self, recursive): return self.kids

    def environ(self):
        self.asked += 1
        if self.session is None: raise Gone()  # one of the system: Windows does not say
        return {"CLAUDE_CODE_SESSION_ID": self.session, "CLAUDE_CODE_HOST_SESSION_ID": self.host} if self.session else {}

    def cpu_affinity(self, to=None):
        if to is None: return list(self.cpus)
        self.cpus = list(to)


class PS:
    Error = Gone

    def __init__(self): self.all, self.now, self.n = {}, NOW, 16
    def cpu_count(self): return self.n
    def process_iter(self, what): return list(self.all.values())

    def Process(self, pid):
        if pid not in self.all: raise Gone()
        return self.all[pid]


@pytest.fixture
def ps(tmp_path, monkeypatch):
    monkeypatch.setenv("BFU_RUNS", str(tmp_path)); monkeypatch.setattr(L, "PROJECTS_AT", tmp_path / "projects")
    for d, s in (("C--Users-Allen-src-humanoid--claude-worktrees-x", ROBOT), ("C--Users-Allen-src-bfu-bots", OURS)):
        (tmp_path / "projects" / d).mkdir(parents=True); (tmp_path / "projects" / d / f"{s}.jsonl").write_text("")
    return PS()


def board(state="trains", at=NOW, **k):
    A.save(A.home() / "state.json", dict(at=at, machines=dict(pc=dict(runs=[dict(name="L300_12", state=state, **k)]), laptop=dict(runs=[dict(name="Z", state="trains")]))))


def test_only_heavy_programs_of_a_robot_session(ps):
    board()
    heavy, light, ours, allens, window = Prog(ps, 1, "bambu-studio.exe"), Prog(ps, 2, busy=.3), Prog(ps, 3, session=OURS), Prog(ps, 4, session=""), Prog(ps, 5, "bambu-studio.exe", "", busy=2)
    chrome, system, odd, baby = Prog(ps, 6, "chrome.exe"), Prog(ps, 7, session=None), Prog(ps, 8, session="../../*"), Prog(ps, 9, born=NOW - .1)
    L.Limit(ps).step(NOW)
    assert heavy.cpus == [12, 13, 14, 15]
    assert all(len(p.cpus) == 16 for p in (light, ours, allens, window, chrome, system, odd, baby)) and light.asked == chrome.asked == 0


def test_a_session_that_only_lives_in_the_robot_folder(ps):
    board(); p = Prog(ps, 1); p.host = L.NOT_ROBOT[0]; L.Limit(ps).step(NOW); assert len(p.cpus) == 16


def test_what_it_does_now_counts_not_its_whole_life(ps):
    board(); p = Prog(ps, 1, busy=.1, born=NOW - 1000); it = L.Limit(ps); it.step(NOW); assert len(p.cpus) == 16
    p.cpu_times = lambda: (100.0 + 2 * 3, 0.0); ps.now = NOW + 3; it.step(NOW + 3); assert len(p.cpus) == 4


def test_they_get_their_threads_back(ps):
    board(); p, few = Prog(ps, 1), Prog(ps, 2, cpus=range(8)); it = L.Limit(ps); it.step(NOW); assert len(p.cpus) == len(few.cpus) == 4 and "2 of them on 4" in L.says(NOW)
    child = Prog(ps, 3, busy=.1, cpus=p.cpus); p.kids.append(child)  # what it starts begins with its few threads
    board("waits"); it.step(NOW + 3); assert len(p.cpus) == len(child.cpus) == 16 and few.cpus == list(range(8)) and L.says(NOW) == "" and not it.held
    board(halted=True); it.step(NOW + 6); assert len(p.cpus) == 16  # every training is halted: nobody to make room for


def test_a_new_process_of_the_board_knows_them(ps):
    board(); p, child = Prog(ps, 1), Prog(ps, 2, cpus=range(12, 16)); L.Limit(ps).step(NOW); assert len(p.cpus) == 4
    board("waits"); L.Limit(ps).step(NOW + 3); assert len(p.cpus) == len(child.cpus) == 16


def test_another_program_with_its_number_is_left_alone(ps):
    board(); Prog(ps, 1); it = L.Limit(ps); it.step(NOW)
    new = Prog(ps, 1, "notepad.exe", born=NOW + 1, cpus=range(3)); board("waits"); it.step(NOW + 3); assert new.cpus == [0, 1, 2]


def test_no_word_from_the_pc(ps):
    board(); p = Prog(ps, 1); it = L.Limit(ps); it.step(NOW)
    A.save(A.home() / "state.json", dict(at=NOW + 60, machines=dict(pc="no answer"))); it.step(NOW + 60); assert len(p.cpus) == 4  # one lost connection is no end of a training
    it.step(NOW + 60 + L.OLD + 1); assert len(p.cpus) == 16
    board(at=NOW); it.step(NOW + L.OLD + 1); assert len(p.cpus) == 16  # the board itself stands still


def test_switch(ps, monkeypatch, capsys):
    board(); p = Prog(ps, 1); it = L.Limit(ps); it.step(NOW); assert len(p.cpus) == 4
    real = L.Limit; monkeypatch.setattr(L, "Limit", lambda: real(ps))
    L.limit(N(what="off"), None); assert len(p.cpus) == 16 and "switched off" in capsys.readouterr().out
    it.step(NOW + 3); assert len(p.cpus) == 16
    L.limit(N(what="on"), None); real(ps).step(NOW + 6); assert len(p.cpus) == 4


def test_a_small_machine_is_left_alone(ps):
    board(); ps.n = 8; p = Prog(ps, 1); L.Limit(ps).step(NOW); assert len(p.cpus) == 16


def test_one_bad_look_does_not_end_it(ps, monkeypatch):
    import threading
    seen, stop = [], threading.Event()
    class Bad:
        def step(self, now): seen.append(now); (len(seen) > 1 and stop.set()); raise ValueError("x")
    monkeypatch.setattr(L, "Limit", Bad); monkeypatch.setattr(L, "EVERY", .01)
    t = L.start(stop); t.join(5); assert len(seen) == 2 and "ValueError" in A.load(A.home() / "limit_wrong.json")["wrong"]
