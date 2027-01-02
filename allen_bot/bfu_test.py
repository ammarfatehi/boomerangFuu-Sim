"""`bfu test` and `bfu run`: tests and measuring scripts on the laptop, with the code as it stands in this folder (Speed 11).

Five sessions tested on this PC at once, next to two trainings: a test file took 3 to 10 times as long there, and the trainings lost a third of their time to it. The laptop's trainings go first on its
fast cores (cores.py), so there a test disturbs nobody. When the laptop does not answer the PC does it. There all of it stays on 4 of the 16 threads
while a training runs, and has the whole machine otherwise (ASIDE, Speed 28).

What the folder holds is put together as a commit that no branch knows (nothing has to be committed, nothing here changes), and goes to ~/src/bfu-test-NAME through the same sync as a training folder."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PARTS = ("allen_bot", "bfu_sim", "sim_core", "data", "tournament", "training", "pyproject.toml")
HERE_ONLY = {"test_bfu": "asks this folder's git", "test_bfu_test": "this PC's half"}  # these run on this PC
PROCS = {"laptop": 8, "pc": 3}
TIP = "origin/policy/allen/rl"

LEASH = r'''
import os, signal, sys, threading
if os.getpid() != os.getpgid(0): os.setpgid(0, 0)
def _leash():  # the other end keeps this open as long as it lives: with it all ends that was started here
    while os.read(0, 1): pass
    os.killpg(0, signal.SIGKILL)
threading.Thread(target=_leash, daemon=True).start()
'''

ASIDE = r'''
import glob, time
def _trains(proc="/proc"):  # a training that is at work; a halted one (kill -STOP) takes nothing
    for d in glob.glob(proc + "/[0-9]*"):
        try:
            a = open(d + "/cmdline", "rb").read().split(b"\0")
            if b"allen_bot.train_ppo" in a[:6] and b"python" in a[0] and open(d + "/stat").read().rsplit(")", 1)[1].split()[0] != "T": return True
        except (OSError, IndexError): pass
    return False
def _tie(cpus, proc="/proc"):  # every thread of all that was started here; what starts later takes it over from them
    for d in glob.glob(proc + "/[0-9]*"):
        try:
            if os.getpgid(int(d.rsplit("/", 1)[1])) != os.getpgid(0): continue
            for t in os.listdir(d + "/task"): os.sched_setaffinity(int(t), cpus)
        except (OSError, ValueError): pass
def _aside():
    was = None
    while True:
        now = _trains()
        if now or now != was: _tie(range(4) if now else range(os.cpu_count()))
        was = now; yield
_round = _aside(); next(_round)
threading.Thread(target=lambda: [time.sleep(5) for _ in _round], daemon=True).start()
'''

PLAN = r'''
def parts(f, each, took, expr, most=8):
    """Speed 34: a file in parts that take equally long -> [(seconds, part, parts)], {test: its part}. each: seconds of the tests of this file, as far as known; took: of the whole file.
    The longest first, always to the part that has the least. It used to be every n-th test, so two long ones could meet in one part and a run waited for that one. A test that is not in the plan is
    dealt out by its place in the file (conftest.py), so each is played once, whatever is known"""
    if "::" in f: return [(took, 0, 1)], {}
    if expr:
        try:
            from _pytest.mark.expression import Expression
            x = Expression.compile(expr); each = {t: s for t, s in each.items() if x.evaluate(lambda w, **_: w.lower() in (f + ".py::" + t).lower())}; took = sum(each.values()) or took
        except Exception: return [(took, 0, 1)], {}
    if not each: n = 1 if expr else min(most, max(1, round(took / 25))); return [(took / n, i, n) for i in range(n)], {}
    whole = sum(each.values()); n = min(most, len(each), -int(-whole // max(whole / most, max(each.values()), 15))); load, plan = [0.] * n, {}
    for t, s in sorted(each.items(), key=lambda q: (-q[1], q[0])):
        i = load.index(min(load)); load[i] += s; plan[t] = i
    return [(s, i, n) for i, s in enumerate(load)], plan
def times(o, old):
    """What pytest says each test took, with what it had to set up -> {file: {test: seconds}}. Kept as it was if about the same, so that the parts stay the same from run to run"""
    import re
    new = {}
    for s, f, t in re.findall(r"^([\d.]+)s (?:call|setup|teardown) +\S*?(test_\w+)\.py::(.+?) *$", o, re.M): new.setdefault(f, {}); new[f][t] = new[f].get(t, 0) + float(s)
    return {f: {t: old.get(f, {}).get(t, 0) if .6 < (old.get(f, {}).get(t, 0) or 1e9) / max(s, .01) < 1.6 else round(s, 2) for t, s in x.items()} for f, x in new.items()}
def left_out(o):
    """The tests pytest (-rs) skipped because this machine has no NVIDIA card -> {file: how many}. Whoever tests on the laptop has to know of them"""
    import re
    out = {}
    for n, f, why in re.findall(r"^SKIPPED \[(\d+)\] \S*?(test_\w+)\.py:\d+: (.*)", o, re.M):
        if re.search("CUDA|NVIDIA", why): out[f] = out.get(f, 0) + int(n)
    return out
'''

RUNNER = PLAN + r'''
import json, os, re, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
files, expr, procs, full = json.loads(ARGS)
book, ebook = Path.home() / ".bfu_test_times.json", Path.home() / ".bfu_test_each.json"
def read(p):
    try: return json.loads(p.read_text())
    except (OSError, ValueError): return {}
took, each = read(book), read(ebook)
share = Path(tempfile.mkdtemp(prefix="bfu_share_"))  # what the parts of a file work out for each other (testshare.py), and who plays what
card = {}  # tests left out because they need the PC's card
t0, lock, bad, slow, count = time.time(), threading.Lock(), [], [], {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
jobs = []
for f in files:
    p, plan = parts(f, each.get(f, {}), took.get(f, 20), expr)
    (share / f"{f.replace('/', '_')}.plan").write_text(json.dumps(plan)); jobs += [(s, f, i, n) for s, i, n in p]
jobs.sort(reverse=True)
spent, single = {}, {}
SEATS, turn, held, left = Path.home() / ".bfu_test_seats", threading.Lock(), [0], [len(jobs)]  # seats this run has, jobs of it that have none yet
def room(files, procs):
    """On the PC: how many parts at once fit into WSL's memory, and how many GB to ask for. A part that plays on the card has 1.4 GB: three of them beside two trainings filled
    memory and swap on 2027-01-01, WSL took no more connections and the trainings fell to a quarter of their speed"""
    try: free = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1)) / 1e6
    except (OSError, AttributeError): return procs, 2.5
    big = sum("cuda" in (Path("allen_bot") / f"{f.split('::')[0].split('/')[-1].removesuffix('.py')}.py").read_text(errors="ignore") for f in files if "::" not in f) or any("::" in f for f in files)
    if not big: return procs, 2.5
    n = max(1, min(procs, int((free - 1.5) / 1.5)))
    return n, 1.5 * n
def flag(h):
    import fcntl
    try: fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB); return True
    except OSError: return False
def others():
    """How many other runs wait for a seat. Each says so in a file that it keeps locked as long as it lives"""
    n = 0
    for f in SEATS.glob("want-*"):
        if f.name == mine.name: continue
        try:
            with open(f, "r+") as h:
                if flag(h): f.unlink()  # nobody has it any more
                else: n += (h.read().strip() or "0") != "0"
        except OSError: pass
    return n
def say():
    want.seek(0); want.truncate(); want.write(str(max(0, left[0]))); want.flush()
def seat():
    """One of the places that all `bfu test` of this machine share, in equal parts: a run of all tests took every seat that came free, and one of five files waited ten minutes (Speed 13)"""
    while True:
        with turn:
            n = others()
            if held[0] < -(-procs // (1 + n)):
                for k in range(procs):
                    h = open(SEATS / str(k), "w")
                    if flag(h):
                        held[0] += 1; left[0] -= 1; say()
                        return h
                    h.close()
        time.sleep(0.2)
def one(j):
    h = seat()
    try: return play(j)
    finally:
        with turn: h.close(); held[0] -= 1
SEATS.mkdir(exist_ok=True); mine = SEATS / f"want-{os.getpid()}"
while True:
    want = open(mine, "w")
    if flag(want) and mine.exists(): break  # else another run took it for a dead one's in between
    want.close()
say()
def play(j):
    _, f, i, n = j
    t = time.time()
    env = dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", BFU_PART=f"{i}/{n}", BFU_PLAN=str(share / f"{f.replace('/', '_')}.plan"), BFU_SHARE=str(share))
    cmd = [sys.executable, "-W", "ignore", "-m", "pytest", "-p", "no:cacheprovider", "--durations=0", "--tb=short", "-rs", f if "::" in f else f"allen_bot/{f}.py", *(["-k", expr] if expr else [])]
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900); o, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        o, rc = (e.stdout or b"").decode(errors="replace") + f"\nERROR allen_bot/{f}.py - no end after 15 minutes", 1
    with lock:
        spent[f] = spent.get(f, 0) + time.time() - t
        said = re.findall(r"(\d+) (passed|failed|skipped|error)", next((x for x in reversed(o.splitlines()) if re.search(r"\d+ (passed|failed|skipped|error|deselected).* in [\d.]+", x)), ""))
        for k, w in said: count[w] += int(k)
        for s, w in re.findall(r"([\d.]+)s (?:call|setup)\s+\S*?(test_\w+\.py::\S+)", o): slow.append((float(s), w))
        for g, x in times(o, each).items(): single.setdefault(g, {}).update(x)
        for g, k in left_out(o).items(): card[g] = card.get(g, 0) + k
        o = re.sub(r"(?m)^SKIPPED \[\d+\] .*\n|^[\d.]+s (?:call|setup|teardown) .*\n|^\(\d+ durations < .*\n|^=+ slowest durations =+\n", "", o)
        if rc not in (0, 5) and not (rc == 4 and "::" in f):  # 4: the older code has no such test
            names = re.findall(r"^(?:FAILED|ERROR) (\S+)", o, re.M) or [f"allen_bot/{f}.py"]
            bad.extend(names)
            print(f"{time.time() - t0:4.0f} s  FAILED {', '.join(names)}\n" + "\n".join("        " + x for x in o.strip().splitlines()[-(400 if full else 45):]), flush=True)
if sys.platform == "linux" and (Path.home() / ".bfu_queue").is_dir() and os.environ.get("ALLEN_QUEUE") != "off":  # Speed 14: on the PC one place in the line for all of them (conftest.py)
    from allen_bot import trainq
    procs, gb = room(files, procs)
    try: trainq.take("check", "tests", os.getpid(), total=1, gb=gb)
    except TypeError: pass  # code from before
    os.environ["BFU_TESTS_IN_LINE"] = "1"
procs = min(procs, room(files, procs)[0]) if "BFU_TESTS_IN_LINE" in os.environ else procs  # while it waited a training may have begun
with ThreadPoolExecutor(procs) as P: list(P.map(one, jobs))
if not expr and not any("::" in f for f in files):
    now = read(book)
    tmp = book.with_suffix(f".{os.getpid()}"); tmp.write_text(json.dumps({**now, **{k: round(v, 1) for k, v in spent.items()}})); tmp.replace(book)
if single:
    now = read(ebook)
    for g, x in single.items(): now[g] = {**(now.get(g, {}) if expr or any("::" in f for f in files) else {}), **x}  # a whole file: tests that are gone go
    tmp = ebook.with_suffix(f".{os.getpid()}"); tmp.write_text(json.dumps(now)); tmp.replace(ebook)
mine.unlink(missing_ok=True); shutil.rmtree(share, ignore_errors=True)
print("RESULT " + json.dumps(dict(bad=bad, count=count, card=card, slow=sorted(slow, reverse=True)[:5], wall=round(time.time() - t0), work=round(sum(spent.values())))))
'''


def snapshot(B) -> str:
    """-> a commit of what lies in this folder now. The real index is not touched."""
    from bfu_speedup import git
    with tempfile.TemporaryDirectory() as d:
        index = str(Path(d) / "index")
        git(B.ROOT, "read-tree", "HEAD", index=index)
        git(B.ROOT, "-c", "core.autocrlf=input", "-c", "core.safecrlf=false", "add", "-A", "--", *(x for x in PARTS if (B.ROOT / x).exists()), index=index)
        tree = git(B.ROOT, "write-tree", index=index).decode().strip()
    if tree == git(B.ROOT, "rev-parse", "HEAD^{tree}").decode().strip():
        return git(B.ROOT, "rev-parse", "HEAD").decode().strip()
    return git(B.ROOT, "commit-tree", tree, "-p", "HEAD", "-m", "what lies in the folder, for a test").decode().strip()


def changed(B, commit: str) -> list[str]:
    """Files under allen_bot, sim_core that differ from what policy/allen/rl had when this work began"""
    base = B.git("merge-base", "HEAD", TIP)
    return [f for f in B.git("diff", "--name-only", "--diff-filter=d", base, commit, "--", "allen_bot", "sim_core", "bfu_sim").splitlines() if f.endswith((".py", ".rs", ".sh"))]


def tests_of(B, names: list[str]) -> list[str]:
    """Test files for names of tests, of modules or of files: a module stands for its own test and all that import it"""
    have = {f.stem: f.read_text(encoding="utf-8", errors="replace") for f in sorted((B.ROOT / "allen_bot").glob("test_*.py"))}
    out: set[str] = set()
    for n in names:
        f = Path(n.replace("\\", "/"))
        m = f.name.removesuffix(f.suffix) if f.suffix in (".py", ".rs", ".sh") else f.name
        if m in have:
            out.add(m)
        elif f.suffix == ".rs" or n.startswith("bfu_sim"):  # the compiled half: all that compare it with numpy
            out |= {t for t in have if t.startswith(("test_fast", "test_rust")) or m in have[t]}
        else:
            hit = {t for t, s in have.items() if t == f"test_{m}" or re.search(rf"from allen_bot\.{m} import|import allen_bot\.{m}\b|from allen_bot import [^\n]*\b{m}\b|^import {m}\b", s, re.M)}
            if not hit:
                raise B.Bad(f"no test of that name, and none that uses it: {n}")
            out |= hit
    return sorted(out)


def python(B) -> str:
    """One with pytest: `bfu` itself needs nothing installed"""
    import importlib.util
    if importlib.util.find_spec("pytest"):
        return sys.executable
    f = (B.ROOT / B.git("rev-parse", "--git-common-dir")).resolve().parent / ".venv/Scripts/python.exe"
    if not f.exists():
        raise B.Bad(f"no pytest here, and no {f}")
    return str(f)


def awake(B) -> bool:
    try:
        return B.on("laptop", "true", t=15).returncode == 0
    except B.Bad:
        return False


def folder(B, base: bool = False) -> str:
    """One per checkout, so that two sessions never share one"""
    import hashlib
    return "bfu-test-base" if base else "bfu-test-" + re.sub(r"\W+", "", B.ROOT.name)[:18] + hashlib.sha1(str(B.ROOT).lower().encode()).hexdigest()[:4]


_held = []


def alone(d: str) -> str:
    """The first of d, d-2, d-3 ... that no other `bfu test` of this PC uses now; ours until this program ends. A second one would change the code under the feet of the first."""
    for n in range(1, 9):
        f = open(Path(tempfile.gettempdir()) / f"{d}-{n}.lock", "a+b")
        try:
            if sys.platform == "win32":
                import msvcrt
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            continue
        _held.append(f)
        return d if n == 1 else f"{d}-{n}"
    raise RuntimeError(f"eight tests run in {d} already")


def bring(B, m: str, commit: str, d: str) -> None:
    """The code to the machine, unless it is there already"""
    was = B.text(B.on(m, f"grep -q '+' ~/src/{d}/allen_bot/COMMIT 2>/dev/null || cat ~/src/{d}/.whole 2>/dev/null; true")).strip()  # +: a speedup was put on top, so it is not that commit
    if was == commit:
        return
    if was and quick(B, m, was, commit, d):
        return
    B.on(m, f"rm -f ~/src/{d}/.whole")
    r = subprocess.run([B.bash(), "allen_bot/macsync.sh", d] if m == "laptop" else [B.bash(), "allen_bot/pcsync.sh", d, "sim"], cwd=B.ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "SAME_FOLDER": "1", "AT": commit, "NOTE": "0"})
    o = (r.stdout + r.stderr).replace("\0", "")
    if r.returncode or not B.fit(o):
        raise B.Bad(f"the code does not run on the {m}: {o.strip()[-900:]}")
    B.on(m, f"echo {commit} > ~/src/{d}/.whole")


def quick(B, m: str, was: str, commit: str, d: str) -> bool:
    """Only the files that differ from what is there. Not when the simulator, the data or MickBot (the sync has a version of its own) changed, or this git does not know what is there."""
    from bfu_speedup import git
    try:
        new = git(B.ROOT, "diff", "--name-only", "--no-renames", "--diff-filter=d", was, commit).decode().split()
        gone = git(B.ROOT, "diff", "--name-only", "--no-renames", "--diff-filter=D", was, commit).decode().split()
    except ValueError:
        return False
    ours = [f for f in new + gone if f.startswith(PARTS)]
    if any(not f.startswith("allen_bot/") or f == "allen_bot/mickbot.py" or not re.fullmatch(r"[\w./-]+", f) for f in ours):
        return False
    send = [f for f in new if f in ours]
    tar = b""
    if send:
        import io
        import tarfile
        src, out = tarfile.open(fileobj=io.BytesIO(git(B.ROOT, "archive", commit, *send))), io.BytesIO()
        with tarfile.open(fileobj=out, mode="w") as t:
            for x in src:
                if x.isfile():
                    b = src.extractfile(x).read()
                    if x.name.endswith((".py", ".sh")):
                        b = b.replace(b"\r\n", b"\n")
                    x.size = len(b); t.addfile(x, io.BytesIO(b))
        tar = out.getvalue()
    drop = "".join(f" && mv {f} .gone-{Path(f).name}" for f in gone if f in ours)
    r = B.on(m, f"cd ~/src/{d} && mv .whole .was && {'tar -xf -' if tar else 'true'}{drop} && echo {commit} > .whole", tar, t=90)
    return r.returncode == 0


def stream(B, m: str, d: str, code: str) -> tuple[int, str]:
    """python there with `code`, its words shown as they come -> (exit, the RESULT line)"""
    import shlex
    B.let_lie(m)
    head = ["wsl.exe", "--"] if m == "pc" else ["ssh", "-o", "ConnectTimeout=12", "-o", "BatchMode=yes", "laptop"]
    sh = f"cd ~/src/{d} && export PATH={B.VENV[m]}/bin:$PATH PYTHONPATH=. OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 && exec python -W ignore -u .job.py\n"
    B.put(m, f"~/src/{d}/.job.py", (LEASH + (ASIDE if m == "pc" else "") + code).encode())
    p = subprocess.Popen([*head, "bash", "-s"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    p.stdin.write(sh.encode()); p.stdin.flush()  # and stays open: LEASH
    last = ""
    for raw in p.stdout:
        x = raw.replace(b"\0", b"").decode(errors="replace").rstrip("\r\n")
        if x.startswith("RESULT "):
            last = x[7:]
        else:
            print(x, flush=True)
    p.stdin.close()
    return p.wait(), last


def play(B, m: str, d: str, files: list[str], expr: str, full: bool, procs: int = 0) -> dict:
    import json
    rc, last = stream(B, m, d, f"ARGS = {json.dumps([files, expr, procs or PROCS[m], full])!r}\n" + RUNNER)
    if not last:
        raise B.Bad(f"the tests ended without a result (exit {rc})")
    return json.loads(last)


def main(a, B) -> int:
    t0 = time.time()
    say = lambda s: print(f"{time.time() - t0:4.0f} s  {s}", flush=True)
    commit = snapshot(B)
    if a.do == "run" and a.args[-2:-1] == ["--on"] and a.args[-1] in PROCS:  # behind the script's own words argparse leaves it to the script
        a.on, a.args = a.args[-1], a.args[:-2]
    m = a.on or ("laptop" if awake(B) else "pc")
    d = alone(folder(B))
    if a.do == "run":
        f = Path(a.script)
        if not f.exists():
            raise B.Bad(f"no such file: {f}")
        bring(B, m, commit, d)
        say(f"{f.name} on the {m}, in ~/src/{d}")
        code = f"import sys; sys.argv = {[f.name, *a.args]!r}; sys.path.insert(0, '.')\n__file__ = '.job.py'\nexec(compile({f.read_text(encoding='utf-8')!r}, {f.name!r}, 'exec'))\n"
        if "multiprocessing" in f.read_text(encoding="utf-8"):  # its workers import the main file again: it has to be the script itself
            B.put(m, f"~/src/{d}/{f.stem}_job.py", f.read_bytes())
            code = f"import subprocess, sys; sys.exit(subprocess.run([sys.executable, '-W', 'ignore', '-u', {f.stem + '_job.py'!r}, *{list(a.args)!r}]).returncode)\n"
        return stream(B, m, d, code)[0]
    names = a.names or ([] if a.all else changed(B, commit))
    if not names and not a.all:
        say(f"nothing differs from {TIP}: name the tests, or --all")
        return 0
    files = sorted(f.stem for f in (B.ROOT / "allen_bot").glob("test_*.py")) if a.all else tests_of(B, names)
    here = [f for f in files if f in HERE_ONLY]
    there = [f for f in files if f not in HERE_ONLY]
    ok = True
    if here:
        r = subprocess.run([python(B), "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", *(f"allen_bot/{f}.py" for f in here), *(["-k", a.k] if a.k else [])], cwd=B.ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "ALLEN_TEST_HERE": "1"})
        ok = r.returncode in (0, 5)
        say(f"{', '.join(here)} on this PC: " + ("passed" if ok else "FAILED\n" + r.stdout[-3500:]))
    if there:
        bring(B, m, commit, d)
        say(f"{len(there)} test files on the {m}: {', '.join(x.removeprefix('test_') for x in there)}")
        r = play(B, m, d, there, a.k or "", a.full)
        c = r["count"]
        say(f"{c['passed']} passed" + (f", {c['skipped']} skipped" if c["skipped"] else "") + (f", {len(r['bad'])} FAILED" if r["bad"] else "") + f"; {r['wall']} s for {r['work']} s of tests"
            + (f"; slowest {r['slow'][0][1]} {r['slow'][0][0]:.0f} s" if r["slow"] and r["slow"][0][0] > 20 else ""))
        if r.get("card"):
            say(f"{sum(r['card'].values())} of the skipped need the PC's card and were NOT tested:  bfu test {' '.join(x.removeprefix('test_') for x in sorted(r['card']))} --on pc")
        if r["bad"]:  # is that this change, or was it so before?
            base, db = B.git("merge-base", "HEAD", TIP), alone(folder(B, base=True))
            bring(B, m, base, db)
            old = {x if "::" in x else x.split("/")[-1].removesuffix(".py") for x in r["bad"]
                   if subprocess.run(["git", "cat-file", "-e", f"{base}:{x.partition('::')[0]}"], cwd=B.ROOT, capture_output=True).returncode == 0}
            import contextlib
            import io
            before: set[str] = set()
            if old:
                with contextlib.redirect_stdout(io.StringIO()):
                    before = set(play(B, m, db, sorted(old), a.k or "", False)["bad"])
            new = [x for x in r["bad"] if x not in before]
            for x in r["bad"]:
                say(f"{'YOUR CHANGE' if x in new else 'failed before it too'}: {x}")
            ok = ok and not new
    say("ALL GOOD" if ok else "NOT GOOD")
    return 0 if ok else 1
