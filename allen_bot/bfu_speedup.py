"""`bfu speedup`: trainings that wait in line get the newest speedups too, and nothing else (Allen, 2026-12-30: "all of the bots that we're about to train ... all have this. This applies for any
optimization"). `bfu start` does it by itself before it brings newer code to a machine.

A run reads its code when it starts, so one that waits can still have it. Its folder keeps the version it was made with: a comparison must not get new recipes in the middle. So here that version is put
together again (the commit in COMMIT), only the commits marked as speedups are added, the result is built and tried in a folder of its own (~/src/bfu-speedup), and then the changed files are
swapped in one by one; a program that reads one right now keeps the old one. What already trains goes on as it is.

A speedup is ONE commit that leaves the results as they are, with a last line `Speedup: N`, and LEVEL = N in speedups.py."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

STAGE = "bfu-speedup"
SHARED = "origin/policy/allen/rl"
OWN = {"allen_bot/mickbot.py", "sim_core/src/allen_mick.rs", "allen_bot/COMMIT"}  # the sync scripts put these there in their own way
# the line of the machine: it stands alone and has no part in what a bot learns, so every waiting folder gets the newest one whole, also one that a speedup does not fit on (2026-12-31: Speed 14 let short
# checks pass long ones, and fitted on none of the three folders that waited)
QUEUE = "allen_bot/trainq.py"
QUEUE_WHOLE = 14  # speedups before this one brought their change to it as a patch
# what a training folder uses: not the notes, the tests and the half of bfu that runs on this PC, where two sessions' edits meet most often
PART = ("allen_bot", "sim_core", *(f":(exclude,glob)allen_bot/{x}" for x in ("*.md", "plans/**", "test_*.py", "trainq.py", "bfu.py", "bfu_move.py", "bfu_play.py", "bfu_speedup.py", "bfu_test.py", "bfu_limit.py")))
LOOK = r"""
cd ~/src/FOLDER 2>/dev/null || exit 0
echo "COMMIT $(cat allen_bot/COMMIT 2>/dev/null)"
find allen_bot sim_core -type f \( -name '*.py' -o -name '*.sh' -o -name '*.rs' -o -name '*.toml' \) -not -path '*/target/*' | LC_ALL=C sort | while read -r f; do echo "$(tr -d '\r' < "$f" | (sha1sum 2>/dev/null || shasum) | cut -c1-40) $f"; done
"""
SWAP = r"""
set -e; cd ~/src/FOLDER; S=~/src/STAGE
for f in "$S"/bfu_sim/_sim_core*.so; do cp "$f" bfu_sim/.next.$$; mv -f bfu_sim/.next.$$ "bfu_sim/$(basename "$f")"; done
while read -r f; do mkdir -p "$(dirname "$f")"; cp -p "$S/$f" "$f.next.$$"; mv -f "$f.next.$$" "$f"; done <<'FILES'
LIST
FILES
printf '%s' 'NAME' > allen_bot/COMMIT.next; mv -f allen_bot/COMMIT.next allen_bot/COMMIT
source VENV/bin/activate; PYTHONPATH=. python -W ignore -m allen_bot.speedups check && echo SWAPPED
"""


def git(root: Path, *a: str, data: bytes | None = None, index: str = "") -> bytes:
    r = subprocess.run(["git", "-c", "core.autocrlf=false", *a], cwd=root, input=data, capture_output=True, env={**os.environ, **({"GIT_INDEX_FILE": index} if index else {})})
    if r.returncode:
        e = r.stderr.decode(errors="replace").strip()
        if clash := sorted(set(re.findall(r"^U (\S+)$", e, re.M))):
            raise ValueError(f"its code is too old for it: {', '.join(clash)}")
        raise ValueError(e[-400:] or f"git {a[0]}: exit {r.returncode}")
    return r.stdout


def speedups(root: Path, tip: str = "HEAD") -> dict[int, str]:
    """number -> its commit"""
    out: dict[int, str] = {}
    for x in git(root, "log", "--format=%H%x01%(trailers:key=Speedup,valueonly)%x02", "--grep", "^Speedup: ", tip).decode(errors="replace").split("\x02"):
        c, _, n = x.strip().partition("\x01")
        if n.strip().isdigit():
            out.setdefault(int(n), c)
    return out


def newest_code(root: Path) -> str:
    """Where the speedups are taken from: this folder's code, or the shared branch if that has a newer one. 2027-01-02: started from a folder that was a day old, it said "all on the newest speedup" of two folders without Speed 47"""
    try:
        return SHARED if max(speedups(root, SHARED), default=0) > max(speedups(root), default=0) else "HEAD"
    except ValueError:  # no such branch here
        return "HEAD"


def level(root: Path, commit: str) -> int:
    try:
        return int(re.search(r"^LEVEL = (\d+)", git(root, "show", f"{commit}:allen_bot/speedups.py").decode(), re.M).group(1))
    except (ValueError, AttributeError):
        return 0


def with_speedups(root: Path, base: str, commits: list[str], part: tuple[str, ...] = PART) -> str:
    """-> a commit: `base` and only what these commits changed. ValueError: they do not fit on it."""
    if not commits:
        return git(root, "rev-parse", f"{base}^{{commit}}").decode().strip()
    with tempfile.TemporaryDirectory() as d:
        index = str(Path(d) / "index")
        git(root, "read-tree", base, index=index)
        for c in commits:
            patch = git(root, "diff", "--binary", "--full-index", f"{c}^", c, "--", *part)
            if patch.strip():
                git(root, "apply", "--cached", "--3way", "--whitespace=nowarn", data=patch, index=index)
        tree = git(root, "write-tree", index=index).decode().strip()
    return git(root, "commit-tree", tree, "-p", base, "-m", f"{base} with only the speedups {' '.join(c[:7] for c in commits)}").decode().strip()


def sums(root: Path, commit: str) -> dict[str, str]:
    """file -> the sum of its text, for what LOOK lists"""
    import io
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(git(root, "archive", commit, "allen_bot", "sim_core"))) as t:
        return {m.name: hashlib.sha1(t.extractfile(m).read().replace(b"\r", b"")).hexdigest() for m in t if m.isfile() and m.name.endswith((".py", ".sh", ".rs", ".toml"))}


def newer_queue(root: Path, base: str, there: dict[str, str], commits: list[str]) -> bytes | None:
    """This code's trainq.py for a folder made at `base` with the speedups `commits`, whose files are `there`. None: it has it, never had one, or is made of code that this one does not know, which may
    be newer. ValueError: somebody changed it by hand."""
    text = lambda c: git(root, "show", f"{c}:{QUEUE}").replace(b"\r", b"")
    total = lambda x: hashlib.sha1(x).hexdigest()
    x, has = text("HEAD"), there.get(QUEUE)
    if has in (None, total(x)) or subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], cwd=root, capture_output=True).returncode:
        return None
    ours = lambda: (total(text(c)) for c in git(root, "log", "--format=%H", "--diff-filter=AMRT", "HEAD", "--", QUEUE).decode().split())
    if has != total(text(with_speedups(root, base, commits, (QUEUE,)))) and has not in ours():
        raise ValueError(f"changed by hand, so it is left alone: {QUEUE}")
    return x


def waiting(r: dict) -> list[str]:
    """Folders in which a training will still start, from the report of a machine. Not those of `bfu test`, which stand in the line too: a test is of the code it was started with (2026-12-31)"""
    f = {x["folder"] for x in r["runs"] if x["state"] != "trains" and not x["folder"].startswith("bfu-test-")}
    return sorted(f | {f"bfu-{p['name']}" for p in r["plans"] if p["alive"]})


def bring(m: str, r: dict, B, say, only: str = "", check: bool = False) -> list[str]:
    """Every waiting folder of machine m to the newest speedup -> the ones where it did not work"""
    root, bad = B.ROOT, []
    known = speedups(root, newest_code(root))
    newest = max(known, default=0)
    for folder in waiting(r):
        if only and folder != only:
            continue
        got = B.text(B.on(m, LOOK.replace("FOLDER", folder), t=120)).strip().splitlines()
        name = got[0].removeprefix("COMMIT ").strip() if got else ""
        base, *has = name.split("+")
        try:
            has = [int(x) for x in has]
            if not re.fullmatch(r"[0-9a-f]{7,40}", base):
                raise ValueError("it does not say which commit it is")
            there = {f: s for s, _, f in (x.partition(" ") for x in got[1:])}
            if (x := newer_queue(root, base, there, [known[n] for n in has if n < QUEUE_WHOLE])) and not check:
                B.put(m, f"~/src/{folder}/{QUEUE}.next", x)
                B.on(m, f"cd ~/src/{folder} && mv -f {QUEUE}.next {QUEUE}", t=30)
            if x:
                say(f"{folder} on the {m}: " + ("would get" if check else "has") + " the newest rules of the line (trainq.py)")
            at = max([level(root, base), *has])
            need = [n for n in sorted(known) if n > at]
            if not need:
                continue
            old = with_speedups(root, base, [known[n] for n in has])
            want = sums(root, old)
            if odd := sorted(f for f in want.keys() - OWN - {QUEUE} if there.get(f) != want[f]):
                raise ValueError(f"changed by hand, so it is left alone: {', '.join(odd[:4])}" + (f" and {len(odd) - 4} more" if len(odd) > 4 else ""))
            new = with_speedups(root, old, [known[n] for n in need])
            files = [f for f in git(root, "diff", "--name-only", "--no-renames", "--diff-filter=d", old, new).decode().split() if f not in OWN]
            tag = "+".join([base, *map(str, has + need)])
            say(f"{folder} on the {m}: speedup {', '.join(map(str, need))} fits on its code of {name} ({len(files)} files)")
            if check:
                continue
            sync = subprocess.run([B.bash(), "allen_bot/pcsync.sh", STAGE, "sim"] if m == "pc" else [B.bash(), "allen_bot/macsync.sh", STAGE], cwd=root, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", env={**os.environ, "SAME_FOLDER": "1", "AT": new, "NOTE": "0"})
            o = (sync.stdout + sync.stderr).replace("\0", "")
            if sync.returncode or not B.fit(o):
                raise ValueError(f"it does not run there: {o.strip()[-400:]}")
            s = SWAP.replace("LIST", "\n".join(files)).replace("FOLDER", folder).replace("STAGE", STAGE).replace("NAME", tag).replace("VENV", B.VENV[m])
            x = B.on(m, s, t=180)
            if "SWAPPED" not in B.text(x):
                raise ValueError((B.text(x) + x.stderr.decode(errors="replace")).strip()[-400:])
            say(f"{folder} on the {m} has speedup {newest}: every run that starts there from now on")
        except ValueError as e:
            bad.append(folder)
            say(f"NOT in {folder} on the {m}: {e}")
    return bad


def main(a, B) -> int:
    import time
    t0, bad = time.time(), []
    say = lambda s: print(f"{time.time() - t0:4.0f} s  {s}", flush=True)
    try:
        B.git("fetch", "-q", "origin", "policy/allen/rl")
        if n := int(B.git("rev-list", "--count", "HEAD..origin/policy/allen/rl")):
            say(f"note: your code is {n} commits behind policy/allen/rl")
    except B.Bad:
        pass
    for m in ([a.on] if a.on else B.MACHINES):
        try:
            r = B.there(m, "report")
        except B.Bad as e:
            bad.append(m)
            say(str(e))
            continue
        if f := waiting(r):
            b = bring(m, r, B, say, a.folder, a.check)
            bad += b
            say(f"{m}: {len(f)} folders with trainings to come ({', '.join(f)})" + (f", {len(b)} without the newest speedup" if b else ", all on the newest speedup" if not a.check else ""))
        else:
            say(f"{m}: nothing waits")
        if not a.check:  # from now on nothing older starts there; it stays off while an older folder waits (speedups.note)
            o = B.text(B.on(m, f"cd ~/src/{STAGE} 2>/dev/null && source {B.VENV[m]}/bin/activate && PYTHONPATH=. python -W ignore -c 'from allen_bot import speedups as S; S.LEVEL = max(S.LEVEL, {level(B.ROOT, 'origin/policy/allen/rl')}); S.note()' | head -1", t=60)).strip()  # the newest level: where nothing waited, the folder there is still the old one
            if o:
                say(f"{m}: {o}")
    return min(len(bad), 1)
