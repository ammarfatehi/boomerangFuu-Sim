#!/usr/bin/env python3
"""Event-day setup: pull the release, load only each person's primary bot, check them, start Bot Match.

    python scripts/party_sync.py --list party.txt               # the whole flow; re-run any time
    python scripts/party_sync.py --list party.txt --extra juker # also offer registry bot `juker`

Everyone pushes bots to `entries/<yourname>/<botname>/` on this branch. Each bot folder is a normal
submission folder: a bot.json, or a single model / .py file (see docs/TOURNAMENT.md).

The list file has one primary bot per line, as a path under entries/ ("zed/v3", or "zed" when the
person's folder is itself the bot). Blank lines and lines starting with # are skipped.

Steps:
1. `git pull --ff-only` (unless --no-pull);
2. rebuild the sim extension if the release fingerprint does not match;
3. build viewer/dist if it is missing;
4. copy the listed bots into submissions/ (gitignored, local), replacing what the last run put there;
5. run scripts/check_bot.py on each, in parallel, and print a table;
6. write ~/.bfu/party_bots.json, holding only the --extra registry bots,
   and start playtest_server with BFU_BOTS pointing at it. Your normal ~/.bfu/bots.json is never touched.
   Bot Match then lists the built-ins, the --extra bots and the listed primaries, nothing else.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import webbrowser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = ROOT / "entries"
SUBS = ROOT / "submissions"
MARK = ".party_copy"  # marks submissions/ folders this script made
PY = sys.executable
PARTY_REG = Path.home() / ".bfu" / "party_bots.json"
MAIN_REG = Path(os.environ.get("BFU_BOTS") or Path.home() / ".bfu" / "bots.json")


def step(msg: str) -> None:
    print(f"\n== {msg}", flush=True)


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=False, **kw)


def pull() -> None:
    step("git pull")
    if run(["git", "status", "--porcelain", "--untracked-files=no"]).stdout.strip():
        sys.exit("release checkout has uncommitted changes to tracked files; commit or stash them first")
    r = run(["git", "pull", "--ff-only"])
    print((r.stdout + r.stderr).strip())
    if r.returncode:
        sys.exit("git pull failed")
    print(run(["git", "log", "--oneline", "-1"]).stdout.strip())


def ensure_sim() -> None:
    step("sim fingerprint")
    if run([PY, "-m", "tournament.release"]).returncode == 0:
        print("MATCH")
        return
    print("mismatch: rebuilding the sim extension (a few minutes)")
    maturin = shutil.which("maturin") or str(Path(PY).with_name("maturin"))
    with tempfile.TemporaryDirectory() as tmp:
        r = run([maturin, "build", "--release", "-q", "-o", tmp])
        if r.returncode:
            sys.exit(r.stdout + r.stderr)
        z = zipfile.ZipFile(glob.glob(tmp + "/*.whl")[0])
        for n in z.namelist():
            if n.startswith("bfu_sim/") and n.endswith((".pyd", ".so")):
                (ROOT / n).write_bytes(z.read(n))
    r = run([PY, "-m", "tournament.release"])
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr)
    if r.returncode:
        sys.exit("fingerprint still does not match after the rebuild: the sim on this branch is broken, stop here")


def ensure_viewer() -> None:
    if (ROOT / "viewer" / "dist" / "index.html").is_file():
        return
    step("building the viewer")
    npm = shutil.which("npm") or sys.exit("npm not found: install Node.js, or copy viewer/dist from another checkout")
    for args in (["ci"], ["run", "build"]):
        r = subprocess.run([npm, *args], cwd=ROOT / "viewer", text=True, capture_output=True, check=False)
        if r.returncode:
            sys.exit(r.stdout[-3000:] + r.stderr[-3000:])


def read_list(path: Path) -> list[str]:
    out = [ln.strip().strip("/\\") for ln in path.read_text(encoding="utf-8").splitlines()]
    return [ln.removeprefix("entries/") for ln in out if ln and not ln.startswith("#")]


def stage(primaries: list[str]) -> list[tuple[str, Path]]:
    step("staging primary bots into submissions/")
    SUBS.mkdir(exist_ok=True)
    for d in SUBS.iterdir():
        if (d / MARK).exists():
            shutil.rmtree(d)
    others = [d.name for d in SUBS.iterdir() if d.is_dir() and not d.name.startswith((".", "_"))]
    if others:
        print(f"  note: submissions/ also holds {others} (not made by this script); they will show up too")
    staged, missing = [], []
    for p in primaries:
        src = ENTRIES / p
        if not src.is_dir() and (SUBS / p).is_dir():  # bots pushed straight to submissions/<name>/: use in place
            staged.append((p, SUBS / p))
            print(f"  {p} (submissions/)")
            continue
        if not src.is_dir():
            missing.append(p)
            continue
        name = p.replace("/", "_").replace("\\", "_")
        dst = SUBS / name
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", ".git"))
        (dst / MARK).write_text(p, encoding="utf-8")
        staged.append((p, dst))
        print(f"  {p}")
    if missing:
        have = sorted(str(d.relative_to(ENTRIES)).replace("\\", "/") for d in ENTRIES.glob("*/*") if d.is_dir()) \
            if ENTRIES.is_dir() else []
        print(f"  MISSING (not pushed yet?): {missing}\n  entries/ has: {have}")
    sys.path.insert(0, str(ROOT))
    from tournament.submissions import find_submissions
    _, problems = find_submissions(SUBS)
    for pr in problems:
        print(f"  PROBLEM: {pr}")
    return staged


def check_one(item: tuple[str, Path]) -> tuple[str, bool, list[str]]:
    p, folder = item
    rep = folder / ".party_check.json"
    r = run([PY, "scripts/check_bot.py", str(folder), "--skip-sim-fingerprint", "--json", str(rep)], timeout=900)
    try:
        checks = json.loads(rep.read_text(encoding="utf-8"))["checks"]
        fails = [f"{c.get('check')}: {c.get('detail', '')}"[:160] for c in checks if not c["ok"]]
    except (OSError, ValueError, KeyError):
        fails = [(r.stdout + r.stderr).strip()[-300:] or "check_bot crashed"]
    return p, r.returncode == 0, fails


def check_all(staged: list[tuple[str, Path]]) -> None:
    step(f"check_bot on {len(staged)} bots")
    t = time.time()
    with cf.ThreadPoolExecutor(max_workers=max(1, min(len(staged), (os.cpu_count() or 4) // 2))) as ex:
        results = list(ex.map(check_one, staged))
    for p, ok, fails in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {p}")
        for f in fails:
            print(f"        {f}")
    bad = sum(not ok for _, ok, _ in results)
    print(f"  {len(results) - bad} pass, {bad} fail ({time.time() - t:.0f}s). Failing bots stay listed; "
          "they may crash or play badly. Ask the owner to fix and push, then re-run.")


def write_registry(extra: list[str]) -> None:
    bots = []
    if extra:
        main = json.loads(MAIN_REG.read_text(encoding="utf-8")).get("bots", []) if MAIN_REG.is_file() else []
        by = {str(b.get("id") or b["name"]).lower(): b for b in main}
        for e in extra:
            if e.lower() in by:
                bots.append(by[e.lower()])
            else:
                print(f"  --extra {e!r} is not in {MAIN_REG}")
    PARTY_REG.parent.mkdir(parents=True, exist_ok=True)
    PARTY_REG.write_text(json.dumps({"_doc": "written by scripts/party_sync.py; only for the party server",
                                     "bots": bots}, indent=2), encoding="utf-8")


def free_port(port: int) -> None:
    if os.name != "nt":
        subprocess.run(["fuser", "-k", f"{port}/tcp"], capture_output=True, check=False)
        return
    out = subprocess.run(["netstat", "-ano"], text=True, capture_output=True, check=False).stdout
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) >= 5 and parts[1].endswith(f":{port}") and parts[3] == "LISTENING":
            subprocess.run(["taskkill", "/F", "/PID", parts[4]], capture_output=True, check=False)


def serve(port: int, open_browser: bool) -> None:
    step(f"starting Bot Match on port {port}")
    free_port(port)
    time.sleep(0.5)
    env = {**os.environ, "BFU_BOTS": str(PARTY_REG)}
    log = open(ROOT / f"party_server_{port}.log", "w", encoding="utf-8")  # noqa: SIM115 - the server outlives us
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    subprocess.Popen([PY, "scripts/playtest_server.py", "--port", str(port)], cwd=ROOT, env=env,
                     stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    url = f"http://127.0.0.1:{port}/?mode=botmatch"
    import urllib.request
    for _ in range(60):
        try:
            names = [b["name"] for b in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/bots", timeout=2))["bots"]]
            print(f"  bots offered: {names}")
            break
        except OSError:
            time.sleep(0.5)
    else:
        sys.exit(f"server did not come up; see party_server_{port}.log")
    print(f"  {url}")
    if open_browser:
        webbrowser.open(url)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, type=Path, help="file of primary bots, one entries/ path per line")
    ap.add_argument("--extra", nargs="*", default=[], help="registry ids from ~/.bfu/bots.json to offer as well")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--no-pull", action="store_true")
    ap.add_argument("--no-check", action="store_true", help="skip check_bot (fast re-runs)")
    ap.add_argument("--no-open", action="store_true", help="don't open the browser")
    a = ap.parse_args()
    primaries = read_list(a.list)
    if not primaries:
        sys.exit(f"{a.list} lists no bots")
    if not a.no_pull:
        pull()
    ensure_sim()
    ensure_viewer()
    staged = stage(primaries)
    if staged and not a.no_check:
        check_all(staged)
    write_registry(a.extra)
    serve(a.port, not a.no_open)
    return 0


if __name__ == "__main__":
    sys.exit(main())
