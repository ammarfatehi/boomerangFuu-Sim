"""`bfu play NET`: Allen plays against a net a few minutes after asking for it (TOOLS.md). Two halves in this file:

  play()                       on the PC: finds the net, brings it and the bot's code to the machine with the game, halts the trainings there, opens Chrome
  add()                        the same for several bots and without the halt: into the list, no more (bfu add)
  python bfu_play.py seat J    on the machine with the game, in the game's folder: makes the bot out of net and code, tries it in real rounds, puts it at the top of the list of bots

The bot gets a package name of its own (alw_1_3f2a9c_bot): two bots whose package is called allen_bot load each other's code (2026-12-28)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

GAME = {"laptop": "~/src/bfu-play", "pc": "C:/Users/Allen/src/bfu-bots"}
URL = "http://localhost:8765/?mode=playtest"
FRIENDS = {"ammar": "donut", "chiraag": "avocado", "ian": "ice_cream"}  # the submitted bots, by folder, and the character each plays
WHERE = ("~/bfu-field", "C:/Users/Allen/src/bfu-release/submissions")  # their folders, on the laptop and the PC
SLOW = 8.0  # ms a decision takes at the median; the game gives 16.7 to both players and itself
LIST = r"""
for f in ~/src/*/nets/x/NAME.pt ~/src/*/nets/NAME.pt ~/src/*/nets/*/NAME.pt ~/src/*/runs/xs/NAME/final.pt; do [ -f "$f" ] && echo "$( (sha256sum "$f" 2>/dev/null || shasum -a 256 "$f") | cut -c1-12) $(stat -c %Y "$f" 2>/dev/null || stat -f %m "$f") $f"; done | sort -u
"""


def find(name: str, B) -> tuple[str, str]:
    """(machine, path) of the net called so. Averaged nets (nets/) come before the last one of a run (runs/)."""
    if m := B.NET.fullmatch(name):
        return m.group(1), m.group(2)
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise B.Bad(f"{name}: the name of a run (ALW_1), or a file with its machine in front (pc:~/src/bfu-res/nets/x/ALW_1.pt)")
    got, off = [], []
    for m in B.MACHINES:
        try:
            got += [(m, *x.split(" ", 2)) for x in B.text(B.on(m, LIST.replace("NAME", name))).splitlines() if x.count(" ") >= 2]
        except B.Bad as e:
            off.append(str(e))
    if not got:
        raise B.Bad(f"no net called {name} on the pc or the laptop" + (f" ({'; '.join(off)})" if off else ""))
    best = [x for x in got if "/nets/" in x[3]] or got
    if len({x[1] for x in best}) > 1:
        raise B.Bad(f"different nets are called {name}, say which one:\n" + "\n".join(f"  {m}:{f}   {time.strftime('%b %d %H:%M', time.localtime(int(t)))}" for m, _, t, f in sorted(best, key=lambda x: -int(x[2]))))
    return best[0][0], best[0][3]


def play(a, B) -> int:
    m, t0 = a.on, time.time()
    say = lambda s: print(f"{time.time() - t0:4.0f} s  {s}", flush=True)
    if a.done:
        n = B.there(m, "resume")
        print(f"the trainings on the {m} go on ({n} processes)" if n else f"nothing was halted for a game on the {m}")
        return 0
    if not a.net:
        raise B.Bad("which net? bfu play ALW_1")
    if dirty := B.git("status", "--porcelain", "-uno", "--", "allen_bot"):
        raise B.Bad(f"commit first, the bot gets the code of the last commit:\n{dirty}")
    src, path = find(a.net, B)
    label = a.name or (path.split("/")[-2] if path.endswith("/final.pt") else Path(path).stem)
    key = re.sub(r"^(?=\d)", "b_", re.sub(r"[^a-z0-9_]", "_", label.lower()))  # a package name can't begin with a digit
    data = B.fetch(src, path)
    say(f"{label}: {src}:{path}, {len(data) / 1e6:.1f} MB")
    halted = not (a.no_pause or a.no_register) and halt(m, B, say)  # first: beside two trainings the rest took 107 s, alone 28
    try:
        return sit(a, B, m, src, path, label, key, data, say)
    except BaseException:
        if halted:
            say(f"no game, so the trainings go on ({B.there(m, 'resume')} processes)")
        raise


PARTS = ("viewer", "scripts", "tournament", "training", "bfu_sim", "data")  # what the game on the laptop is made of, besides the two below
BY_HAND = ("sim_core", "game_assets")  # a new simulator has to be built there, the art is 100s of MB


def behind(B) -> tuple[str, str, list[str]]:
    """(commit of the laptop's game, one line about it, the changes of origin/main it lacks)"""
    try:
        B.git("fetch", "-q", "origin", "main")
    except B.Bad:
        pass  # no network: against what was fetched last
    try:
        has = B.text(B.on("laptop", f"cat {GAME['laptop']}/COMMIT 2>/dev/null", t=20)).strip()
    except B.Bad as e:
        return "", f"THE GAME: {e}", []
    if not re.fullmatch(r"[0-9a-f]{7,40}", has):
        return "", "THE GAME on the laptop does not say which version it is: bfu game", ["unknown"]
    lack = B.git("log", "--format=%h %s", f"{has}..origin/main", "--", *PARTS, *BY_HAND).splitlines()
    return has, f"THE GAME on the laptop is {has}, " + (f"{len(lack)} changes behind (bfu game): {lack[0][:80]}" if lack else "the newest"), lack


def game(a, B) -> int:
    has, say, lack = behind(B)
    print(say)
    for x in lack[1:]:
        print("   ", x[:100])
    if a.check or (has and not lack):
        return 0
    if has and (x := B.git("diff", "--name-only", f"{has}..origin/main", "--", *BY_HAND).splitlines()):
        raise B.Bad(f"not done, this part goes there by hand first ({' and '.join(sorted({p.split('/')[0] for p in x}))}, {len(x)} files). Then write the commit into {GAME['laptop']}/COMMIT")
    import io
    import tempfile
    new = B.git("rev-parse", "--short", "origin/main")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        with tarfile.open(fileobj=io.BytesIO(subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "origin/main", *PARTS], cwd=B.ROOT, capture_output=True, check=True).stdout)) as t:
            t.extractall(d, filter="data")
        mods = Path(GAME["pc"]) / "viewer/node_modules"
        r = subprocess.run(["node", str(mods / "vite/bin/vite.js"), "build", "--outDir", str(d / "dist"), "--emptyOutDir"], cwd=linked(d / "viewer", mods),
                           capture_output=True, timeout=200)
        unlink(d / "viewer")
        if r.returncode or not (d / "dist/index.html").exists():
            raise B.Bad("the viewer does not build: " + r.stderr.decode(errors="replace")[-400:])
        shutil.rmtree(d / "viewer")
        (d / "viewer").mkdir()
        shutil.move(str(d / "dist"), str(d / "viewer/dist"))
        (d / "COMMIT").write_text(new + "\n", encoding="utf-8", newline="\n")
        b = io.BytesIO()
        with tarfile.open(fileobj=b, mode="w:gz") as t:
            for p in sorted(d.iterdir()):
                t.add(p, p.name)
    B.put("laptop", "~/.bfu/seat/game.tgz", b.getvalue())
    print(B.text(B.on("laptop", f"""cd {GAME['laptop']} || exit 1
f=replays/played/history.jsonl; t() {{ stat -f %m $f; }}; a=$(t)
if lsof -nP -iTCP:8765 -sTCP:ESTABLISHED > /dev/null && [ $(( $(date +%s) - a )) -lt 180 ]; then for i in $(seq 1 75); do [ "$(t)" != "$a" ] && break; sleep 1; done; echo "waited $i s for the end of the round"; fi
rm -rf .before; mkdir -p .before; cp -R scripts viewer COMMIT .before/ 2>/dev/null
tar -xzf ~/.bfu/seat/game.tgz && rm ~/.bfu/seat/game.tgz
p=$(pgrep -f "playtest_server.py --port 8765"); [ -n "$p" ] && kill $p; for i in 1 2 3 4 5 6 7 8; do pgrep -f "playtest_server.py --port 8765" > /dev/null || break; sleep 1; done""", t=200)).strip())
    server("laptop", B, print)
    if behind(B)[2]:
        raise B.Bad("the laptop still has the old version")
    print(f"DONE: the game on the laptop is {new}. Load the page again")
    return 0


def linked(at: Path, mods: Path) -> str:
    """The viewer's source beside the packages of the main checkout (a junction: needs no rights and copies nothing)"""
    subprocess.run(["cmd", "/c", "mklink", "/J", str(at / "node_modules"), str(mods)], capture_output=True, check=True)
    return str(at)


def unlink(at: Path) -> None:
    if (at / "node_modules").exists():
        os.rmdir(at / "node_modules")  # the junction alone


def add(a, B) -> int:
    """Every bot on its own: one that does not work leaves the others in the list."""
    from argparse import Namespace
    m, bad = a.on, 0
    B.put(m, "~/.bfu/seat/bfu_play.py", Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    for bot in a.bots:
        name, _, net = bot.rpartition("=")
        try:
            if net.lower() in FRIENDS:
                py = f"source {B.VENV[m]}/bin/activate && PYTHONPATH=. OMP_NUM_THREADS=1 python" if m == "laptop" else None
                if py:
                    r = B.on(m, f"cd {GAME[m]} && {py} -W ignore ~/.bfu/seat/bfu_play.py friend {net.lower()}", t=400)
                else:
                    r = subprocess.run([f"{GAME[m]}/.venv/Scripts/python.exe", "-W", "ignore", str(Path.home() / ".bfu/seat/bfu_play.py"), "friend", net.lower()], cwd=GAME[m], capture_output=True, timeout=400, env={**os.environ, "PYTHONPATH": GAME[m]})
                try:
                    x = json.loads(B.text(r).strip().splitlines()[-1])
                except (ValueError, IndexError):
                    raise B.Bad((B.text(r) + r.stderr.decode(errors="replace")).strip()[-700:]) from None
                if x["problems"]:
                    raise B.Bad("; ".join(x["problems"]))
                print(f"ADDED \"{x['name']}\": won {x['won']} of {x['rounds']} rounds against a simple bot, {x['ms']} ms a decision", flush=True)
            else:
                bad += play(Namespace(net=net, name=name or None, on=m, character=a.character, no_open=True, no_pause=True, no_register=False, done=False), B)
        except (B.Bad, subprocess.TimeoutExpired) as e:
            bad += 1
            print(f"NOT ADDED {bot}: {e}", flush=True)
    server(m, B, lambda s: print(s, flush=True))
    if m == "laptop" and (old := behind(B))[2]:
        print(old[1])
    print("in the list now: " + ", ".join(b["name"] for b in json.loads(web(m, "api/bots", B)).get("bots", []) if b.get("source") != "built-in"))
    return min(bad, 1)


def sit(a, B, m: str, src: str, path: str, label: str, key: str, data: bytes, say) -> int:
    code = subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "--format=tar.gz", "HEAD", "allen_bot", "sim_core"], cwd=B.ROOT, capture_output=True, check=True).stdout
    job = dict(id=key, label=label, net=f"~/.bfu/seat/{key}.pt", code="~/.bfu/seat/code.tar", character=a.character, commit=B.git("rev-parse", "--short", "HEAD"), source=f"{src}:{path}", register=not a.no_register)
    me = Path(__file__).read_bytes()
    if m == "pc":
        d = Path.home() / ".bfu/seat"
        d.mkdir(parents=True, exist_ok=True)
        for n, b in ((f"{key}.pt", data), ("code.tar", code), ("bfu_play.py", me)):
            (d / n).write_bytes(b)
        r = subprocess.run([f"{GAME[m]}/.venv/Scripts/python.exe", "-W", "ignore", str(d / "bfu_play.py"), "seat", json.dumps(job)], cwd=GAME[m], capture_output=True, timeout=900, env={**os.environ, "PYTHONPATH": GAME[m], "OMP_NUM_THREADS": "1"})
    else:
        for n, b in ((f"{key}.pt", data), ("code.tar", code), ("bfu_play.py", me)):
            B.put(m, f"~/.bfu/seat/{n}", b)
        r = B.on(m, f"cd {GAME[m]} && source {B.VENV[m]}/bin/activate && PYTHONPATH=. OMP_NUM_THREADS=1 python -W ignore ~/.bfu/seat/bfu_play.py seat {B.shlex.quote(json.dumps(job))}", t=900)
    try:
        x = json.loads(B.text(r).strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise B.Bad(f"the bot does not play:\n{(B.text(r) + r.stderr.decode(errors='replace')).strip()[-700:]}") from None
    say(f"tried in {x['rounds']} rounds against a simple bot: won {x['won']}, {x['ms']} ms a decision (99 of 100 under {x['ms99']})")
    if x["problems"]:
        raise B.Bad("the bot plays wrongly, not put into the list: " + "; ".join(x["problems"]))
    if x["slow"]:
        say(f"SLOW: it runs on numpy, about ten times slower than it could: {x['slow']}")
    elif x["ms"] > SLOW:
        say("SLOW: the game may stutter with it")
    if not job["register"]:
        return 0
    say(f"in the list of bots as \"{x['name']}\", at the top")
    server(m, B, say)
    if x["name"] not in json.dumps(json.loads(web(m, "api/bots", B)), ensure_ascii=False):
        raise B.Bad("the game runs, but does not list the bot")
    if not a.no_open:
        if m == "laptop":
            B.on(m, f"open -a 'Google Chrome' '{URL}'")
        else:
            subprocess.run(["cmd", "/c", "start", "chrome", URL], check=False)
        say(f"Chrome is open on the {m}")
    if m == "laptop" and (old := behind(B))[2]:
        say(old[1])
    print(f"READY: {URL} on the {m}, opponent \"{x['name']}\"" + (" (choose it, should an older one be shown)" if x["others"] else "") + ("" if a.no_pause else ". The trainings go on 10 minutes after the game was last open, or with: bfu play --done" + (f" --on {m}" if m != "laptop" else "")))
    return 0


def web(m: str, what: str, B) -> str:
    if m == "laptop":
        return B.text(B.on(m, f"curl -s -m 5 http://localhost:8765/{what}")) or "{}"
    r = subprocess.run(["curl", "-s", "-m", "5", f"http://localhost:8765/{what}"], capture_output=True)
    return r.stdout.decode(errors="replace") or "{}"


def server(m: str, B, say) -> None:
    if "ok" in web(m, "health", B):
        return
    if m == "laptop":
        B.on(m, f"cd {GAME[m]} && source {B.VENV[m]}/bin/activate && export BFU_VISUALS=$PWD/art/game_assets/visuals && (nohup python scripts/playtest_server.py --port 8765 >> out.log 2>&1 < /dev/null &)")
    else:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        subprocess.Popen([f"{GAME[m]}/.venv/Scripts/python.exe", "scripts/playtest_server.py", "--port", "8765"], cwd=GAME[m], creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(20):
        time.sleep(1)
        if "ok" in web(m, "health", B):
            return say("started the game's server")
    raise B.Bad(f"the game's server does not start on the {m}")


def halt(m: str, B, say) -> bool:
    """The trainings of that machine stop while the game is open. What was halted before stays so."""
    for f in ("bfu_there.py", "trainq.py"):
        B.put(m, f"~/.bfu_runs/bin/{f}", (B.HERE / f).read_bytes().replace(b"\r\n", b"\n"))
    n = B.there(m, "pause")
    if not n:
        say("nothing trains there")
        return False
    say(f"halted the trainings ({n} processes)")
    # the game of the PC runs in Windows, where WSL cannot see who has it open: there the watch is kept by Windows
    if m == "laptop":
        B.on(m, f"cd ~ && (nohup {B.VENV[m]}/bin/python -I ~/.bfu_runs/bin/bfu_there.py resume 10 > ~/.bfu_runs/resume.log 2>&1 < /dev/null &)")
    else:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "watch"], creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


def watch(minutes: float = 10) -> int:
    """On Windows: lets the trainings in WSL go on once nobody has had the game open for that long"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bfu as B
    last = time.time()
    while time.time() - last < minutes * 60:
        time.sleep(15)
        o = subprocess.run(["netstat", "-n", "-p", "TCP"], capture_output=True, text=True).stdout + subprocess.run(["netstat", "-n", "-p", "TCPv6"], capture_output=True, text=True).stdout
        if re.search(r"^\s*TCP\s+\S+:8765\s+\S+\s+ESTABLISHED", o, re.M):
            last = time.time()
    print(B.there("pc", "resume"))
    return 0


# ------------------------------------------------------------------------------------------------- where the game runs
def library(src: Path, home: Path) -> Path:
    """Our Rust code (sim_core/) compiled for this machine, for the bot's own use (rustcore.py): the game's simulator is that of main and has none of it. Built once for every
    state of the code, one to three minutes; then it lies in ~/.bfu/lib."""
    files = sorted(p for p in src.rglob("*") if p.is_file() and "target" not in p.relative_to(src).parts)
    h = hashlib.sha256(sys.version.encode())
    for p in files:
        h.update(p.relative_to(src).as_posix().encode() + p.read_bytes().replace(b"\r\n", b"\n"))
    made, ext = {"win32": ("sim_core.dll", ".pyd"), "darwin": ("libsim_core.dylib", ".so")}.get(sys.platform, ("libsim_core.so", ".so"))
    lib = home / "lib" / f"{h.hexdigest()[:12]}{ext}"
    if lib.exists():
        return lib
    lib.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYO3_PYTHON": sys.executable, "PATH": f"{Path.home() / '.cargo/bin'}{os.pathsep}{os.environ['PATH']}"}
    if sys.platform == "darwin":
        env["RUSTFLAGS"] = "-C link-arg=-undefined -C link-arg=dynamic_lookup"  # Python's functions are found when it is loaded
    r = subprocess.run([shutil.which("cargo", path=env["PATH"]) or "cargo", "build", "--release", "--manifest-path", str(src / "Cargo.toml"), "--target-dir", str(home / "lib/target")], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if r.returncode:
        raise OSError("the Rust code does not build: " + " / ".join([x for x in r.stderr.splitlines() if x.startswith("error")][:3] or r.stderr.splitlines()[-3:]))
    part = lib.with_suffix(".part")
    shutil.copyfile(home / "lib/target/release" / made, part)
    os.replace(part, lib)
    return lib


def package(code: str, home: Path, tmp: Path, pack: str) -> tuple[Path, str]:
    """Our code under a name of its own in the empty folder tmp; tests, notes and tools stay out. Returns (the package, why it is slow or "")"""
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(os.path.expanduser(code)) as t:
        t.extractall(tmp, filter="data")
    new = tmp / pack
    shutil.copytree(tmp / "allen_bot", new, ignore=shutil.ignore_patterns("test_*", "*.md", "*.sh", "boost", "plans", "bfu*.py"))
    (new / "__init__.py").touch()
    for f in new.rglob("*.py"):
        s = f.read_text(encoding="utf-8")
        f.write_text(re.sub(r"\ballen_bot\b", pack, s), encoding="utf-8", newline="\n")
    try:
        lib = library(tmp / "sim_core", home)
        shutil.copyfile(lib, new / f"_sim_core{lib.suffix}")
    except (OSError, subprocess.SubprocessError) as e:
        return new, str(e)[-300:]  # it plays all the same
    return new, ""


LEAGUE = "league-"  # the ids of the league's bots in the game's list


def league_lacks(nets: dict, home: Path) -> list[str]:
    """Whose net is not in the game's list, or is another one there"""
    f = home / "bots.json"
    have = {b["id"]: b for b in (json.loads(f.read_text(encoding="utf-8"))["bots"] if f.exists() else []) if b.get("id", "").startswith(LEAGUE)}
    good = lambda b, s: b and b.get("sum") == s and Path(b["kwargs"]["weights_path"]).is_file() and Path(b["spec"].rpartition(":")[0]).is_file()
    return [n for n, x in nets.items() if not good(have.get(LEAGUE + n.lower()), x["sum"])]


def league_seats(j: dict) -> dict:
    """Every bot of the league into the game's list, for the page's tab of meta bots: one package of code, a file of numbers each. Their names have no colon, so the game keeps them under
    "More bots". A bot that is there already stays as it is; one that left the league leaves the list. j: nets {name: {sum, title}}, code, commit; without code it only says who is missing."""
    from concurrent.futures import ThreadPoolExecutor
    home = Path.home() / ".bfu"
    want = league_lacks(j["nets"], home)
    if want and not j.get("code"):
        return dict(lacks=want)
    bad, new = {}, []
    if want:
        pack, out, tmp = f"league_{j['commit']}_bot", home / "bots_league", home / "seat/new_league"
        made, slow = package(j["code"], home, tmp, pack)
        if slow:
            raise SystemExit(f"the compiled code is not there, the bots would be too slow: {slow}")
        if not (out / pack).exists():
            out.mkdir(exist_ok=True)
            shutil.move(str(made), str(out / pack))
        (home / "models").mkdir(exist_ok=True)
        sys.path[:0] = [str(tmp), os.getcwd()]
        from allen_bot.submission_v2 import export

        def one(n: str) -> dict:
            npz = home / "models" / f"{LEAGUE}{n.lower()}.npz"
            part = npz.with_name(f"{npz.stem}.part.npz")
            e = dict(id=LEAGUE + n.lower(), name=j["nets"][n].get("title") or n, spec=f"{(out / pack).as_posix()}/submission_v2.py:AllenBotV2", path=out.as_posix(),
                     kwargs=dict(weights_path=npz.as_posix(), greedy=False), sum=j["nets"][n]["sum"], note=f"league {n}, code {j['commit']}")
            x = trial({**e, "kwargs": dict(e["kwargs"], weights_path=part.as_posix())}, home / f"seat/try_{n}.json")
            (home / f"seat/try_{n}.json").unlink()
            if x["problems"] or x["slow"]:
                raise OSError("; ".join([*x["problems"], x["slow"]]).strip("; "))
            os.replace(part, npz)
            return e

        files = {}
        for n in want:  # torch in one thread
            f = home / "league" / f"{n}.pt"
            try:
                if hashlib.sha256(f.read_bytes()).hexdigest()[:16] != j["nets"][n]["sum"]:
                    raise OSError("its file here is another net than in league.toml: bfu league")
                export(str(f), str(home / "models" / f"{LEAGUE}{n.lower()}.part.npz"))
                files[n] = f
            except Exception as e:  # noqa: BLE001  one bad net leaves the others
                bad[n] = f"{type(e).__name__}: {e}"[:200]
        with ThreadPoolExecutor(4) as p:
            for n, r in {n: p.submit(one, n) for n in files}.items():
                try:
                    new.append(r.result())
                except (Exception, SystemExit) as e:  # noqa: BLE001
                    bad[n] = f"{type(e).__name__}: {e}"[-200:]
        shutil.rmtree(tmp, ignore_errors=True)
    f = home / "bots.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"bots": []}
    shutil.copy(f, f.with_name("bots.json.bak-league")) if f.exists() else None
    fresh, ids = {e["id"] for e in new}, {LEAGUE + n.lower() for n in j["nets"]}
    d["bots"] = [b for b in d["bots"] if not b.get("id", "").startswith(LEAGUE) or (b["id"] in ids and b["id"] not in fresh)] + new
    names = {LEAGUE + n.lower(): x.get("title") or n for n, x in j["nets"].items()}
    d["bots"] = [dict(b, name=names.get(b.get("id"), b["name"])) for b in d["bots"]]
    f.with_suffix(".part").write_text(json.dumps(d, indent=1), encoding="utf-8")
    os.replace(f.with_suffix(".part"), f)
    return dict(new=len(new), bad=bad, lacks=league_lacks(j["nets"], home))


def league_in_game(nets: dict, B, say) -> list[str]:
    """On the PC: the league of league.toml into the laptop's game. Returns who cannot be played."""
    m, job = "laptop", dict(nets=nets)
    run = lambda t: B.on(m, f"cd {GAME[m]} && source {B.VENV[m]}/bin/activate && PYTHONPATH=. OMP_NUM_THREADS=1 python -W ignore ~/.bfu/seat/bfu_play.py league ~/.bfu/seat/league.json", t=t)
    B.put(m, "~/.bfu/seat/bfu_play.py", Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    for t in (60, 1800):
        B.put(m, "~/.bfu/seat/league.json", json.dumps(job).encode())
        r = run(t)
        try:
            x = json.loads(B.text(r).strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise B.Bad(f"the league does not get into the game: {(B.text(r) + r.stderr.decode(errors='replace')).strip()[-500:]}") from None
        if not x["lacks"] or "code" in job:
            break
        say(f"{len(x['lacks'])} bots are not in the laptop's game yet: each is tried in 8 rounds, some minutes in all")
        B.put(m, "~/.bfu/seat/code.tar", subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "--format=tar.gz", "HEAD", "allen_bot", "sim_core"], cwd=B.ROOT, capture_output=True, check=True).stdout)
        job = dict(nets=nets, code="~/.bfu/seat/code.tar", commit=B.git("rev-parse", "--short", "HEAD"))
    for n, why in x.get("bad", {}).items():
        say(f"NOT in the game: {n}: {why}")
    return x["lacks"]


def seat(j: dict) -> dict:
    home, key = Path.home() / ".bfu", j["id"]
    tag = hashlib.sha256(Path(os.path.expanduser(j["net"])).read_bytes() + j["commit"].encode()).hexdigest()[:6]
    pack, out = f"{key}_{tag}_bot", home / f"bots_{key}"  # with the tag, a running game does not go on with the code of an older try
    tmp = home / "seat" / f"new_{key}"
    new, slow = package(j["code"], home, tmp, pack)
    npz = home / "models" / f"{key}.npz"
    npz.parent.mkdir(exist_ok=True)
    sys.path[:0] = [str(tmp), os.getcwd()]
    from allen_bot.submission_v2 import export
    part = npz.with_name(f"{key}.part.npz")
    export(os.path.expanduser(j["net"]), str(part))
    e = dict(id=key, character=j["character"], name=f"Allen: {j['label']}", spec=f"{out.as_posix()}/{pack}/submission_v2.py:AllenBotV2", path=out.as_posix(), kwargs=dict(weights_path=npz.as_posix(), greedy=False),
             note=f"{j['source']}, code {j['commit']}, bfu play {time.strftime('%Y-%m-%d')}")
    # tried where it was built, before anything the game uses is replaced
    tried = {**e, "spec": f"{new.as_posix()}/submission_v2.py:AllenBotV2", "path": tmp.as_posix(), "kwargs": dict(weights_path=part.as_posix(), greedy=False)}
    x = trial(tried, tmp / "bots.json")
    f = home / "bots.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"bots": []}
    x.update(name=e["name"], slow=slow or x["slow"], others=any(b["id"] != key for b in d["bots"]))
    if j["register"] and not x["problems"]:
        os.replace(part, npz)
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(exist_ok=True)
        shutil.move(str(new), str(out / pack))
        register(e, top=True)
    part.unlink(missing_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    Path(os.path.expanduser(j["net"])).unlink()
    return x


def register(e: dict, top: bool) -> None:
    """Into ~/.bfu/bots.json, in the place of the bot with this id. The first of the list is the one the game shows, so only a bot to be played now goes there."""
    f = Path.home() / ".bfu/bots.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"bots": []}
    if f.exists():
        shutil.copy(f, f.with_name("bots.json.bak-bfu"))
    rest = [b for b in d["bots"] if b.get("id") != e["id"]]
    d["bots"] = [e, *rest] if top else [*rest, e]
    f.with_suffix(".part").write_text(json.dumps(d, indent=1), encoding="utf-8")
    os.replace(f.with_suffix(".part"), f)


def trial(e: dict, reg: Path) -> dict:
    """rounds() in a process of its own, with only this bot in the list"""
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(json.dumps({"bots": [e]}), encoding="utf-8")
    r = subprocess.run([sys.executable, "-W", "ignore", __file__, "rounds", e["id"]], env={**os.environ, "BFU_BOTS": str(reg)}, capture_output=True, text=True, timeout=200)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise SystemExit((r.stdout + r.stderr)[-900:]) from None


def friend(who: str) -> dict:
    """A submitted bot, played from its own folder just as it was handed in"""
    d = next((p for w in WHERE if (p := Path(os.path.expanduser(w)) / who / "bot.json").is_file()), None)
    if d is None:
        raise SystemExit(f"no submitted bot of {who} in {' or '.join(WHERE)}")
    j, at = json.loads(d.read_text(encoding="utf-8")), d.parent
    e = dict(id=f"sub-{who}", character=FRIENDS[who], name=f"{who.capitalize()}: {j['name']}", spec=f"{at.as_posix()}/{j['spec']}", path=at.as_posix(), kwargs={}, note="as submitted for the tournament")
    reg = Path.home() / f".bfu/seat/try_{who}.json"
    x = trial(e, reg)
    reg.unlink()
    if not x["problems"]:
        register(e, top=False)
    return dict(x, name=e["name"])


def rounds(key: str) -> dict:
    """The bot in real rounds, as the game loads it, both seats, against the built-in chaser"""
    sys.path.insert(0, os.getcwd())
    from scripts.check_bot import Spy
    from tournament.backends import SimBackend
    from training.agents import load_agent
    bot = load_agent(f"reg:{key}")
    spy, be, won, n = Spy(bot), SimBackend(record_replays=False), 0, 0
    for i, arena in enumerate(("rooms", "maze", "enclosed", "temple")):
        for me in (0, 1):
            seats = [spy, load_agent("bot:chaser")] if me == 0 else [load_agent("bot:chaser"), spy]
            res = be.play_round(seats, arena, 700 + 10 * i + me)
            won += res.winner_seat == me
            n += 1
    t = sorted(spy.times)
    # the game never opens a bot's folder by the name allen_bot: two bots would share it
    odd = [f"it loaded {m}" for m in sys.modules if m.split(".")[0] == "allen_bot"][:1]
    return dict(rounds=n, won=won, ms=round(t[len(t) * 3 // 4], 1), ms99=round(t[int(len(t) * .99)], 1), problems=spy.problems[:3] + odd + (["it never moved"] if not spy.acts else []),
                slow="it does not find its compiled code" if getattr(bot, "fast", 0) is None else "")


if __name__ == "__main__":
    if sys.argv[1] == "watch":
        sys.exit(watch())
    print(json.dumps(league_seats(json.loads(Path(sys.argv[2]).read_text())) if sys.argv[1] == "league" else seat(json.loads(sys.argv[2])) if sys.argv[1] == "seat" else friend(sys.argv[2]) if sys.argv[1] == "friend" else rounds(sys.argv[2])))
