"""bfu: one command for the jobs we do again and again (Allen, 2026-12-30). On this PC, in any folder, for the PC and the laptop alike:

  bfu status                what runs, waits, ended and died on both machines, and the time left
  bfu start PLAN.toml       starts trainings, and says "started" only when they really train        (bfu help start)
  bfu wait PLAN             comes back when the plan is done, or as soon as something is wrong
  bfu stop PLAN             ends a plan and everything it started
  bfu move PLAN             a plan that waits on one machine goes on at the other one, with all it has; `bfu status` says when that is worth it     (bfu help move)
  bfu judge PLAN            better, worse or can't tell, with the error margin                      (bfu help judge)
  bfu play NET              Allen plays against this net on the laptop (or --on pc)                 (bfu help play)
  bfu add BOT [BOT ...]     puts bots into the list Allen picks from: our nets, or ian, chiraag, ammar      (bfu help add)
  bfu game                  puts the newest version of the game (origin/main) on the laptop; status, add and play say when it is behind
  bfu league                who is in the league, and the same nets on both machines; `bfu league add` puts one in
  bfu style NAME            do the bots of a plan still play their style? Every saved net, and the strongest one that does
  bfu speedup               trainings that wait in line get the newest speedups, and nothing else of the newer code; `bfu start` does it too     (bfu help speedup)
  bfu test [NAME ...]       tests of what you changed (or of these names) on the laptop, side by side, with your folder as it is     (bfu help test)
  bfu run SCRIPT [ARG ...]  the same for a measuring script of yours
  bfu board                 the page with all jobs that Allen looks at: running, waiting, done with their results; --open shows it on the laptop
  bfu later PLAN --after X  a plan that you will start when something else is over: Allen sees it on that page   (bfu help later)
  bfu result JOB good "..." the answer of a finished job in one or two plain sentences, for that page       (bfu help result)
  bfu log "TITLE"           the next free D number of DESIGN_LOG.md, for you alone

Do not write your own script for one of these. Something missing? Add it here (bfu.py: this PC, bfu_there.py: the training machine), so that everybody has it.
The guide with examples is allen_bot/TOOLS.md."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENV = {"pc": "~/.venvs/bfu", "laptop": "~/src/bfu-train/.venv"}
MACHINES = ("pc", "laptop")
NET = re.compile(r"\b(pc|laptop):((?:~|/)[^\s,=]+\.(?:pt|npz))")
MAIN3 = "rooms,maze,enclosed"  # what the tournament plays (docs/TOURNAMENT.md). Allen, 2026-12-19: "let's only train on those 3 maps", and again on 2027-01-01 (row 218); until then every plan had six

# The settings every one of our launch scripts of December had in common: the main bot's recipe. A plan changes them by name; `bfu start` prints what a run really gets.
KNOBS = dict(WORKERS=6, ENVS=384, EPOCHS=2, CRITIC_EXTRA=0, MB=1024, ENT=0.003, ARENAS=MAIN3, ALLEN_MENU_OPEN=0, PREFLIGHT="warn")
RECIPE = "--pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05".split()
FIRST_SEEDS, MOST_SEEDS = 2, 5  # an arm of a test: `few_seeds`
SCRATCH = "--shaping-anneal 0.3".split()  # only from nothing: a net that goes on has had it
X = "~/src/bfu-train"
PRACTICE = {"mickbot": 2, "juker": 2, f"{X}/runs/xs/ns_s2/final.pt": .5, f"{X}/runs/xs/hot_s1/final.pt": .5, f"{X}/runs/xs/mid_s1/final.pt": .5, f"{X}/ckpt/d73.pt": 2, "aimbot:1.0": 2}  # leagueloop.PRACTICE, RECIPE
SCORE = dict(vs="ammar,chiraag,ian", rounds=480, seed=9900000, average=3, procs=0)  # procs 0: as many as the machine has to spare (bfu_there.scorers)

HELP = {
    "start": """bfu start PLAN.toml [--check] [--minutes 15]

  name  = "lam"                       # the folder is ~/src/bfu-lam, made for this plan alone
  where = "laptop"                    # or "pc"
  title = "Shorter credit (lambda)"   # for Allen's page (bfu board): what it is called, in a few plain words
  about = "Does the bot learn more when a kill counts only for the moves right before it?"   # ONE plain sentence: what we are testing
  why   = "D257, row 156: lambda .85 against .90, from scratch"     # the notes for us
  idea  = 156
  steps = 20_000_000                  # of the schedule
  stop_at = 6_000_000                 # may be left out
  cut = false                         # may be left out: then a run that is obviously bad is ended early (curvewatch.py says when)
  test  = ["--gae-lambda"]            # the settings that may differ between the arms: anything else that differs stops the plan

  [pool]                              # opponent = weight
  practice = 1                        # the seven practice bots with their usual weights
  league = 1                          # them and everybody in league.toml: all flagships, all meta bots of all generations. Who gets how much of the time stands in league.toml, [shares.flagship] and, for metas = true, [shares.meta], and comes by itself: practice bots, strong ones (all flagships, for a flagship also the newest generation), the rest, those we get worse against; in each part most against those it loses to (D303, D322). Only a plan that compares shares types them: test = ["--pool-split"]. No shares at all, on purpose: NO_SHARE = "why" and args = "--pool-live"
  without = ["SK_117", "RR_1"]        # but not these of the league: they are the judges in [score]
  "past:pc:~/src/bfu-res/nets/x/ALW_1.pt" = 2      # pc: or laptop: = where the net is; it is copied if need be

  [all]                               # for every run; without it, the main bot's recipe
  args = "--lstm 256"                 # arguments of train_ppo
  drop = ["--foresee"]                # arguments of the recipe that shall not be there
  # INIT = "pc:~/src/.../start.pt", ENT = 0.01: any setting of xs.sh, in capitals
  # RESUME = 1: goes on where a run of another folder or machine stopped (D291). First `bfu start PLAN --check`, then put its resume.pt and metrics.jsonl, without final.pt, into runs/xs/ARM_SEED of the new folder, then start

  # style_every = 10_000_000          # practice bots, row 225: every run trains so far, is looked at, and goes on only if it still has the style its arm names: style = "bounce many far open".
                                      # Needs INIT, score = false. After each step it goes to the end of the line. The nets: stages/RUN_10M.pt; `bfu league stages PLAN` puts those that kept their style into the league
  # more = "L85 +5.1, margin 8.0: close, and it decides the recipe"     # only when seeds are added: 2 seeds an arm come first (see below)
  [arms.L90]                          # the first arm is the one the others are compared with. Its runs: L90_7, L90_8
  seeds = [7, 8]
  args = "--gae-lambda 0.90"
  [arms.L85]
  seeds = [7, 8]
  args = "--gae-lambda 0.85"

  [arms.L85.pool]                     # opponents of this arm alone, beside those of [pool]; the test is then ["--pool"]
  "past:laptop:~/.bfu/league/SA_118.pt" = 2

  [score]                             # may be left out: then the usual exam (ammar, chiraag, ian, 480 rounds, the mean of the last 3 nets). score = false: none
  vs = "ammar,chiraag,ian"

2 seeds an arm first, more only if it is close (Allen, 2026-12-31). `bfu judge` says BETTER or WORSE: done. CAN'T TELL: is the gap worth it and does the answer change what we do? Then add seeds to the SAME plan
(5 an arm at most), say why in more = "...", commit, `bfu start` again: finished runs stay, the new ones train on the same code, all are scored together. Else leave it at CAN'T TELL.

A flagship from scratch: seeds = [1, 2, 3] and keep_best_at = 3_000_000. All three train to 3M, the best goes on alone to the end (Allen, 2026-12-31). For one strong bot, not for comparing recipes. 4x the size (Allen): --arch 768 64 128 2 --lstm 384; --lstm 384 alone is 2x. One a generation, where = "pc" (Allen). keep_best = 2: the best two go on, to hold against flag4x and flag4xb, which were chosen that way.

It checks the machine (reachable, battery), makes the folder with exactly your last commit, copies the nets, shows what differs between the arms, trains every arm for a moment and
looks whether it trained what was asked, then starts all runs in the line of the machine. The laptop is kept awake, and pauses at 50% battery until its charger is back. At the end it plays the exam.
--check: everything up to the start, and stops there. Put plans into allen_bot/plans/ and commit them: they are the record of a run. The same plan again goes on where it broke off.
Run it in the background (it can take 15 minutes until a run has its turn). Exit 0: trains. 1: not started, and why. 3: all fine but still waiting in line.""",
    "wait": """bfu wait PLAN [--minutes 600]      exit 0: done, 1: something is wrong (it says what), 3: the time is over. Start it in the background and do something else.""",
    "stop": """bfu stop PLAN      ends the plan and everything it started, nothing else. The same plan started again goes on: finished runs stay.""",
    "status": """bfu status [--json] [--hours 24]      both machines, trouble first""",
    "judge": """bfu judge PLAN [--score FILE ...]                         the arms of a plan, the first one is what the others are compared with
bfu judge --score pc:~/src/bfu-res/out/a.json [--score ...] --arm old=ALW_1 --arm new=ALN_1,ALN_2      any score files of quickexam

Two trainings with the same settings end about 2.3 points apart by luck alone (66 runs of 30 kinds, December), and that is in the margin. So one run against one run cannot show a gap under 6.5 points, three against three none under 3.6.
That holds against Ammar, Chiraag and Ian. Against bots of our league equal trainings end much further apart (about 6 to 14 points), so there the runs themselves say most of the margin.""",
    "play": """bfu play NET [--on laptop|pc] [--as NAME] [--character carrot] [--no-open] [--no-pause]
bfu play --done               the trainings go on at once (else by themselves, 10 minutes after the game was last open)

NET: a run (ALW_1) or a file (pc:~/src/bfu-res/nets/x/ALW_1.pt). Found on either machine, copied, checked, put into the list of bots and tried in real rounds; trainings there are halted
while the game is open, and Chrome opens.""",
    "add": """bfu add BOT [BOT ...] [--on laptop|pc] [--character carrot]

BOT: ian, chiraag, ammar (the versions they submitted), or a net as for bfu play, with a name in front if you like: "Edge bot=laptop:~/src/bfu-edg/n/MK_push.pt".
Each is tried in real rounds, then it is in the list of bots of the game. Nothing opens and no training halts: for playing right now, bfu play NET.""",
    "game": """bfu game [--check]

Builds the viewer of origin/main, puts it and the server on the laptop (~/src/bfu-play), waits for the end of a round being played, starts the server again and writes the commit into COMMIT there.
--check: only says which commit the laptop has and what it lacks. Never copy single files there by hand: until 2026-12-31 nothing said which version it was, and it stood 8 days still.""",
    "league": """bfu league                      shows the list, and copies what a machine lacks
bfu league add NAME=laptop:~/src/bfu-x/n/NET.pt --box "slash many close open" [--gen 0] [--win 61] [--flagship] [--replaces RW_35,RW_44 --why "85 against 48 over the three main bots"]
bfu league stages PLAN [--gen 3]   every net of a plan with style_every that kept its style, as G3_SMCO_10, G3_SMCO_20 ... (row 225). Call it as often as you like: only the new ones

--of L300 --at 200: a save of the bot L300 at 200M steps. All saves of one bot share one bot's time in training, however many there are (row 230).
--replaces: a bot that ended in another box than it was made for and is better there than those who hold it takes their place (D287). Same box, same rounds, 5 points or more. They go to [out]; no file is deleted.
allen_bot/league.toml is the only list: [pool] league = 1 in a plan stands for everybody in it. The nets lie in ~/.bfu/league on both machines. The tournament bots (Ian, Ammar, Chiraag) are the test and are refused.""",
    "style": """bfu style NAME [--procs N]        N processes instead of the 2, 4 or 8 of the line, and then one run after the other: only while nothing trains there. Seldom needed, see below

Every saved net of every run of the plan, and the net it started from, plays four bots that fight unlike each other (about 2 minutes a run). What it kills with, how often it dashes, from how far and from behind walls or not
gives its box. Four runs stand in the machine's line at once, and the line lets as many go as it has room for: all four while nothing trains (Speed 27). A net KEEPS its style while its main weapon is its parent's, with at least half of its parent's share, and no other habit is clearly across the line. The strongest one that keeps it becomes n/RUN_kept.pt in the plan's folder. None: the parent stays.
Only the runs whose training is done and that were not looked at yet: call it again for the next ones.""",
    "speedup": """bfu speedup [--on laptop|pc] [--folder bfu-NAME] [--check]

Every folder in which a training will still start gets the speedups that came after it was made. Its recipe stays the one it was made with; what trains already goes on as it is.
A folder that was changed by hand, or on which a speedup does not fit, is left alone and named; it still gets the newest rules of the line (trainq.py). --check: only says what fits.
For this to work a speedup is ONE commit on policy/allen/rl that leaves the results as they are, with LEVEL = N in speedups.py, "## Speed N" in DESIGN_LOG.md and as its last line: Speedup: N""",
    "move": """bfu move PLAN [pc|laptop] [--check]

For a plan that waits while the other machine has nothing to do. Its code, nets, runs and scores go along, and each run goes on from its last saved state. The old machine keeps working on it until all is
copied; if something breaks on the way, it goes on where it was. Takes 2 to 6 minutes, and a run that trains is asked to save first (one that began before Speed 39 does up to a million steps again). The whole plan moves, so a comparison stays on one machine.
Afterwards start `bfu wait PLAN` again: the one that ran says the plan was stopped. --check: only says whether it can move.""",
    "test": """bfu test [NAME ...] [-k EXPR] [--all] [--full] [--on laptop|pc]
bfu run SCRIPT.py [ARG ...] [--on laptop|pc]

Your folder as it is, uncommitted changes and new files too, goes to a folder of its own on the laptop (~/src/bfu-test-...), and the test files run there side by side, long ones in parts.
NAME: a test file (edges, test_edges.py) or a module (env.py: its test and every test that imports it). Without names: what you changed against policy/allen/rl. --all: every test file.
What fails is played again without your change, so it says "YOUR CHANGE" or "failed before it too". Exit 0: ALL GOOD, that is nothing that your change broke.
If the laptop sleeps the PC does it, on 4 threads while a training runs there and on all 16 otherwise. Do not run pytest on this PC yourself while something trains here: it takes several times as long and slows the training.
run: the script goes along by itself; it runs in that folder with allen_bot importable, and what it prints comes back. Files that it writes stay there.""",
    "result": """bfu result JOB good|bad|unclear|info "one or two plain sentences" [--score laptop:~/src/bfu-x/out/e.json ...] [--title T --about A]

The answer of a job, on the page Allen looks at. JOB: the plan's name, or PLAN/ARM when each arm is a bot of its own (metas = true). Write it as soon as you know it, for somebody who has not read the log:
what came out, and what it means. good: it worked. bad: it did not. unclear: can't tell. info: nothing to win, only done. --score: files of quickexam, shown as a table (a plan's own scores are there by themselves).
A second time replaces the first. A test that never was a plan gets on the page with --title and --about.""",
    "later": """bfu later PLAN.toml --after "the 300M training"   |   bfu later PLAN --drop

Puts a plan that is ready, but has to wait for something, on Allen's page under "Starts later". Do it as soon as you decide on it: he saw an empty line while 15 bots waited (2027-01-01).
--after: what it waits for, in plain words. It starts nothing: `bfu start PLAN.toml` when it is time, then it leaves that list by itself. --drop: it will not be started after all.""",
    "limit": """bfu limit [on|off]   calculations of the robot sessions stay on 4 of this PC's 16 threads while bots train on it (Allen, D310); off: they have all of them again""",
    "log": """bfu log "TITLE"      takes the next free D number: nobody else gets it (sessions of this PC), and prints the heading for DESIGN_LOG.md""",
}


class Bad(Exception):
    """Said to the user as it is"""


# ------------------------------------------------------------------------------------------------------------ machines
def let_lie(m: str, free=lambda d: shutil.disk_usage(d).free) -> None:
    """Every wsl call starts the PC's Linux, and that writes. With the Windows drive full on which its disk lies, that only does harm (2027-01-02): it is left alone until there is room"""
    for d in (Path(f"{x}:/") for x in "CDEFGH" if m == "pc" and os.name == "nt"):
        if any(d.glob("WSL/*/ext4.vhdx")) and free(d) < 1e9:
            raise Bad(f"drive {d.drive} is full, and the disk of the PC's Linux lies on it: nothing is asked or started there until there is room")


def on(m: str, script: str, data: bytes | None = None, t: float = 60) -> subprocess.CompletedProcess:
    """Runs a bash script on a machine. The script goes in over stdin, because wsl.exe expands every $ of a command line; with `data` that is stdin instead, and the script must be plain."""
    let_lie(m)
    head = ["wsl.exe", "--"] if m == "pc" else ["ssh", "-o", "ConnectTimeout=12", "-o", "BatchMode=yes", "laptop"]
    try:
        if data is None:
            r = subprocess.run([*head, "bash", "-s"], input=script.replace("\r\n", "\n").encode(), capture_output=True, timeout=t)
        else:
            assert "$" not in script
            r = subprocess.run([*head, "bash", "-c", script if m == "pc" else shlex.quote(script)], input=data, capture_output=True, timeout=t)
    except subprocess.TimeoutExpired:
        raise Bad(f"{m}: no answer after {t:.0f} s") from None
    if m == "laptop" and r.returncode == 255:
        raise Bad("the laptop is asleep or offline: " + r.stderr.decode(errors="replace").strip()[-160:])
    return r


def text(r: subprocess.CompletedProcess) -> str:
    return r.stdout.replace(b"\0", b"").decode(errors="replace")


def there(m: str, *args: str, t: float = 60):
    """bfu_there.py on a machine, straight from this folder: needs nothing installed there"""
    first = "from __future__ import annotations\n"
    code = (HERE / "bfu_there.py").read_text(encoding="utf-8").replace(first, first + f"TRAINQ = {(HERE / 'trainq.py').read_text(encoding='utf-8')!r}\n", 1)
    r = on(m, f"{VENV[m]}/bin/python -I - {' '.join(map(shlex.quote, args))}", code.encode(), t)
    try:
        return json.loads(text(r).strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise Bad(f"{m}: {(text(r) + r.stderr.decode(errors='replace')).strip()[-400:]}") from None


def fetch(m: str, path: str) -> bytes:
    """A file of a machine, checked"""
    q = path if path.startswith("~") else shlex.quote(path)
    b = on(m, f"cat {q}", b"", t=300)
    if b.returncode:
        raise Bad(f"{m}: {path} is not there")
    want = text(on(m, f"(sha256sum {q} 2>/dev/null || shasum -a 256 {q}) | cut -c1-64", t=60)).strip()
    if hashlib.sha256(b.stdout).hexdigest() != want:
        raise Bad(f"{path} did not arrive whole from {m}")
    return b.stdout


def put(m: str, path: str, data: bytes) -> None:
    d = path.rsplit("/", 1)[0]
    r = on(m, f"mkdir -p {d} && cat > {path}.part && mv {path}.part {path}", data, t=300)
    got = text(on(m, f"(sha256sum {path} 2>/dev/null || shasum -a 256 {path}) | cut -c1-64")).strip()
    if r.returncode or got != hashlib.sha256(data).hexdigest():
        raise Bad(f"{path} did not arrive whole on {m}: {r.stderr.decode(errors='replace')[-200:]}")


def git(*a: str) -> str:
    r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise Bad(f"git {' '.join(a)}: {r.stderr.strip()[-200:]}")
    return r.stdout.strip()


def fit(o: str) -> bool:
    """What pcsync.sh or macsync.sh said: can one train in that folder?"""
    return bool(re.search(r"usable: True\s", o + " ") or "fast nets: True True True" in o) and "nets: False" not in o


def bash() -> str:
    """Git's bash, not the one of WSL that Windows finds first"""
    for f in (Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe", Path(os.environ.get("EXEPATH", "")) / "bash.exe"):
        if f.is_file():
            return str(f)
    return shutil.which("bash") or "bash"


# --------------------------------------------------------------------------------------------------------------- start
def words(x) -> list[str]:
    return x.split() if isinstance(x, str) else [str(y) for y in x]


def without(args: list[str], drop: list[str]) -> list[str]:
    out, skip = [], False
    for x in args:
        if x.startswith("--"):
            skip = x in drop
        if not skip:
            out.append(x)
    return out


def merged(*parts: list[str]) -> list[str]:
    """Later arguments replace earlier ones of the same name"""
    out: list[str] = []
    for p in parts:
        out = without(out, [x for x in p if x.startswith("--")]) + p
    return out


def in_groups(arm: str, pool: dict[str, float], meta: bool = False) -> tuple[dict[str, float], list[str]]:
    """D303: the opponents in the order --pool-split wants: practice bots, strong ones, the rest; and how many of the first two. meta: a meta bot, for whom only the flagships are the strong ones (D327)"""
    hard = {f"past:{_league().AT}/{n}.pt" for n, x in _league().read().items() if x["kind"] == "flagship"} if meta else _league().strong(); is_hard = {k for k in pool if re.sub(r"^past:(pc|laptop):", "past:", k) in hard}  # a plan may also name one with its machine
    a, b = [k for k in pool if k in PRACTICE], [k for k in pool if k in is_hard]
    c = [k for k in pool if k not in PRACTICE and k not in is_hard]
    if not a or not b or not c:
        raise Bad(f"[arms.{arm}] --pool-split needs practice bots, strong ones and others: here are {len(a)}, {len(b)} and {len(c)}. [pool] league = 1 has them all")
    return {k: pool[k] for k in a + b + c}, ["--pool-groups", str(len(a)), str(len(b))]


def read_plan(f: str | Path) -> dict:
    f = Path(f)
    if not f.exists():
        raise Bad(f"there is no plan {f}. bfu help start shows one")
    try:
        d = tomllib.loads(f.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise Bad(f"{f.name}: {e}") from None
    return plan_of(d)


def plan_of(d: dict) -> dict:
    """A plan file, checked and written out: every run with all its settings"""
    known = {"name", "where", "why", "idea", "steps", "stop_at", "test", "pool", "all", "arms", "score", "trial", "cut", "title", "about", "metas", "more", "keep_best_at", "keep_best", "style_every"}
    if odd := set(d) - known:
        raise Bad(f"a plan has no {', '.join(sorted(odd))}; it has {', '.join(sorted(known))}")
    if miss := [k for k in ("name", "where", "why", "steps", "pool", "arms", "title", "about") if not d.get(k)]:
        raise Bad(f"the plan says nothing about: {', '.join(miss)}")
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,19}", d["name"]):
        raise Bad("name: small letters, digits and _, at most 20: it becomes the folder")
    says = {k: {x: a[x] for x in ("title", "about", "style") if a.get(x)} for k, a in d["arms"].items()}
    for k, x, most in [("title", d["title"], 60), ("about", d["about"], 160), *((f"[arms.{k}] {x}", t, 160 if x == "about" else 60) for k, a in says.items() for x, t in a.items() if x != "style")]:
        if not isinstance(x, str) or not 4 <= len(x) <= most or re.search(r"\bD\d{2,}|\brow \d|--[a-z]|_\w+=", x):
            raise Bad(f"{k}: for Allen's page, 4 to {most} characters in plain words, without log numbers and flags. Those belong in why")
    if d.get("metas") and (miss := [k for k, a in says.items() if "title" not in a]):
        raise Bad(f"metas = true: every arm is a job of its own on Allen's page and needs a title: {', '.join(miss)}")
    if d["where"] not in MACHINES:
        raise Bad('where = "pc" or "laptop"')
    from_there = _there()
    settings = [k for k in from_there.KNOBS if k not in ("POOL", "POOLW", "EXTRA", "IDEA", "SKIP_EVAL", "GATE_ONLY") and not k.startswith("ALLEN_")]
    settings += sorted({x for f in HERE.glob("*.py") if not f.name.startswith("test_") for x in re.findall(r"\b(ALLEN_[A-Z0-9_]+)\b", f.read_text(encoding="utf-8"))} - {"ALLEN_BY_HAND"})  # the ones the code reads

    def part(name: str, p: dict, more: tuple = ()) -> tuple[dict, list[str], list[str]]:
        if odd := [k for k in p if k not in (*settings, "args", "drop", *more)]:
            raise Bad(f"[{name}] {', '.join(odd)}: unknown. Settings are {', '.join(settings)}, then args and drop")
        a = words(p.get("args", []))
        if a and not a[0].startswith("--"):
            raise Bad(f"[{name}] args must begin with --")
        if bad := [x for x in a if x in ("--seed", "--stop-at", "--total", "--out", "--init", "--pool-ckpts", "--pool-weights", "--pool-family")]:
            raise Bad(f"[{name}] {bad[0]} is not said in args: the plan has seeds, stop_at, steps, INIT and [pool] for it")
        return {k: v for k, v in p.items() if k in settings}, a, words(p.get("drop", []))

    def opponents(said: dict, pool: dict[str, float]) -> dict[str, float]:
        pool, said = dict(pool), dict(said)
        out = said.pop("without", [])
        if not isinstance(out, list) or (odd := [n for n in out if f"past:{_league().AT}/{n}.pt" not in _league().pool()]):
            raise Bad(f"[pool] without: a list of names from league.toml{', not ' + ', '.join(map(str, odd)) if isinstance(out, list) else ''}")
        for k, w in said.items():
            if isinstance(w, bool) or not isinstance(w, (int, float)) or w <= 0:
                raise Bad(f"[pool] {k}: its weight must be a number above 0")
            if k in ("practice", "league"):
                pool.update({n: v * w for n, v in PRACTICE.items() if n not in pool})
            if k == "league":
                pool.update({n: v * w for n, v in _league().pool().items()})
            elif k != "practice":
                pool[k] = w
        return {k: w for k, w in pool.items() if k not in {f"past:{_league().AT}/{n}.pt" for n in out}}
    pool = opponents(d["pool"], {})
    env0, args0, drop0 = part("all", d.get("all", {}))
    runs: dict[str, dict] = {}
    for arm, a in d["arms"].items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", arm) or arm.startswith("TRY"):
            raise Bad(f"[arms.{arm}] letters, digits and _ only")
        env, args, drop = part(f"arms.{arm}", a, ("seeds", "pool", "title", "about", "style"))
        seeds = a.get("seeds")
        if not seeds or not all(isinstance(s, int) for s in seeds) or len(set(seeds)) < len(seeds):
            raise Bad(f"[arms.{arm}] seeds = [1, 2, ...], each once")
        e = {**KNOBS, **env0, **env}
        if "PUSH" in e and not e.get("OLD_INPUTS"):
            raise Bad('PUSH is gone: every net gets the same inputs (standard.py). A control without them says why: OLD_INPUTS = "against L80, which has none of them"')
        if "OLD_INPUTS" in e:
            if len(str(e["OLD_INPUTS"]).split()) < 3:
                raise Bad('OLD_INPUTS = "why this net shall not have the inputs all others get", in a few words')
            e["PUSH"] = 0  # for a folder with the code of before, where a plan goes on
        if d["where"] == "pc" and e["ENVS"] > 768:
            raise Bad(f"[arms.{arm}] ENVS = {e['ENVS']}: too much for the PC's 12 GB. 1,536 games ran out of memory there (D288), and Linux may kill somebody else's run for it. The laptop has 34 GB")
        if d.get("idea"):
            e["IDEA"] = d["idea"]
        base = without(RECIPE + ([] if e.get("INIT") else SCRATCH), drop0 + drop)
        no_share = e.pop("NO_SHARE", None)
        typed = [x for x in ("--pool-split", "--pool-keep") if x in args0 + args]  # D303
        if "--pool-groups" in args0 + args:
            raise Bad("--pool-groups is counted here, from league.toml: the plan says only league = 1")
        if len(typed) == 2:
            raise Bad("--pool-split PRACTICE STRONG REST SLIPPING says it all: without --pool-keep")
        if no_share is not None and (len(str(no_share).split()) < 3 or typed or "--pool-live" not in args0 + args):
            raise Bad('NO_SHARE = "why the practice bots get no share of their own here", in a few words, with --pool-live and without --pool-keep and --pool-split')
        if "league" in {**d["pool"], **a.get("pool", {})}:  # the shares stand in league.toml and nowhere else (Allen, 2027-01-02): typed into every plan, a change reached some and not others
            if typed and typed[0] not in d.get("test", []):
                raise Bad(f'[arms.{arm}] {typed[0]}: who gets how much of the time stands in league.toml ([shares]), the same for every flagship and for every meta bot. Leave it out: league = 1 brings it. Only a plan that compares shares types them: test = ["{typed[0]}"]')
            if not typed and no_share is None:
                args = merged(args, ["--pool-live", "--pool-split", *_league().shares("meta" if d.get("metas") else "flagship")])
        elif d.get("style_every"):
            raise Bad("a generation of practice bots trains against the whole league: [pool] league = 1 (Allen, 2027-01-02)")
        split = "--pool-split" in args0 + args
        said = args0 + args
        if "--lstm" in said and int(said[said.index("--lstm") + 1]) >= 256 and not e.get("INIT") and "--arch" not in said:  # flag_new and flag2 were to be 4x and were 2x (D288)
            raise Bad(f'[arms.{arm}] from nothing --lstm 384 widens the memory only: 1.8M weights, twice the normal net. The 4x net of a flagship (3.8M): args = "--arch 768 64 128 2 --lstm 384". Twice on purpose: --arch 256 64 128 2')
        foes, groups = opponents(a.get("pool", {}), pool), []
        if split:
            foes, groups = in_groups(arm, foes, bool(d.get("metas")))
        if "--pool-live" in args0 + args and (kin := _league().families(list(foes))):  # row 230
            groups = groups + ["--pool-family", *map(str, kin)]
        for s in seeds:
            runs[f"{arm}_{s}"] = dict(arm=arm, seed=s, env=dict(e), pool=dict(foes), args=merged(base, args0, args, groups, ["--seed", str(s)], ["--stop-at", str(d["stop_at"])] if d.get("stop_at") else []))
    if not isinstance(d.get("cut", True), bool):
        raise Bad("cut = false: no run of this plan is ended early, however bad it looks. Without it obviously bad ones are")
    if (at := d.get("keep_best_at")) is not None and (type(at) is not int or at < 1_000_000 or at % 1_000_000 or at >= (d.get("stop_at") or d["steps"]) or len(d["arms"]) != 1 or not 2 <= len(runs) <= MOST_SEEDS):
        raise Bad(f"keep_best_at = 3_000_000: 2 to {MOST_SEEDS} seeds of ONE arm train that far (whole millions, less than the run's end), then only the best goes on. Not for comparing two recipes: it hides what a recipe does")
    if (few := d.get("keep_best")) is not None and (type(few) is not int or not at or not 1 <= few < len(runs)):
        raise Bad("keep_best = 2: how many of the seeds go on after keep_best_at, fewer than there are")
    if every := d.get("style_every"):  # row 225
        from_ = [n for n, r in runs.items() if not r["env"].get("INIT")]
        if type(every) is not int or every % 1_000_000 or not 1_000_000 <= every <= d["steps"] or d["steps"] % every or at or d.get("stop_at") or d.get("score") is not False or from_:
            raise Bad("style_every = 10_000_000: whole millions, a whole number of them in steps, every arm with an INIT (whose style it keeps), score = false, and no stop_at or keep_best_at")
        if odd := [k for k in d["arms"] if not re.fullmatch(r"(slash|direct|bounce|recall|return|map|squish) (many|few) (close|far) (open|wall)", says[k].get("style", ""))]:
            raise Bad(f'[arms.{odd[0]}] style = "bounce many far open": what it is paid for, which is looked at every {every:,} steps')
    test = d.get("test", [])
    if len(d["arms"]) > 1 and not test:
        raise Bad('with two arms the plan must say what the test is: test = ["--gae-lambda"]. Everything else has to be the same in both')
    if isinstance(test, str) or any(not t.startswith(("--", "ALLEN_")) for t in test):
        raise Bad('test = ["--flag", ...]: names of train_ppo arguments ("--init" for another start net)')
    score = d.get("score", {})
    if score is not False:
        if odd := set(score) - set(SCORE):
            raise Bad(f"[score] {', '.join(odd)}: unknown, it has {', '.join(SCORE)}")
        score = {**SCORE, **score}
    return dict(name=d["name"], where=d["where"], why=d["why"], steps=int(d["steps"]), stop_at=d.get("stop_at"), test=test, arms=list(d["arms"]), trial=int(d.get("trial", 150_000)), cut=d.get("cut", True), title=d["title"], about=d["about"], metas=bool(d.get("metas")), style_every=every, says=says, runs=runs, score=score or None, more=str(d.get("more", "")), keep_best_at=d.get("keep_best_at"), keep_best=few)


def _league():
    sys.path.insert(0, str(HERE))
    import bfu_league
    return bfu_league


def _board():
    sys.path.insert(0, str(HERE))
    import bfu_board
    return bfu_board


def _jobs():
    sys.path.insert(0, str(HERE))
    import bfu_jobs
    return bfu_jobs


def _there():
    import importlib.util
    s = importlib.util.spec_from_file_location("bfu_there", HERE / "bfu_there.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def first_look(plan: dict) -> None:
    """What the plan alone gives away, before a folder is made for it"""
    flags = _there().flags
    compare(plan, {n: dict(flags=flags(r["args"])) for n, r in plan["runs"].items()})


def few_seeds(plan: dict, had: dict | None) -> None:
    """2 seeds an arm first, more only if it is close (Allen, 2026-12-31). `had`: the runs this plan already has on the machine, None for a new one"""
    n = {a: [k for k, r in plan["runs"].items() if r["arm"] == a] for a in plan["arms"]}
    a, runs = max(n.items(), key=lambda x: len(x[1]))
    if plan.get("keep_best_at"):  # one run in the end, not repeats
        return
    r = plan["runs"][runs[0]]
    if not had and len(plan["runs"]) == 1 and not r["env"].get("INIT") and (plan["stop_at"] or plan["steps"]) >= 20_000_000 and sum(x.startswith("past:") for x in r["pool"]) > 20 and len(plan.get("more", "").split()) < 4:
        raise Bad('a flagship from scratch starts 3 and keeps the best at 3M (Allen, 2026-12-31): seeds = [1, 2, 3] and keep_best_at = 3_000_000. Only one on purpose: more = "why one is enough here"')
    if len(runs) <= FIRST_SEEDS or all(k in (had or {}) for x in n.values() for k in x):
        return
    if not had:
        raise Bad(f"[arms.{a}] {len(runs)} seeds: a new test starts with {FIRST_SEEDS} an arm (Allen, 2026-12-31). If `bfu judge` then says CAN'T TELL and the answer matters, add seeds to this same plan: finished runs stay")
    if len(plan.get("more", "").split()) < 4:
        raise Bad(f'[arms.{a}] more than {FIRST_SEEDS} seeds: say what `bfu judge` said and why the answer matters: more = "L85 +5.1, margin 8.0: close, and it decides the recipe"')
    if len(runs) > MOST_SEEDS:
        raise Bad(f"[arms.{a}] {len(runs)} seeds: {MOST_SEEDS} an arm at most. What {MOST_SEEDS} cannot show is too small to matter now")


def as_it_was(plan: dict, was: dict, ready: list[str]) -> list[str]:
    """A plan that goes on gives its new runs the opponents and settings that its finished ones had -> what its file says differently by now. 2027-01-02: between WALL and DOOR of one plan five nets and
    other shares came into league.toml, and DOOR would have met another league than the runs it is compared with"""
    if odd := [f"{k} {was.get(k)} and now {plan.get(k)}" for k in ("steps", "stop_at") if was.get(k) != plan.get(k)]:
        raise Bad(f"{', '.join(ready)} finished with {'; '.join(odd)}: that cannot be compared. Take another name for the new length")
    other = set()
    for n, r in plan["runs"].items():
        o = was["runs"].get(n) or next((x for x in was["runs"].values() if x["arm"] == r["arm"]), None)
        if not o:
            continue  # a new arm: compare() says what it has different
        mine = [*o["args"][:o["args"].index("--seed") + 1], str(r["seed"]), *o["args"][o["args"].index("--seed") + 2:]]
        name = lambda pool: {k.rsplit("/", 1)[-1]: w for k, w in pool.items()}
        other |= ({"its opponents"} if set(name(o["pool"])) != set(name(r["pool"])) else set()) | {k for k in {*o["env"], *r["env"]} - {"INIT"} if str(o["env"].get(k)) != str(r["env"].get(k))}
        a, b = (_there().flags(x) for x in (mine, r["args"]))
        other |= {k for k in {*a, *b} if a.get(k) != b.get(k)}
        r.update(env=dict(o["env"]), pool=dict(o["pool"]), args=mine)
    return sorted(other)


def compare(plan: dict, args: dict[str, dict]) -> list[str]:
    """What differs between the arms, as lines. Raises when that is not the test, or nothing."""
    T = _there()
    one = {a: next(n for n, r in plan["runs"].items() if r["arm"] == a) for a in plan["arms"]}

    def full(n: str) -> dict:
        f = {k: v for k, v in args[n]["flags"].items() if k not in T.APART - {"--init"} and not ("--pool" in plan["test"] and k in ("--pool-ckpts", "--pool-weights", "--pool-family")) and not ("--pool-split" in plan["test"] and k in ("--pool-groups", "--pool-family"))}
        f.update({k: str(v) for k, v in plan["runs"][n]["env"].items() if k.startswith("ALLEN_") or "--ent" not in f and k != "INIT"})  # without xs.sh's answer: its settings by their own names
        return {**f, "--init": str(plan["runs"][n]["env"].get("INIT", "")), "--pool": ", ".join(sorted(f"{k.rsplit('/', 1)[-1]}*{w:g}" for k, w in plan["runs"][n]["pool"].items()))}
    first, out = plan["arms"][0], []
    for a in plan["arms"][1:]:
        x, y = full(one[first]), full(one[a])
        d = sorted(k for k in {*x, *y} if x.get(k) != y.get(k))
        if not d:
            raise Bad(f"{first} and {a} would train with exactly the same settings: there is nothing to compare")
        if odd := [k for k in d if k not in plan["test"] and k.startswith(("--", "ALLEN_"))]:
            raise Bad(f"{a} differs from {first} in more than the test {plan['test']}: " + "; ".join(f"{k}: {x.get(k, 'not there')} / {y.get(k, 'not there')}" for k in odd))
        out += [f"  {a} against {first}: {k} {y.get(k, 'not there') or 'on'} instead of {x.get(k, 'not there') or 'on'}" for k in d]
    return out


def start(a) -> int:
    plan, t0 = read_plan(a.plan), time.time()
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    here_is = Path(r.stdout.strip()) if r.returncode == 0 else ROOT
    if here_is.resolve() != ROOT.resolve() and (here_is / "allen_bot").is_dir():  # an older worktree, and the `bfu` of another one: that one's code would train
        raise Bad(f"this folder has no bfu of its own, and its code is what you want to train: git merge origin/policy/allen/rl first ({here_is})")
    m, folder = plan["where"], f"~/src/bfu-{plan['name']}"
    say = lambda s: print(f"{time.time() - t0:4.0f} s  {s}", flush=True)
    first_look(plan)
    if dirty := git("status", "--porcelain", "-uno", "--", "allen_bot", "sim_core"):
        raise Bad(f"commit first, the machine gets the last commit:\n{dirty}")
    try:
        git("fetch", "-q", "origin", "policy/allen/rl")
        if n := int(git("rev-list", "--count", "HEAD..origin/policy/allen/rl")):
            say(f"note: your code is {n} commits behind policy/allen/rl")
    except Bad:
        pass
    R = ask_all("report")
    r = R[m]
    if not isinstance(r, dict):
        raise Bad(r)
    sys.path.insert(0, str(HERE))
    import bfu_move
    if x := bfu_move.sooner({**plan, **_there().size_of(plan)}, R, sys.modules[__name__]):
        say(f"note: {x} (where = \"{MACHINES[m == 'pc']}\" in the plan, or `bfu move {plan['name']}` later)")
    if r["empty"]:
        raise Bad(f"the laptop is without its charger, at {r['battery']}%: it trains only above 50%")
    if r["disk_gb"] < _there().queue().DISK_LEAST:
        raise Bad(f"only {r['disk_gb']} GB left on the {m}{r.get('disk_at') or ''}: make room first, a full disk ends every training there")
    if r["battery"] is not None:
        say(f"note: the laptop is without its charger, at {r['battery']}%. At 50% it pauses until the charger is back; full load takes about 1% in 1.3 min")
    local = {k: k.split(":", 1)[-1] if k.startswith(("past:", m + ":")) else k for x in plan["runs"].values() for k in [*x["pool"], str(x["env"].get("INIT", ""))]}
    if plan["keep_best_at"] or any("/.bfu/league/" in k for x in plan["runs"].values() for k in x["pool"]):
        _league().sync(m, sys.modules[__name__], say)
    paths = {q for q in (re.sub(rf"^{m}:", "", q) for q in local.values()) if re.match(r"(~|/).*\.(pt|npz)$", q)}
    if paths and (gone := text(on(m, "\n".join(f"test -e {q} || echo '{q}'" for q in sorted(paths)))).split()):
        raise Bad(f"not on the {m}: {', '.join(gone)}. A net of the other machine gets its name in front: {MACHINES[m == 'pc']}:{gone[0]}")
    old = next((p for p in r["plans"] if p["name"] == plan["name"]), None)
    far = R[MACHINES[m == "pc"]]  # a machine that does not answer may have it running
    if old and "(bfu move)" in (old.get("say") or "") and (not isinstance(far, dict) or any(p["name"] == plan["name"] and p["alive"] for p in far["plans"])):
        raise Bad(f"{plan['name']} {old['say']}: it goes on there. To start it again there, write where = \"{MACHINES[m == 'pc']}\" into the plan")
    if old and old["alive"]:
        raise Bad(f"the plan {plan['name']} is running there already: {old['state']}, {old['say']}")
    few_seeds(plan, (old.get("runs") or {}) if old else None)
    seen = text(on(m, f'cd {folder} 2>/dev/null || exit; echo there; for x in {" ".join(plan["runs"])}; do [ -f runs/xs/$x/final.pt ] && [ ! -f runs/xs/$x/STOPPED.txt ] && echo $x; done')).split()
    exists, ready = bool(seen), seen[1:]
    if exists and not old:
        raise Bad(f"{folder} exists on the {m} and is not from a plan: take another name")
    plan["commit"] = git("rev-parse", "--short", "HEAD")
    if exists and ready and old.get("commit") != plan["commit"]:
        say(f"goes on in {folder} with its code of {old['commit']}, as {', '.join(ready)} finished on that. For the new code take another name")
        plan["commit"] = old["commit"]
        sys.path.insert(0, str(HERE))
        import bfu_speedup
        old["alive"] = True  # it will train again: a plan that was done did not get the speedups that came since, and without them nothing starts
        if f"bfu-{plan['name']}" in bfu_speedup.bring(m, r, sys.modules[__name__], say):
            raise Bad(f"{folder} could not get the newest speedups (see above), so its new runs would be stopped as old code: take another name, with all the seeds in it")
        if other := as_it_was(plan, json.loads(fetch(m, f"{folder}/plan.json")), ready):
            say(f"its new runs get what {', '.join(ready)} had, and not what the plan would bring today: {', '.join(other)}")
    else:
        say(f"{folder} on the {m} gets {plan['commit']}")
        sys.path.insert(0, str(HERE))
        import bfu_speedup
        bfu_speedup.bring(m, r, sys.modules[__name__], say)  # first: once the machine has seen this code's speedups, older code does not start any more
        if not old:  # the folder is this plan's from now on
            put(m, f"~/.bfu_runs/{plan['name']}.json", json.dumps(dict(name=plan["name"], why=plan["why"], state="checked", say="made, not started", runs={}, commit=plan["commit"], arms=plan["arms"])).encode())
        sync = subprocess.run([bash(), "allen_bot/pcsync.sh", f"bfu-{plan['name']}", "sim"] if m == "pc" else [bash(), "allen_bot/macsync.sh", f"bfu-{plan['name']}"], cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env={**os.environ, "SAME_FOLDER": "1"})
        o = (sync.stdout + sync.stderr).replace("\0", "")
        if sync.returncode or not fit(o):
            raise Bad(f"the folder is not fit to train in:\n{o.strip()[-900:]}")
    copied: dict[tuple[str, str], str] = {}

    def here(s: str) -> str:
        """pc:~/a.pt -> its path on the machine that trains; copied there if it is not"""
        def one(x: re.Match) -> str:
            if x.group(1) == m:
                return x.group(2)
            if x.groups() not in copied:
                b = fetch(x.group(1), x.group(2))
                p = x.group(2).split("/")
                name = p[-2] if p[-1].startswith("final.") else p[-1].rsplit(".", 1)[0]
                copied[x.groups()] = f"{folder}/n/{name}_{hashlib.sha256(b).hexdigest()[:8]}.{p[-1].rsplit('.', 1)[1]}"
                put(m, copied[x.groups()], b)
                say(f"copied {x.group(0)}")
            return copied[x.groups()]
        return NET.sub(one, s)
    for x in plan["runs"].values():
        x["pool"] = {here(k): w for k, w in x["pool"].items()}
        if x["env"].get("INIT"):
            x["env"]["INIT"] = here(x["env"]["INIT"])
    if plan["score"]:
        plan["score"]["vs"] = here(plan["score"]["vs"])
    put(m, f"{folder}/plan.json", json.dumps(plan, indent=1).encode())
    act = f"cd {folder} && source {VENV[m]}/bin/activate"
    q = on(m, f"{act} && python -I allen_bot/bfu_there.py args plan.json", t=300)
    try:
        args = json.loads(text(q).strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise Bad(f"could not work out the settings: {(text(q) + q.stderr.decode(errors='replace'))[-600:]}") from None
    if bad := [f"{n}: " + ("not on the " + m + ": " + ", ".join(x["missing"]) if x["missing"] else x["error"]) for n, x in args.items() if x["missing"] or x["error"]]:
        raise Bad("\n".join(bad))
    one = args[next(iter(args))]["flags"]
    say(f"{len(plan['runs'])} runs of {plan['steps'] / 1e6:g}M" + (f", each ends at {plan['stop_at'] / 1e6:g}M" if plan["stop_at"] else "") + f", {len(one.get('--pool-ckpts', '').split())} opponents. All of them: "
        + " ".join(f"{k} {v}".strip() for k, v in one.items() if k not in ("--pool-ckpts", "--pool-weights", "--out", "--seed", "--total", "--stop-at", *plan["test"])))
    for line in compare(plan, args):
        say(line.strip())
    if a.check:
        say("checked, and nothing started (--check)")
        return 0
    _jobs().planned(plan)
    run = f"{VENV[m]}/bin/python -I allen_bot/bfu_there.py run plan.json"
    on(m, f"cd {folder} && mkdir -p out && " + (f"(setsid nohup {run} > out/plan.log 2>&1 < /dev/null &)" if m == "pc" else f"(nohup caffeinate -is {run} > out/plan.log 2>&1 < /dev/null &)") + "; sleep 1")
    say("first a look at every arm, then a short trial of every kind of settings")
    return until_trains(plan, m, a.minutes, say)


def until_trains(plan: dict, m: str, minutes: float, say) -> int:
    """0 as soon as the steps of one of the plan's runs go up"""
    end, seen, told = time.time() + 60 * minutes, {}, ""
    last = "nothing heard of the plan yet"
    while time.time() < end:
        time.sleep(8)
        try:
            r = there(m, "report")
        except Bad as e:
            last = str(e)
            continue
        p = next((p for p in r["plans"] if p["name"] == plan["name"]), None)
        if not p or p["state"] == "checked":
            continue
        if p["state"] == "failed" or not p["alive"] and p["state"] != "done":
            print(f"NOT STARTED: {p.get('say') or 'its runner is gone, see out/plan.log'}")
            return 1
        mine = [x for x in r["runs"] if x["name"] in plan["runs"] and x["folder"] == f"bfu-{plan['name']}"]
        up = [x for x in mine if x["state"] == "trains" and x["step"] > seen.get(x["name"], 10**12)]
        if up or p["state"] in ("scores", "done"):
            print("STARTED: " + "; ".join(line(x) for x in mine) if up else f"the runs are done already: {p['say']}")
            print(f"next: bfu wait {plan['name']} (in the background), then bfu judge {plan['name']}, and for Allen's page: bfu result {plan['name']} good|bad|unclear \"what came out, in plain words\"")
            return 0
        seen.update({x["name"]: x["step"] for x in mine if x["state"] == "trains"})
        last = "; ".join(line(x) for x in mine) or f"{p['state']}: {p['say']}"
        if last.split(",")[0] != told:
            told = last.split(",")[0]
            say(last)
    print(f"NOT TRAINING YET after {minutes:g} min, it is still in line. {last}\nbfu status shows when it begins")
    return 3


# -------------------------------------------------------------------------------------------------------------- status
def clock(t: float) -> str:
    return time.strftime("%H:%M" if t - time.time() < 72000 else "%a %H:%M", time.localtime(t))


def line(x: dict) -> str:
    s = f"{x['name']} {x['state']}"
    if x["state"] == "trains":
        s = f"{x['name']} " + ("is HALTED" if x.get("halted") else "trains") + (f", {x['step'] / 1e6:.2f} of {x['total'] / 1e6:g}M, {x['sps']:,}/s" if x["step"] else ", loading")
    hung = f", hung and went on by itself at {', '.join(x['hung'])}" if x.get("hung") else ""
    return s + (f", done {clock(x['ends'])}" if x.get("ends") and x["total"] else "") + hung + (f" ({x['why']})" if x.get("why") else "")


def show(m: str, r: dict, hours: float) -> str:
    now = time.time()
    head = f"{m.upper():7s} " + ", ".join(x for x in (f"{r['free_gb']} GB free" if r["free_gb"] is not None else "", "" if not r["mac"] else "on its charger" if r["battery"] is None else f"on battery, {r['battery']}% (trainings pause at 50%)",
                                                            f"{r['disk_gb']} GB disk", f"game open in {r['game']} page{'s' * (r['game'] != 1)}" if r.get("game") else "") if x)
    head += "\n  " + ", ".join(f"{k} {v}" + (f" ({more})" if more else "") for k, v, _, more in _jobs().usage(r)) + (f"; everything done about {clock(r['ends'])}" if r.get("ends") else "")
    out = [head] + [f"  LOOK    {x}" for x in r["look"]]
    long_ago = [x for x in r["runs"] if x.get("halted") and now - x["since"] > 86400]
    order = {"trains": 0, "is checked": 1, "waits for its check": 2, "waits": 3}
    for x in sorted((x for x in r["runs"] if x not in long_ago), key=lambda x: order.get(x["state"], 9)):
        out.append(f"  {line(x):s}   [{x['folder']}]")
    if long_ago:
        out.append("  halted for days, on purpose: " + ", ".join(x["name"] for x in long_ago))
    if not r["runs"]:
        out.append("  nothing trains and nothing waits")
    for p in r["plans"]:
        if p["alive"] or now - p["at"] < hours * 3600:
            runs = p.get("runs") or {}
            out.append(f"  plan {p['name']}: {p['state']}, {sum(x['state'] == 'done' for x in runs.values())} of {len(runs)} runs done{', ' + str(sum(x['state'] == 'cut' for x in runs.values())) + ' cut' if any(x['state'] == 'cut' for x in runs.values()) else ''}. {p.get('say') or ''}" + (f"; done about {clock(p['ends'])}" if p.get("ends") else ""))
    good = [x for x in r["ended"] if x["ok"] and not x["name"].startswith(("TRY_", "SM"))]
    if good:
        out.append(f"  finished in the last {hours:g} h: " + ", ".join(f"{x['name']} {time.strftime('%H:%M', time.localtime(x['at']))}" for x in good[-8:]) + (f" and {len(good) - 8} more" if len(good) > 8 else ""))
    if early := [x for x in good if x.get("early") and now - x["at"] < 4 * 3600]:
        out.append("  ended early, on purpose: " + "; ".join(f"{x['name']} {x['early'][:110]}" for x in early[-6:]))
    if bad := [x for x in good if x["check"] and now - x["at"] < 4 * 3600]:
        out.append("  their checks say: " + " / ".join(f"{x['name']}: {re.sub(r'/[^ :]*/', '', x['check'])[:100]}" for x in bad[-3:]))
    if jobs := [j for j in r["jobs"] if j["rc"] not in ("0", "runs")]:
        out.append("  jobs that ended badly: " + ", ".join(f"{j['name']} ({'no exit code' if j['rc'] == 'gone' else 'exit ' + j['rc']} {time.strftime('%H:%M', time.localtime(j['at']))})" for j in sorted(jobs, key=lambda j: j["at"])[-5:]))
    return "\n".join(out)


def ask_all(*args: str) -> dict:
    def one(m):
        try:
            return there(m, *args)
        except Bad as e:
            return str(e)
    with cf.ThreadPoolExecutor() as ex:
        return dict(zip(MACHINES, ex.map(one, MACHINES)))


def status(a) -> int:
    seen = _jobs().look(sys.modules[__name__], a.hours)
    r = seen["machines"]
    if a.json:
        print(json.dumps(r, indent=1))
        return 0
    print(time.strftime("%H:%M"), "\n" + "\n\n".join(show(m, x, a.hours) if isinstance(x, dict) else f"{m.upper():7s} {x}" for m, x in r.items()))
    for j in seen["jobs"].values():
        if j["state"] == "later":
            print(f"\nLINED UP: plan {j['id']} on the {j['machine']}, {len(j['runs'])} runs of {j['size'] / 1e6:g}M, starts after {j['after']}")
    sys.path.insert(0, str(HERE))
    import bfu_move
    if x := bfu_move.hint(r, sys.modules[__name__]):
        print(f"\nROOM: {x}")
    if isinstance(r.get("laptop"), dict):
        import bfu_play
        print("\n" + bfu_play.behind(sys.modules[__name__])[1])
    import bfu_limit
    if x := os.name == "nt" and bfu_limit.says(time.time()):
        print("\n" + x)
    return 0


def find_plan(name: str) -> tuple[str, dict]:
    """On both machines (stopped on one, started on the other: scratchstyle, D294): the one that goes, else the one that did not fail."""
    r = ask_all("report")
    got = [(m, {**p, "look": x["look"], "all": x["runs"]}) for m, x in r.items() if isinstance(x, dict) for p in x["plans"] if p["name"] == name]
    if got:
        return min(got, key=lambda g: (g[1]["state"] == "failed", g[1]["state"] != "done" and not g[1].get("alive")))
    raise Bad(f"no plan {name} on " + ", ".join(m if isinstance(x, dict) else f"the {m} ({x})" for m, x in r.items()))


def wait(a) -> int:
    m, p = find_plan(a.plan)
    end, away = time.time() + 60 * a.minutes, 0
    while time.time() < end:
        if p["state"] == "done":
            print(f"DONE: {a.plan}, {p['say']}")
            return 0
        if p["state"] == "failed" or not p["alive"]:
            print(f"WRONG: {a.plan}: " + (p["say"] if p["state"] == "failed" else f"its runner is gone, it was at: {p['state']}, {p['say']}"))
            return 1
        stuck = [x for x in p["look"] if any(n in x for n in p["runs"])]
        if stuck:
            print("LOOK: " + "; ".join(stuck))
            return 1
        time.sleep(20)
        try:
            r = there(m, "report")
            p, away = {**next(x for x in r["plans"] if x["name"] == a.plan), "look": r["look"]}, 0
        except (Bad, StopIteration) as e:
            away += 1
            if away == 30:
                print(f"note, for 10 min: {e}", flush=True)
    print(f"the time is over: {a.plan} is at {p['state']}, {p['say']}")
    return 3


STYLE = r"""cd {folder} && source {venv}/bin/activate || exit 1
export PYTHONPATH=. OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
P=$(python3 -I allen_bot/trainq.py take check style_{run} --pid $$ --total 0); [[ $P =~ ^[1-9]$ ]] || P=4; [ {procs} = 0 ] || P={procs}
trap 'python3 -I allen_bot/trainq.py give check --pid $$ > /dev/null' EXIT
S=$(ls runs/xs/{run}/ckpt_*M.pt 2>/dev/null | sort -V); mkdir -p out n
python -W ignore -m allen_bot.avgnet n/{run}_mean.pt $(echo $S | tr ' ' '\n' | tail -3 | head -2) runs/xs/{run}/final.pt > /dev/null || exit 1  # the mean of the last ones, as everywhere
python -W ignore -m allen_bot.boxes $P out/style_{run}.json {parent} $S runs/xs/{run}/final.pt n/{run}_mean.pt 2>&1 | grep -v ^ALLEN_
B=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["pick"] or "")' out/style_{run}.json) || exit 1
[ -z "$B" ] || {{ cp "$B" n/{run}_kept.pt; echo "kept: {m}:{folder}/n/{run}_kept.pt"; }}"""


def style(a) -> int:
    m, p = find_plan(a.plan)
    folder = f"~/src/bfu-{a.plan}"
    plan = json.loads(text(on(m, f"cat {folder}/plan.json")))
    left = 0
    there_ = set(text(on(m, f"cd {folder} && ls -d runs/xs/*/final.pt out/style_*.json 2>/dev/null; true")).split())  # a training still going has no final.pt; a second call goes on with the rest
    ripe = {n: r for n, r in plan["runs"].items() if f"runs/xs/{n}/final.pt" in there_ and f"out/style_{n}.json" not in there_}
    done, young = (sum(f(n) in there_ for n in plan["runs"]) for f in (lambda n: f"out/style_{n}.json", lambda n: f"runs/xs/{n}/final.pt"))
    print(f"{len(ripe)} to look at now, {done} looked at before, {len(plan['runs']) - young} still in training", flush=True)
    parent = {n: r["env"].get("INIT") for n, r in ripe.items()}
    if none := [n for n, x in parent.items() if not x]:
        raise Bad(f"{none[0]} began from nothing: it has no parent whose style it could keep")

    def look(n: str) -> str:
        try:
            return text(on(m, STYLE.format(folder=folder, venv=VENV[m], run=n, parent=parent[n], m=m, procs=a.procs), t=7200)).strip()
        except (Bad, subprocess.TimeoutExpired) as e:
            return f"not measured: {e}"
    with cf.ThreadPoolExecutor(1 if a.procs else 4) as X:  # trainq.py says how many of them may go
        for n, o in zip(ripe, X.map(look, ripe)):
            print(f"\n{n}, from {parent[n].split('/')[-1]}\n{o}", flush=True)
            left += "PICK" not in o
    if left:
        raise Bad(f"{left} of {len(ripe)} could not be measured")
    return 0


def stop(a) -> int:
    m, _ = find_plan(a.plan)
    print(there(m, "stop", a.plan))
    return 0


# --------------------------------------------------------------------------------------------------------------- judge
LUCK, LUCK_ONE, LUCK_DF = 1.9, 3.2, 36  # points between two trainings with the same settings, beyond the luck of the rounds: the mean of three opponents, one opponent (66 runs of 30 kinds, PC and laptop, December 2026)
OUTSIDE = {"Ammar", "Chiraag", "Ian"}  # they were measured on these
LEAGUE = 4.1, 9.0, 4  # against bots of our league: 2 to 10 points, another number in every test (D284, D288), so it counts little and the runs at hand say the rest


def t95(df: float) -> float:
    """Two-sided 95% of Student's t (Cornish-Fisher, good to .01 from 5 on)"""
    z = 1.959964
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2) + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)


def verdict(old: list[dict], new: list[dict], luck: float = LUCK, sure: int = LUCK_DF) -> tuple[float, float]:
    """(gap, margin) in points of two arms; a net is {opponent: (share won, rounds)}"""
    def look(nets):
        w = [100 * sum(x for x, _ in n.values()) / len(n) for n in nets]
        rounds = [1e4 * sum(max(x * (1 - x), .01) / k for x, k in n.values()) / len(n) ** 2 for n in nets]
        mean = sum(w) / len(w)
        return mean, sum(rounds) / len(rounds), sum((x - mean) ** 2 for x in w), len(w)
    (a, ra, sa, na), (b, rb, sb, nb) = look(old), look(new)
    df = na + nb - 2
    seen = max(0.0, (sa + sb) / df - (ra + rb) / 2) if df else 0.0
    var = (sure * luck**2 + df * seen) / (sure + df)  # what December's pairs say and what these runs say, by their numbers
    return b - a, t95(sure + df) * math.sqrt((var + ra) / na + (var + rb) / nb)


def table(S: dict[str, dict], arms: dict[str, list[str]]) -> str:
    """S: "NET vs OPPONENT" -> win, rounds, first. The first arm is what the others are compared with."""
    nets: dict[str, dict[str, dict]] = {}
    for k, v in S.items():
        n, o = k.replace("Self-play A", "Ian").split(" vs ", 1)  # what Ian's bot calls itself
        nets.setdefault(n, {})[o] = v
    want = [n for ns in arms.values() for n in ns]
    if miss := [n for n in want if n not in nets]:
        raise Bad(f"no scores of {', '.join(miss)}; there are: {', '.join(nets)}")
    opp = list(nets[want[0]])
    for n in want:
        if set(nets[n]) != set(opp):
            raise Bad(f"not the same exam: {want[0]} played {', '.join(opp)}, {n} played {', '.join(nets[n])}")
        if odd := [o for o in opp if (nets[n][o]["rounds"], nets[n][o].get("first")) != (nets[want[0]][o]["rounds"], nets[want[0]][o].get("first"))]:
            raise Bad(f"not the same rounds: {want[0]} and {n} against {odd[0]}")
    w0, w1 = max(9, *map(len, want), *(len(a) + 9 for a in arms)), max(9, *map(len, opp))
    row = lambda name, cells: f"{name:{w0}s} " + " ".join(f"{c:>{w1}s}" for c in cells)
    out = [row("% won", [*opp, "ALL"])]
    get = lambda ns: [{o: (nets[n][o]["win"], nets[n][o]["rounds"]) for o in opp} for n in ns]
    for arm, ns in arms.items():
        for n in ns:
            out.append(row(n, [f"{100 * nets[n][o]['win']:.0f}" for o in opp] + [f"{100 * sum(nets[n][o]['win'] for o in opp) / len(opp):.1f}"]))
        if len(ns) > 1:
            out.append(row(f"= {arm}", [f"{100 * sum(nets[n][o]['win'] for n in ns) / len(ns):.0f}" for o in opp] + [f"{100 * sum(nets[n][o]['win'] for n in ns for o in opp) / len(opp) / len(ns):.1f}"]))
    first, *rest = arms
    all_, one, sure = (LUCK, LUCK_ONE, LUCK_DF) if set(opp) <= OUTSIDE else LEAGUE
    for arm in rest:
        x, y = get(arms[first]), get(arms[arm])
        each = [verdict([{o: n[o]} for n in x], [{o: n[o]} for n in y], one, sure) for o in opp]
        gap, pm = verdict(x, y, all_ if len(opp) > 1 else one, sure)
        out.append(row(f"{arm} - {first}", [f"{g:+.0f} ±{e:.0f}" for g, e in each] + [f"{gap:+.1f} ±{pm:.1f}"]))
        word = "CAN'T TELL" if abs(gap) <= pm else "BETTER" if gap > 0 else "WORSE"
        n = min(len(x), len(y))
        more = ""
        if word == "CAN'T TELL":
            need = next((k for k in range(n + 1, 40) if verdict((x * k)[:k], (y * k)[:k], all_ if len(opp) > 1 else one, sure)[1] < max(abs(gap), 2)), None)
            more = f" With this many runs only a gap above {pm:.1f} would show" + (f"; for one of {max(abs(gap), 2):.1f} it takes about {need} runs of each" if need else "") + "."
            if n < MOST_SEEDS:
                more += (f" Does the answer change what we do? Then add seeds to the same plan, up to {max(need, n + 1)} an arm; else leave it." if need and need <= MOST_SEEDS else f" That is more than {MOST_SEEDS} an arm: leave it, or ask with a stronger change.")
        out.append(f"{word}: {arm} is {gap:+.1f} points against {first}, margin ±{pm:.1f} ({len(x)} against {len(y)} runs).{more}")
        if word == "CAN'T TELL" and (o := [f"{o} {g:+.0f} ±{e:.0f}" for o, (g, e) in zip(opp, each) if abs(g) > e]):
            out.append(f"  One opponent alone stands out ({', '.join(o)}): of {len(opp)} columns one does so by luck now and then. A reason for a new test, not a result.")
    return "\n".join(out)


def judge(a) -> int:
    S, arms, notes = {}, {}, []
    if a.plan:
        m, p = find_plan(a.plan)
        if not p.get("scores"):
            raise Bad(f"{a.plan} has no scores yet: {p['state']}, {p['say']}")
        S.update(there(m, "scores", p["scores"]))
        arms = {x: [n for n, r in p["runs"].items() if r["arm"] == x and r["state"] != "cut"] for x in p["arms"]}
        cut = {x: [n for n, r in p["runs"].items() if r["arm"] == x and r["state"] == "cut"] for x in p["arms"]}
        notes += [f"WORSE: all {len(c)} runs of {x} were cut early: {p['runs'][c[0]]['why']}" if not arms[x] else f"CAREFUL: {len(c)} of {len(c) + len(arms[x])} runs of {x} were cut as clearly worse ({', '.join(c)}): the others alone make {x} look better than it is" for x, c in cut.items() if c]
        if not arms[p["arms"][0]]:
            raise Bad(f"every run of {p['arms'][0]}, which the others are compared with, was cut. " + " ".join(notes))
        arms = {x: n for x, n in arms.items() if n}
        notes.append(p["why"])
        notes += [f"differs in training only by: " + ", ".join(f"{k} {v[1]} instead of {v[0]}" for k, v in d.items()) for d in (p.get("differs") or {}).values()]
    for f in a.score:
        if not (x := re.fullmatch(r"(pc|laptop):(.+)", f)):
            raise Bad(f"--score {f}: say where it is, pc:~/... or laptop:~/...")
        for k, v in there(x.group(1), "scores", x.group(2)).items():
            if k in S and S[k] != v:
                raise Bad(f"{k} is in two score files with different numbers")
            S[k] = v
    for x in a.arm:
        k, _, v = x.partition("=")
        arms[k] = v.split(",")
    if not arms:
        raise Bad("which nets? --arm old=ALW_1 --arm new=ALN_1,ALN_2. There are: " + ", ".join(sorted({k.split(" vs ")[0] for k in S})))
    if a.arm:
        notes.append("the settings of these trainings were not compared: is it a fair test?")
    print("\n".join([*notes, table(S, arms)]))
    return 0


# ----------------------------------------------------------------------------------------------------------------- log
def log(a) -> int:
    """The next free D number, taken for good. Sessions kept writing the same number at the same time (three times on the evening of 2026-12-30)."""
    f = Path(os.environ.get("BFU_RUNS") or Path.home() / ".bfu_runs") / "log_numbers.json"
    f.parent.mkdir(exist_ok=True)
    git("fetch", "-q", "origin", "policy/allen/rl")
    top = lambda t: max((int(x) for x in re.findall(r"^## D(\d+)", t, re.M)), default=0)
    pushed, mine = top(git("show", "origin/policy/allen/rl:allen_bot/DESIGN_LOG.md")), top((HERE / "DESIGN_LOG.md").read_text(encoding="utf-8"))
    lock = f.with_suffix(".lock")
    for _ in range(100):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except FileExistsError:
            if time.time() - lock.stat().st_mtime > 30:
                lock.unlink(missing_ok=True)
            time.sleep(.1)
    else:
        raise Bad(f"{lock} stays locked")
    try:
        taken = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        n = max(pushed, mine, *map(int, taken), 0) + 1
        taken[str(n)] = dict(title=a.title, at=time.strftime("%Y-%m-%d %H:%M"), by=str(ROOT))
        f.write_text(json.dumps(taken, indent=1), encoding="utf-8")
    finally:
        lock.unlink(missing_ok=True)
    print(f"## D{n} ({time.strftime('%Y-%m-%d')}): {a.title}")
    return 0


def main(argv: list[str]) -> int:
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    if not argv or argv[0] in ("help", "-h", "--help"):
        print(HELP.get(argv[1], __doc__) if len(argv) > 1 else __doc__)
        return 0
    if len(argv) > 1 and argv[1] in ("-h", "--help"):
        print(HELP.get(argv[0], __doc__))
        return 0
    ap = argparse.ArgumentParser(prog="bfu")
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("start")
    p.add_argument("plan")
    p.add_argument("--check", action="store_true")
    p.add_argument("--minutes", type=float, default=15)
    p = sub.add_parser("status")
    p.add_argument("--json", action="store_true")
    p.add_argument("--hours", type=float, default=24)
    p = sub.add_parser("wait")
    p.add_argument("plan")
    p.add_argument("--minutes", type=float, default=600)
    p = sub.add_parser("stop")
    p.add_argument("plan")
    p = sub.add_parser("move")
    p.add_argument("plan")
    p.add_argument("to", nargs="?", choices=MACHINES)
    p.add_argument("--check", action="store_true")
    p.add_argument("--minutes", type=float, default=10)
    p = sub.add_parser("judge")
    p.add_argument("plan", nargs="?")
    p.add_argument("--score", action="append", default=[])
    p.add_argument("--arm", action="append", default=[])
    p = sub.add_parser("play")
    p.add_argument("net", nargs="?")
    p.add_argument("--on", choices=MACHINES, default="laptop")
    p.add_argument("--as", dest="name")
    p.add_argument("--character", default="carrot")
    p.add_argument("--no-open", action="store_true")
    p.add_argument("--no-pause", action="store_true")
    p.add_argument("--no-register", action="store_true", help="only try the bot")
    p.add_argument("--done", action="store_true")
    p = sub.add_parser("add")
    p.add_argument("bots", nargs="+")
    p.add_argument("--on", choices=MACHINES, default="laptop")
    p.add_argument("--character", default="carrot")
    p = sub.add_parser("game")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("league")
    p.add_argument("what", nargs="?", choices=("show", "add", "stages"), default="show")
    p.add_argument("net", nargs="?")
    p.add_argument("--box")
    p.add_argument("--gen", type=int, default=0)
    p.add_argument("--win", type=float)
    p.add_argument("--flagship", action="store_true")
    p.add_argument("--replaces")
    p.add_argument("--of")
    p.add_argument("--at", type=int)
    p.add_argument("--why")
    p = sub.add_parser("style")
    p.add_argument("plan")
    p.add_argument("--procs", type=int, default=0, help="this many processes, on a machine where nothing trains (0: what the line says)")
    p = sub.add_parser("speedup")
    p.add_argument("--on", choices=MACHINES)
    p.add_argument("--folder", default="")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("test")
    p.add_argument("names", nargs="*")
    p.add_argument("-k", default="")
    p.add_argument("--all", action="store_true")
    p.add_argument("--full", action="store_true", help="all the words of a test that fails")
    p.add_argument("--on", choices=MACHINES)
    p = sub.add_parser("run")
    p.add_argument("--on", choices=MACHINES)
    p.add_argument("script")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p = sub.add_parser("board")
    p.add_argument("--open", action="store_true")
    p.add_argument("--loop", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("limit")
    p.add_argument("what", nargs="?", choices=("on", "off"))
    p = sub.add_parser("result")
    p.add_argument("job")
    p.add_argument("verdict", choices=("good", "bad", "unclear", "info"))
    p.add_argument("answer")
    p.add_argument("--score", action="append", default=[])
    p.add_argument("--title", default="")
    p.add_argument("--about", default="")
    p = sub.add_parser("later")
    p.add_argument("plan")
    p.add_argument("--after", default="")
    p.add_argument("--drop", action="store_true")
    p = sub.add_parser("log")
    p.add_argument("title")
    a = ap.parse_args(argv)
    try:
        if a.do == "limit":
            sys.path.insert(0, str(HERE))
            import bfu_limit
            return bfu_limit.limit(a, sys.modules[__name__])
        if a.do in ("board", "result", "later"):
            return (_board().board if a.do == "board" else getattr(_jobs(), a.do))(a, sys.modules[__name__])
        try:
            _board().ensure()
        except Exception as e:  # noqa: BLE001  the page is never a reason not to train
            print(f"note: Allen's page is not looked after: {type(e).__name__}: {e}", file=sys.stderr)
        if a.do == "play":
            sys.path.insert(0, str(HERE))
            import bfu_play
            return bfu_play.play(a, sys.modules[__name__])
        if a.do == "add":
            sys.path.insert(0, str(HERE))
            import bfu_play
            return bfu_play.add(a, sys.modules[__name__])
        if a.do == "game":
            sys.path.insert(0, str(HERE))
            import bfu_play
            return bfu_play.game(a, sys.modules[__name__])
        if a.do == "league":
            return _league().main(a, sys.modules[__name__])
        if a.do == "speedup":
            sys.path.insert(0, str(HERE))
            import bfu_speedup
            return bfu_speedup.main(a, sys.modules[__name__])
        if a.do == "move":
            sys.path.insert(0, str(HERE))
            import bfu_move
            return bfu_move.move(a, sys.modules[__name__])
        if a.do in ("test", "run"):
            sys.path.insert(0, str(HERE))
            import bfu_test
            return bfu_test.main(a, sys.modules[__name__])
        return dict(style=style, start=start, status=status, wait=wait, stop=stop, judge=judge, log=log)[a.do](a)
    except Bad as e:
        print(f"{'NOT STARTED' if a.do in ('start', 'play') else 'bfu'}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
