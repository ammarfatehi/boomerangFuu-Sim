"""`bfu move PLAN [pc|laptop]`: a plan that waits on a full machine goes on at the other one. Between Dec 31 and Jan 1 one of the two machines had nothing to do for 7 of 24 hours, while plans waited at
the other (D301).

The code stays that of the plan, with the newest speedups; its runs, what was picked and its scores go along, and every unfinished run goes on from its last saved state (resume.pt, every million steps).
As long as possible the old machine keeps working: first the other one gets the code and the nets, and the files that exist. Only then the plan stops here, what changed since is copied, and it goes on
there. If that last part breaks, it goes on where it was."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time

SKIP = "! -name 'preflight*' ! -name 'watch.log' ! -name '.going' ! -name save_now"  # what nobody needs again
LEFT = "LEFT"  # a folder with this file in it is an old or a half copy: the plan lives elsewhere


def argv(m: str, cmd: str) -> list[str]:
    return ["wsl.exe", "--", "bash", "-c", cmd] if m == "pc" else ["ssh", "-o", "ConnectTimeout=12", "-o", "BatchMode=yes", "laptop", cmd]


def sums(m: str, folder: str, B) -> dict[str, tuple[int, str]]:
    """file -> its size and time of the last change, of all that goes along"""
    o = B.text(B.on(m, f"cd {folder} && for d in runs/xs out n nets; do [ -d $d ] && find $d -type f {SKIP}; done | tr '\\n' '\\0' | "
                       "if stat -c %s . > /dev/null 2>&1; then xargs -0 stat -c '%s %.9Y %n'; else xargs -0 stat -f '%z %Fm %N'; fi", t=60))
    return {x[2]: (int(x[0]), x[1]) for x in (l.split(" ", 2) for l in o.splitlines()) if len(x) == 3}


def carry(m: str, to: str, folder: str, files: list[str], B) -> None:
    """From one machine to the other, through this PC: they do not know each other"""
    if bad := [f for f in files if re.search(r"[^\w./+-]", f)]:
        raise B.Bad(f"odd file names: {bad[:3]}")
    if not files:
        return
    B.put(m, f"{folder}/out/.going", ("\n".join(files) + "\n").encode())
    a = subprocess.Popen(argv(m, f"cd {folder} && COPYFILE_DISABLE=1 tar cf - -T out/.going"), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    b = subprocess.run(argv(to, f"mkdir -p {folder} && cd {folder} && tar xpf -"), stdin=a.stdout, capture_output=True, timeout=1800)
    a.stdout.close()
    a.wait(60)
    if b.returncode:
        raise B.Bad(f"the files did not reach the {to}: {b.stderr.decode(errors='replace')[-200:]}")


def differ(m: str, to: str, folder: str, files: list[str], B) -> list[str]:
    """The files that are not the same on both, by their sums"""
    def one(x):
        o = B.text(B.on(x, f"cd {folder} && if command -v sha256sum > /dev/null; then xargs sha256sum; else xargs shasum -a 256; fi <<'FILES'\n" + "\n".join(files) + "\nFILES", t=300))
        return dict(reversed(l.split("  ", 1)) for l in o.splitlines() if "  " in l)
    x, y = one(m), one(to)
    return [f for f in files if not x.get(f) or x.get(f) != y.get(f)]


def code_to(to: str, name: str, code: str, B) -> None:
    sync = subprocess.run([B.bash(), "allen_bot/pcsync.sh", f"bfu-{name}", "sim"] if to == "pc" else [B.bash(), "allen_bot/macsync.sh", f"bfu-{name}"], cwd=B.ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env={**os.environ, "SAME_FOLDER": "1", "AT": code, "NOTE": "0"})
    o = (sync.stdout + sync.stderr).replace("\0", "")
    if sync.returncode or not B.fit(o):
        raise B.Bad(f"the folder on the {to} is not fit to train in, nothing was stopped:\n{o.strip()[-700:]}")


def runner(m: str, folder: str, B) -> None:
    """As `bfu start` does it"""
    run = f"{B.VENV[m]}/bin/python -I allen_bot/bfu_there.py run plan.json"
    B.on(m, f"cd {folder} && mkdir -p out && " + (f"(setsid nohup {run} >> out/plan.log 2>&1 < /dev/null &)" if m == "pc" else f"(nohup caffeinate -is {run} >> out/plan.log 2>&1 < /dev/null &)") + "; sleep 1")


def goes_on(plan: dict, have: dict) -> dict:
    """The plan as the other machine gets it: a run with a saved state and no end goes on from that state. `have`: the files that go along"""
    plan = json.loads(json.dumps(plan))
    for n, r in plan["runs"].items():
        if f"runs/xs/{n}/resume.pt" in have and f"runs/xs/{n}/final.pt" not in have:
            r["env"]["RESUME"] = 1
    return plan


def why_not(p: dict, plan: dict, m: str, to: str) -> str:
    """What speaks against it, or "" """
    if m == to:
        return f"it is on the {to} already"
    if p["state"] == "done":
        return "it is done"
    if p["alive"] and p["state"] not in ("runs",):
        return f"it is at: {p['state']}, {p['say']}. That is over in some minutes, then again"
    if to == "pc" and (big := [n for n, r in plan["runs"].items() if int(r["env"].get("ENVS", 384)) > 768]):
        return f"{big[0]} has more than 768 games, too many for the PC's memory"
    return ""


def move(a, B) -> int:
    t0 = time.time()
    say = lambda s: print(f"{time.time() - t0:4.0f} s  {s}", flush=True)
    m, p = B.find_plan(a.plan)
    to, folder = a.to or ("pc" if m == "laptop" else "laptop"), f"~/src/bfu-{a.plan}"
    plan = json.loads(B.fetch(m, f"{folder}/plan.json"))
    if no := why_not(p, plan, m, to):
        raise B.Bad(f"{a.plan} stays on the {m}: {no}")
    far = B.there(to, "report")
    if far["empty"]:
        raise B.Bad(f"the laptop is without its charger, at {far['battery']}%: it trains only above 50%")
    if "runs" in (is_there := B.text(B.on(to, f"cd {folder} 2>/dev/null && ls")).split()) and LEFT not in is_there:
        raise B.Bad(f"{folder} exists on the {to} already, with runs in it: look what they are")
    name = B.text(B.on(m, f"cat {folder}/allen_bot/COMMIT")).strip()
    base, *has = name.split("+")
    import bfu_speedup as S
    known = S.speedups(B.ROOT)
    try:
        code = S.with_speedups(B.ROOT, base, [known[int(x)] for x in has])
    except (ValueError, KeyError) as e:
        raise B.Bad(f"its code of {name} cannot be put together here: {e}") from None
    mine = {k.split(":", 1)[-1] if k.startswith("past:") else k for r in plan["runs"].values() for k in [*r["pool"], str(r["env"].get("INIT", ""))]}
    nets = sorted(k for k in mine if re.match(r"(~|/).*\.(pt|npz)$", k) and not k.startswith(f"{folder}/"))
    if odd := [k for k in nets if k.startswith("/")]:
        raise B.Bad(f"the plan names nets by a path that only the {m} has: {odd[0]}")
    B._league().sync(to, B, say)
    gone = B.text(B.on(to, "\n".join(f"test -e {q} || echo '{q}'" for q in nets) or "true")).split()
    say(f"the {to} gets the code of {name}" + ("" if a.check else f"; {a.plan} keeps working on the {m} meanwhile"))
    if a.check:
        say(f"checked, and nothing moved (--check); {len(gone)} nets are missing there and would be copied")
        return 0
    for q in gone:
        B.put(to, q, B.fetch(m, q))
    if LEFT in is_there:
        B.on(to, f"mv {folder} {folder}.old$(date +%s)")
    B.put(to, f"{folder}/{LEFT}", b"on its way here")
    code_to(to, a.plan, code, B)
    B.put(to, f"{folder}/allen_bot/COMMIT", name.encode())
    first = sums(m, folder, B)
    say(f"copies {len(first)} files, {sum(x for x, _ in first.values()) / 1e6:.0f} MB")
    carry(m, to, folder, sorted(f for f in first if not f.endswith((".log", ".jsonl"))), B)  # those go on growing
    far["plans"] = [{**p, "alive": True}]
    far["runs"] = []
    if bad := S.bring(to, far, B, say):
        raise B.Bad(f"{bad[0]} could not get the newest speedups there, nothing was stopped")
    live = [x["name"] for x in B.there(m, "report")["runs"] if x["folder"] == f"bfu-{a.plan}" and x["state"] == "trains" and x["name"] in plan["runs"]]
    if live:  # what a run did since it saved, it does again on the other side: 829,440 steps of SH_1 in the first real move, when it was only waited for the save of every million steps
        say(f"asks {' and '.join(live)} to save {'its' if len(live) == 1 else 'their'} state now; one that began before Speed 39 does not hear it and saves every million steps: 5 minutes at most")
        was, end, left = sums(m, folder, B), time.time() + 300, {f"runs/xs/{n}/resume.pt" for n in live}
        B.on(m, f"cd {folder} && touch {' '.join(f'runs/xs/{n}/save_now' for n in live)}")
        while left and time.time() < end:
            time.sleep(1)
            now = sums(m, folder, B)
            left = {f for f in left if now.get(f) == was.get(f)}
    say(B.there(m, "stop", a.plan))
    try:
        now = sums(m, folder, B)
        carry(m, to, folder, sorted(f for f, v in now.items() if first.get(f) != v or f.endswith((".log", ".jsonl"))), B)
        if bad := differ(m, to, folder, sorted(now), B):
            raise B.Bad(f"not the same on both machines: {', '.join(bad[:4])}")
        new = {**goes_on(plan, now), "where": to}
        B.put(to, f"{folder}/plan.json", json.dumps(new, indent=1).encode())
        old = json.loads(B.fetch(m, f"~/.bfu_runs/{a.plan}.json"))
        runner(to, folder, B)
        time.sleep(4)
        if not any(x["name"] == a.plan and x["alive"] for x in B.there(to, "report")["plans"]):
            raise B.Bad(f"its runner does not go on the {to}, see out/plan.log there")
    except (B.Bad, subprocess.SubprocessError, OSError, ValueError) as e:
        B.there(to, "stop", a.plan)
        B.on(to, f"mv ~/.bfu_runs/{a.plan}.json {folder}/status.json")
        B.put(m, f"{folder}/plan.json", json.dumps(goes_on(plan, sums(m, folder, B)), indent=1).encode())
        runner(m, folder, B)
        raise B.Bad(f"{e}\nit goes on where it was, on the {m}") from None
    B.on(to, f"mv {folder}/{LEFT} {folder}/out/came_from_{m}")
    B.put(m, f"{folder}/{LEFT}", f"went to the {to}".encode())
    B.put(m, f"~/.bfu_runs/{a.plan}.json", json.dumps({**old, "state": "failed", "say": f"went to the {to} by hand (bfu move)"}).encode())
    say(f"{a.plan} is on the {to} now")
    return B.until_trains(new, to, a.minutes, say)


# steps/s of one training: alone on the machine, and beside another one. Whole league, code of Speed 37 and 38, 2027-01-01. Each number says where it is from; a guess is called one.
# 1x: our usual net; 4x: the flagships' net; 4x512 and 4x256: that one with minibatches of 512 and 256.
RATE = {"pc": {"1x": (6400, 6500),  # real runs, middle of 5-minute pieces; alone no faster than beside another
               "4x": (9500, 6200),  # L300_12 with Speed 40 on the main 3 maps; with a copy of itself beside it 6,400 and 6,110, 90 s
               "4x512": (5300, 4200),  # a guess between its neighbours; real runs, two at once
               "4x256": (3300, 2700)},  # real runs
        "laptop": {"1x": (6700, 5800),  # real runs
                   "4x": (5400, 4000),  # real runs
                   "4x512": (3360, 2570),  # short test; real runs
                   "4x256": (2250, 1700)}}  # short tests
HOT = 0.45  # of that is left while the laptop slows itself down (D313): SAME3_11 and 12 made 1,575 to 1,780 each, two such nets 3,500 to 4,000 when it is cool
MOVING = 240  # s: what a move costs
WORTH = 15  # min that it has to gain


def takes(m: str, runs: list[tuple[float, str]], hot=None) -> float:
    """s until these runs, (steps left, kind), are through on machine m, two at a time in this order. hot: what its report says under that name"""
    t, now, wait = 0.0, [], list(runs)
    while now or wait:
        while wait and len(now) < 2:
            now.append(wait.pop(0))
        v = [RATE[m][k][len(now) - 1] * (HOT if hot else 1) for _, k in now]
        dt = min(n / x for (n, _), x in zip(now, v))
        t += dt
        now = [(n - x * dt, k) for (n, k), x in zip(now, v) if n - x * dt > 1]
    return t


def left(p: dict) -> list[tuple[float, str]]:
    """What a plan of a report (or a new one) has still to train, in its order"""
    kind, runs = p.get("kind") or "1x", p.get("now")
    if runs is None:
        size, out = p.get("stop_at") or p["steps"], []
        todo = [p.get("keep_best_at") or size] * len(p["runs"])
    else:
        go = sorted((x for x in runs.values() if x["state"] in ("trains", "waits")), key=lambda x: x["state"] != "trains")
        todo, size = [max(0, x["size"] - x["step"]) for x in go], p["size"]
    if (at := p.get("keep_best_at")) and (runs is None or all(r.get("size") for r in p["runs"].values())):  # the best of them still have the rest of their way before them
        todo += [max(0, size - at)] * (p.get("keep_best") or 1)
    return [(n, kind) for n in todo if n > 0]


def line_of(r: dict) -> list[tuple[float, str]]:
    """All that one machine has still to train: what trains first"""
    plans = [left(p) for p in r["plans"] if p["alive"]]
    ours = {f"bfu-{p['name']}" for p in r["plans"] if p["alive"]}
    alone = [(max(0, x["total"] - x["step"]), "1x") for x in r["runs"] if x["folder"] not in ours and not x.get("halted") and x["total"] > x["step"]]
    return alone + [x for p in plans for x in p]


def ready(r) -> bool:
    return isinstance(r, dict) and not r.get("empty") and not r.get("game")


def hint(R: dict, B) -> str:
    """For `bfu status`: does a machine have room while plans wait at the other, and which of them should go over?"""
    best = (0.0, "")
    for m in B.MACHINES:
        o = B.MACHINES[m == "pc"]
        r, x = R.get(m), R.get(o)
        if not ready(r) or not isinstance(x, dict):
            continue
        here, there = line_of(r), line_of(x)
        if len(here) > 1 or len(there) < 3:  # both places taken, or nobody waits
            continue
        now = max(takes(m, here, r.get("hot")), takes(o, there, x.get("hot")))
        for p in x["plans"]:
            if not p["alive"] or p["state"] != "runs" or not left(p) or m == "pc" and p.get("envs", 0) > 768:
                continue
            rest = line_of({**x, "plans": [y for y in x["plans"] if y is not p], "runs": [y for y in x["runs"] if y["folder"] != f"bfu-{p['name']}"]})
            then = max(takes(m, here + left(p), r.get("hot")) + MOVING, takes(o, rest, x.get("hot")))
            best = max(best, (now - then, f"the {m} has room, the {o} has more than it can train: with  bfu move {p['name']}  all would be trained in about {then / 60:.0f} min instead of {now / 60:.0f}"))
    return best[1] if best[0] > WORTH * 60 else ""


def sooner(plan: dict, R: dict, B) -> str:
    """For `bfu start`: would this plan be through much earlier on the other machine?"""
    m = plan["where"]
    o = B.MACHINES[m == "pc"]
    if not ready(R.get(o)) or not ready(R.get(m)) or o == "pc" and plan.get("envs", 0) > 768:
        return ""
    here, there = (takes(x, line_of(R[x]) + left({**plan, "now": None}), R[x].get("hot")) for x in (m, o))
    return f"on the {o} this plan would be trained in about {there / 60:.0f} min, here in {here / 60:.0f}" if here - there > WORTH * 60 else ""
