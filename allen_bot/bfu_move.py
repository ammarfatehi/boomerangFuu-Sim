"""`bfu move PLAN [pc|laptop]`: a plan that waits on a full machine goes on at the other one. Between Dec 31 and Jan 1 one of the two machines had nothing to do for 7 of 24 hours, while plans waited at
the other (Speed 39).

The code stays that of the plan, with the newest speedups; its runs, what was picked and its scores go along, and every unfinished run goes on from its last saved state (resume.pt, every million steps).
As long as possible the old machine keeps working: first the other one gets the code and the nets, and the files that exist. Only then the plan stops here, what changed since is copied, and it goes on
there. If that last part breaks, it goes on where it was."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time

SKIP = "! -name 'preflight*' ! -name 'watch.log' ! -name '.going'"  # what nobody needs again
LEFT = "LEFT"  # a folder with this file in it is an old or a half copy: the plan lives elsewhere


def argv(m: str, cmd: str) -> list[str]:
    return ["wsl.exe", "--", "bash", "-c", cmd] if m == "pc" else ["ssh", "-o", "ConnectTimeout=12", "-o", "BatchMode=yes", "laptop", cmd]


def sums(m: str, folder: str, B) -> dict[str, tuple[int, str]]:
    """file -> its size and time of the last change, of all that goes along"""
    o = B.text(B.on(m, f"cd {folder} && for d in runs/xs out n nets; do [ -d $d ] && find $d -type f {SKIP}; done | tr '\\n' '\\0' | "
                       "if stat -c %s . > /dev/null 2>&1; then xargs -0 stat -c '%s %Y %n'; else xargs -0 stat -f '%z %m %N'; fi", t=60))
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
    if live:  # a run saves its state every million steps: right after that nothing is lost
        say(f"waits until {' and '.join(live)} saved {'its' if len(live) == 1 else 'their'} state, 5 minutes at most")
        was, end, left = sums(m, folder, B), time.time() + 300, {f"runs/xs/{n}/resume.pt" for n in live}
        while left and time.time() < end:
            time.sleep(5)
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


def hint(R: dict, B) -> str:
    """For `bfu status`: does a machine stand still while a plan waits at the other?"""
    for m, o in ((m, o) for m in B.MACHINES for o in B.MACHINES if m != o):
        r, x = R.get(m), R.get(o)
        busy = lambda r: [y for y in r["runs"] if not (y.get("halted") and time.time() - y["since"] > 86400)]  # halted for days: on purpose
        if not isinstance(r, dict) or not isinstance(x, dict) or r["empty"] or r.get("game") or busy(r) or any(p["alive"] for p in r["plans"]):
            continue
        full = {y["folder"] for y in x["runs"] if y["state"] == "trains"}
        wait = {y["folder"] for y in x["runs"] if y["state"] != "trains"}
        for p in sorted((p for p in x["plans"] if p["alive"] and p["state"] == "runs" and f"bfu-{p['name']}" in wait), key=lambda p: f"bfu-{p['name']}" in full):
            if len(full | {f"bfu-{p['name']}"}) > 1:  # the other keeps something to do
                return f"the {m} has nothing to do, and {p['name']} waits on the {o}: bfu move {p['name']}"
    return ""
