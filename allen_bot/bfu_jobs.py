"""The one list of all jobs, on both machines. Whoever shows a job, a speed or an end takes it from look() here: the page for Allen (bfu_board.py), `bfu status`, state.json.

  trainq.py      the line of one machine: whose turn it is, how fast a run is (pace), when each is through (play)
  bfu_there.py   `report`: one machine as it is now. Its runs and plans, speed, processor, graphics card, memory
  bfu_jobs.py    both machines together, with the titles, descriptions and answers (words.json), and what was finished before

A job is a plan; with metas = true in the plan each arm is one. Everything lies in ~/.bfu_runs/board/ on this PC."""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
from pathlib import Path

WORD = {"good": "Worked", "bad": "Didn't work", "unclear": "Can't tell", "info": "Done"}


def home() -> Path:
    return Path(os.environ.get("BFU_RUNS") or Path.home() / ".bfu_runs") / "board"


def load(f: Path) -> dict:
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(f: Path, d) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}")
    tmp.write_text(d if isinstance(d, str) else json.dumps(d, indent=1), encoding="utf-8")
    for i in range(20):  # Windows refuses while somebody reads it
        try:
            return os.replace(tmp, f)
        except PermissionError:
            time.sleep(.05 * (i + 1))
    tmp.unlink(missing_ok=True)


@contextlib.contextmanager
def alone(name: str):
    f = home() / f"{name}.lock"
    f.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(100):
        try:
            os.close(os.open(f, os.O_CREAT | os.O_EXCL))
            break
        except (FileExistsError, PermissionError):
            with contextlib.suppress(OSError):
                if time.time() - f.stat().st_mtime > 30:
                    f.unlink()
            time.sleep(.1)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            f.unlink()


def words(job: str, **k) -> None:
    with alone("words"):
        w = load(home() / "words.json")
        w[job] = {**w.get(job, {}), **k}
        save(home() / "words.json", w)


def planned(plan: dict) -> None:
    """What `bfu start` knows about a plan, in the words for Allen"""
    words(plan["name"], title=plan["title"], about=plan["about"], metas=plan["metas"], arms=plan["says"], size=plan["stop_at"] or plan["steps"])


def later(a, bfu) -> int:
    """`bfu later`: a plan that starts when something else is over. Allen saw an empty line while 15 bots and a test waited in the heads of two sessions (2027-01-01)"""
    if a.drop:
        name = Path(a.plan).stem
        if not load(home() / "words.json").get(name, {}).get("later"):
            raise bfu.Bad(f"{name} is not lined up")
        words(name, later=None)
        print(f"{name} is not lined up any more")
        return 0
    if len(a.after.split()) < 2:
        raise bfu.Bad('say what it waits for, in plain words for Allen: --after "the 300M training"')
    plan = bfu.read_plan(a.plan)
    bfu.first_look(plan)
    planned(plan)
    words(plan["name"], later=dict(after=a.after, machine=plan["where"], at=time.time(), runs={n: r["arm"] for n, r in plan["runs"].items()}))
    print(f"{plan['name']} is lined up on Allen's page, after {a.after}. Nothing starts by itself: bfu start {a.plan} when it is time, then it leaves that list")
    return 0


def lined_up(J: dict, W: dict) -> dict:
    """What `bfu later` put there and nobody has started since"""
    begun = {k.split("/")[0] for k, j in J.items() if j["state"] != "hidden"}
    return {k: dict(id=k, machine=w["later"]["machine"], state="later", why="", ends="", note="", size=w.get("size", 0), speed=0, eta=None, at=w["later"]["at"], scores=None, S=None, after=w["later"]["after"], title=w.get("title") or k,
                    about=w.get("about", ""), says=w.get("arms") or {}, verdict=None, answer="", arms=list(dict.fromkeys(w["later"]["runs"].values())),
                    runs=[dict(name=n, arm=a, state="later", step=0, sps=0, win=None, ends=None, why="") for n, a in w["later"]["runs"].items()])
            for k, w in W.items() if w.get("later") and k not in begun}


# ---------------------------------------------------------------------------------------------------------------- jobs
def one(m: str, p: dict, w: dict, names: list[str], arm: str = "") -> dict:
    """A plan, or one arm of it. Its runs come from the machine as they are (`forecast` in bfu_there.py)"""
    runs = [{**{k: p["now"][n][k] for k in ("name", "state", "step", "sps", "win", "ends")}, "arm": p["runs"][n].get("arm", ""), "why": p["runs"][n].get("why", "")} for n in names]
    has = lambda *s: any(x["state"] in s for x in runs)
    ends, note = "", ""
    if arm and runs and all(x["state"] in ("done", "cut", "failed") for x in runs):
        state = "problem" if has("failed") else "done"
        ends = "" if state == "done" else runs[0]["why"]
    elif p["state"] == "done":
        state = "done"
    elif p["state"] == "failed":
        hand = "by hand" in (p.get("say") or "")
        state = "done" if hand and has("done") and not arm else "hidden" if hand else "problem"
        ends = "stopped early" if hand else p.get("say") or ""
    elif p["state"] == "checked":
        state = "hidden"
    elif not p["alive"]:
        state, ends = "problem", f"it ended without a word, at: {p['state']}"
    else:
        state = "running" if has("trains", "last check") or p["state"] in ("trial", "scores") else "waiting"
        note = {"trial": "a short trial first", "scores": "playing its test rounds"}.get(p["state"], "paused" if has("paused") else "")
    eta = (max([x["ends"] for x in runs if x["ends"]], default=None) if arm else p["ends"]) if state in ("running", "waiting") else None
    left = sum(x["state"] not in ("done", "cut", "failed") for x in p["now"].values())
    rest = dict(left=left, eta=p["ends"]) if arm and state == "done" and p["alive"] and p["state"] != "done" else None  # trained, but its plan is not over: the bots of a plan are judged together
    return dict(id=p["name"] + (f"/{arm}" if arm else ""), rest=rest, machine=m, state=state, why=p.get("why") or "", ends=ends, note=note, size=p["size"] or w.get("size") or 0, speed=sum(x["sps"] for x in runs), eta=eta, runs=runs,
                at=p["at"], scores=None if arm else p.get("scores"), arms=[arm] if arm else p.get("arms") or [])


def jobs(reports: dict, W: dict, old: dict, now: float) -> dict:
    """{id: job}. A machine that does not answer keeps its jobs as they were seen last."""
    out = {}
    for m, r in reports.items():
        if not isinstance(r, dict):
            out.update({k: {**j, "speed": 0, "unseen": j.get("unseen") or now} for k, j in old.items() if j["machine"] == m and j["state"] in ("running", "waiting")})
            continue
        new = []
        for p in r["plans"]:
            w = W.get(p["name"], {})
            groups = {a: [n for n, x in p["runs"].items() if x.get("arm") == a] for a in p.get("arms") or []} if w.get("metas") else {"": list(p["runs"] or {})}
            new += [one(m, p, w, ns, a) for a, ns in groups.items() if ns or not a]
        ours = {f"bfu-{p['name']}" for p in r["plans"]}
        for x in r["runs"]:  # started without a plan
            if x["folder"] not in ours and not x["name"].startswith("TRY_") and not (x.get("halted") and now - x["since"] > 86400):
                s = "trains" if x["state"] == "trains" else "waits"
                new.append(dict(id=f"run {x['name']}", machine=m, state="running" if s == "trains" else "waiting", why="", ends="", note="", size=x["total"], speed=x["sps"], eta=x.get("ends"), at=now, scores=None, arms=[],
                                runs=[dict(name=x["name"], arm="", state=s, step=x["step"], sps=x["sps"], win=None, ends=x.get("ends"), why="")]))
        for j in new:
            if j["id"] not in out or out[j["id"]]["at"] < j["at"]:
                out[j["id"]] = j
    for k, j in old.items():  # what was finished stays, also when the machine forgets it
        if k not in out and j["state"] == "done":
            out[k] = j
    for k, j in out.items():
        if j["state"] == "done":
            j["at"] = old[k]["at"] if k in old and old[k]["state"] == "done" else j["at"]
            j["S"] = j.get("S") or (old.get(k) or {}).get("S")
    return out


def finished(J: dict, W: dict) -> dict:
    """Answers put in: a job somebody gave an answer is done, also one without a plan"""
    out = {}
    for k in {*J, *(k for k, w in W.items() if w.get("verdict"))}:
        w = W.get(k, {})
        j = dict(J.get(k) or dict(id=k, machine="", state="done", why="", ends="", note="", size=w.get("size", 0), speed=0, eta=None, runs=[], at=w.get("told", 0), scores=None, arms=[]))
        if w.get("verdict") and j["state"] in ("problem", "hidden"):
            j["state"], j["ends"] = "done", ""
        up = W.get(k.split("/")[0], {}) if "/" in k else {}
        a = (up.get("arms") or {}).get(k.split("/")[-1]) or {}
        plan, _, arm = k.partition("/")
        j["title"] = w.get("title") or a.get("title") or (f"{up.get('title') or plan}: {arm}" if arm else k.replace("run ", ""))
        j["about"] = w.get("about") or a.get("about") or up.get("about") or j["why"] or "Started by hand, without a description"
        j["says"], j["verdict"], j["answer"] = w.get("arms") or {}, w.get("verdict"), w.get("answer", "")
        if arm and not j["verdict"] and j["state"] == "done" and up.get("verdict"):  # told for the whole plan only: 45 bots stood there as "not judged yet" (Allen, 2027-01-01)
            j["verdict"], j["answer"] = "info", "Judged together with its group: " + up.get("answer", "")
        if w.get("told"):
            j["at"] = min(j["at"] or w["told"], w["told"])
        j["S"] = w.get("S") or j.get("S")
        if j["state"] != "hidden" and not w.get("hide"):
            out[k] = j
    return {**out, **lined_up(out, W)}


# ------------------------------------------------------------------------------------------------------- the one state
def look(bfu, hours: float = 30) -> dict:
    """Asks both machines and puts everything together. The page, `bfu status` and state.json are all this:
    {at, machines: {pc, laptop: its report, or why there is none}, jobs: {id: job}}"""
    R = bfu.ask_all("report", str(hours))
    if any(not isinstance(r, dict) for r in R.values()):  # one lost connection is no sleeping laptop
        time.sleep(3)
        R = {**bfu.ask_all("report", str(hours)), **{m: r for m, r in R.items() if isinstance(r, dict)}}
    now = time.time()
    if os.name == "nt" and isinstance(R.get("pc"), dict):  # WSL sees only itself: the whole PC is measured here
        u = R["pc"]["use"]
        whole = there().busy(home() / "use.json", see_gpu=False)["cpu"]
        if whole is not None:
            u.update(trainings=u["cpu"], cpu=max(whole, u["cpu"] or 0))
    with alone("state"):
        old, W = load(home() / "state.json") or load(home() / "jobs.json"), load(home() / "words.json")
        J = jobs(R, W, old.get("raw") or old.get("jobs") or {}, now)
        save(home() / "state.json", dict(at=now, machines=R, raw=J))
    for k, w in W.items():  # scores somebody named with the answer
        for x in w.get("files", []) if w.get("verdict") else []:
            if x not in w.get("got", []) and isinstance(R.get(x[0]), dict):
                with contextlib.suppress(bfu.Bad):
                    words(k, S={**load(home() / "words.json")[k].get("S", {}), **bfu.there(x[0], "scores", x[1])}, got=[*w.get("got", []), x])
    new = False
    for j in J.values():
        if j["state"] == "done" and j.get("scores") and not j.get("S") and isinstance(R.get(j["machine"]), dict):
            with contextlib.suppress(bfu.Bad):
                j["S"], new = bfu.there(j["machine"], "scores", j["scores"]), True
    if new:
        with alone("state"):
            save(home() / "state.json", dict(at=now, machines=R, raw=J))
    return dict(at=now, machines=R, jobs=finished(J, load(home() / "words.json")))


def there():
    import bfu_there
    return bfu_there


def usage(r: dict) -> list[tuple[str, str, int | None, str]]:
    """[(what, value, % of it, a word more)] of a machine: its speed, processor, graphics card, memory"""
    u, out = r["use"], [("Speed", f"{r['speed']:,} steps/s", None, "")]
    if u["cpu"] is not None:
        other = u["cpu"] - u.get("trainings", u["cpu"])
        out.append(("CPU", f"{u['cpu']}%", u["cpu"], f"{other}% is not from training" if other >= 10 else ""))
    if u["gpu"] is not None:
        out.append(("GPU", f"{u['gpu']}%", u["gpu"], ""))
    if u["memory"]:
        a, b = u["memory"]
        out.append(("Memory", f"{a:.0f} of {b:.0f} GB", round(100 * a / b), ""))
    return out


def result(a, bfu) -> int:
    W, J = load(home() / "words.json"), load(home() / "state.json").get("raw", {})
    if a.job not in W and a.job not in J and not a.title:
        raise bfu.Bad(f"no job {a.job}. There are: {', '.join(sorted({*W, *J}))}. For one that never was a plan add --title and --about")
    if len(a.answer.split()) < 4:
        raise bfu.Bad("the answer is one or two plain sentences: what came out, and what it means")
    if bad := [x for x in a.score if not re.fullmatch(r"(pc|laptop):.+\.json", x)]:
        raise bfu.Bad(f"--score {bad[0]}: say where it is, pc:~/... or laptop:~/...json")
    k = dict(verdict=a.verdict, answer=a.answer, told=time.time())
    if a.score:
        k.update(files=[x.split(":", 1) for x in a.score], got=[], S={})
    k.update({x: getattr(a, x) for x in ("title", "about") if getattr(a, x)})
    words(a.job, **k)
    print(f"{a.job}: {WORD[a.verdict]}. On the page within a minute")
    return 0
