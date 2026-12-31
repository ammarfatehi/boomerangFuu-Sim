"""The page with all jobs (Allen, 2026-12-31: "just something extremely simple i can view to just track what are all the jobs in queue, ongoing, and done [...] make it super simple and reliable").

  bfu board                 writes it now, says where it is, and sees to it that it stays fresh; --open shows it on the laptop
  bfu result JOB good|bad|unclear "one or two plain sentences"     the answer of a job, shown when Allen opens it     (bfu help result)

One file: bfu-jobs.html in the home folder of the laptop, and ~/.bfu_runs/board/ on this PC. No server: a small process on this PC asks both machines once a minute and writes the file anew.
Every bfu command looks whether that process lives and starts it again if not, so it comes back after a restart of the PC. If it stands still, the page itself says so in red.
What it knows: `report` of both machines (bfu_there.py), and words.json: the title and description `bfu start` asks for, and the answers. A job is a plan; with metas = true in the plan each arm is one."""
from __future__ import annotations

import ast
import contextlib
import html
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

EVERY, STALE, KEEP = 60, 300, 300  # s between two looks, s until a silent process counts as gone, finished jobs that stay on the page
SPEED = {"pc": 4500, "laptop": 6500}  # steps/s of one training while two run, until one was seen
CHECKS, EXAM = 90, 10  # s a run needs beside its steps; rounds/s of an exam. Both rough
SLOTS = 2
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
    n = len(plan["runs"])
    words(plan["name"], title=plan["title"], about=plan["about"], metas=plan["metas"], arms=plan["says"], size=plan["stop_at"] or plan["steps"],
          exam=len(plan["score"]["vs"].split(",")) * plan["score"]["rounds"] * n if plan["score"] else 0)


# ---------------------------------------------------------------------------------------------------------------- jobs
def when(r: dict, plans: dict, now: float, speed: float) -> dict[tuple[str, str], float]:
    """(folder, run) -> when it is through, by playing the line of trainq.py forward: two at a time, short ones first, folders take turns"""
    out, busy, line = {}, [], []
    for x in r["runs"]:
        k = (x["folder"], x["name"])
        size = plans.get(k, x["total"]) or x["total"]
        if x["state"] == "trains":
            if not x.get("halted"):
                out[k] = now + max(0, size - x["step"]) / (x["sps"] or speed) + CHECKS
                busy.append((out[k], x["folder"]))
        elif size and x["step"] >= .98 * size:
            out[k] = now + CHECKS  # trained, its last check is still to come
        else:
            line.append((size > 1_000_000, not x.get("first"), x.get("asked", now), k, size))
    there = {k for k in out} | {x[3] for x in line}
    line += [(True, True, now + i, k, s) for i, (k, s) in enumerate(plans.items()) if k not in there]  # a plan that is still at its trial
    while line:
        busy.sort()
        at = now
        while len(busy) >= SLOTS:
            at = max(now, busy.pop(0)[0])
        x = min(line, key=lambda x: (*x[:2], sum(f == x[3][0] for _, f in busy), x[2]))
        line.remove(x)
        out[x[3]] = at + x[4] / speed + CHECKS
        busy.append((out[x[3]], x[3][0]))
    return out


def one(m: str, p: dict, r: dict, w: dict, now: float, names: list[str], arm: str = "") -> dict:
    """A plan, or one arm of it"""
    folder = f"bfu-{p['name']}"
    size = p.get("stop_at") or p.get("steps") or w.get("size") or 0
    live = {x["name"]: x for x in r["runs"] if x["folder"] == folder}
    runs = []
    for n in names:
        q, x, (step, win) = p["runs"][n], live.get(n), (p.get("now") or {}).get(n) or (0, None)
        s = q["state"]
        if s not in ("done", "cut", "failed"):
            step = max(step, x["step"] if x else 0)
            s = "stopped" if not p["alive"] else "waits" if not x else ("paused" if x.get("halted") else "trains") if x["state"] == "trains" else "last check" if size and step >= .98 * size else "waits"
        runs.append(dict(name=n, arm=q.get("arm", ""), state=s, step=size if s == "done" else step, win=win, why=q.get("why", "")))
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
    return dict(id=p["name"] + (f"/{arm}" if arm else ""), machine=m, state=state, why=p.get("why") or "", ends=ends, note=note, size=size, runs=runs, at=p["at"], scores=None if arm else p.get("scores"), arms=[arm] if arm else p.get("arms") or [])


def jobs(reports: dict, W: dict, old: dict, now: float, speeds: dict | None = None) -> dict:
    """{id: job}. A machine that does not answer keeps its jobs as they were seen last."""
    speeds, out = {**SPEED, **(speeds or {})}, {}
    for m, r in reports.items():
        if not isinstance(r, dict):
            out.update({k: {**j, "unseen": j.get("unseen") or now} for k, j in old.items() if j["machine"] == m and j["state"] in ("running", "waiting")})
            continue
        new, sizes = [], {}
        for p in r["plans"]:
            w = W.get(p["name"], {})
            groups = {a: [n for n, x in p["runs"].items() if x.get("arm") == a] for a in p.get("arms") or []} if w.get("metas") else {"": list(p["runs"] or {})}
            js = [one(m, p, r, w, now, ns, a) for a, ns in groups.items() if ns or not a]
            new += js
            if p["alive"]:
                sizes.update({(f"bfu-{p['name']}", x["name"]): j["size"] for j in js for x in j["runs"] if x["state"] not in ("done", "cut", "failed")})
        ours = {f"bfu-{p['name']}" for p in r["plans"]}
        for x in r["runs"]:  # started without a plan
            if x["folder"] not in ours and not x["name"].startswith("TRY_") and not (x.get("halted") and now - x["since"] > 86400):
                new.append(dict(id=f"run {x['name']}", machine=m, state="running" if x["state"] == "trains" else "waiting", why="", ends="", note="", size=x["total"], at=now, scores=None, arms=[],
                                runs=[dict(name=x["name"], arm="", state="trains" if x["state"] == "trains" else "waits", step=x["step"], win=None, why="", folder=x["folder"])]))
        ends = when(r, sizes, now, speeds[m])
        for j in new:
            if j["state"] in ("running", "waiting"):
                f = f"bfu-{j['id'].split('/')[0]}"
                t = [ends.get((x.get("folder") or f, x["name"])) for x in j["runs"] if x["state"] not in ("done", "cut", "failed")]
                t = [x for x in t if x]
                exam = W.get(j["id"], {}).get("exam", 0) / EXAM
                j["eta"] = (max(t) if t else now) + exam if t or exam else None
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
        j = dict(J.get(k) or dict(id=k, machine="", state="done", why="", ends="", note="", size=w.get("size", 0), runs=[], at=w.get("told", 0), scores=None, arms=[]))
        if w.get("verdict") and j["state"] in ("problem", "hidden"):
            j["state"], j["ends"] = "done", ""
        up = W.get(k.split("/")[0], {}) if "/" in k else {}
        a = (up.get("arms") or {}).get(k.split("/")[-1]) or {}
        plan, _, arm = k.partition("/")
        j["title"] = w.get("title") or a.get("title") or (f"{up.get('title') or plan}: {arm}" if arm else k.replace("run ", ""))
        j["about"] = w.get("about") or a.get("about") or up.get("about") or j["why"] or "Started by hand, without a description"
        j["says"], j["verdict"], j["answer"] = w.get("arms") or {}, w.get("verdict"), w.get("answer", "")
        if w.get("told"):
            j["at"] = min(j["at"] or w["told"], w["told"])
        if j["state"] != "hidden" and not w.get("hide"):
            out[k] = j
    return out


# ---------------------------------------------------------------------------------------------------------------- page
CSS = """:root{color-scheme:light dark;--bg:#f6f6f4;--card:#fff;--ink:#1c1c1a;--dim:#6b6b66;--line:#e2e2dd;--go:#2a78d6;--good:#1a7f37;--bad:#c4321c;--huh:#8a6100}
@media(prefers-color-scheme:dark){:root{--bg:#191918;--card:#242423;--ink:#f1f1ee;--dim:#a3a39c;--line:#383836;--go:#5b9fe8;--good:#4cc06a;--bad:#ff7b66;--huh:#e0b040}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 system-ui,sans-serif}main{max-width:1180px;margin:0 auto;padding:24px 16px 60px}
h1{font-size:22px;margin:0}h2{font-size:17px;margin:30px 0 8px}#age{color:var(--dim);font-size:14px}#age.old{color:var(--bad);font-weight:600;font-size:16px}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:8px 0}summary{cursor:pointer;padding:12px 14px;list-style:none}summary::-webkit-details-marker{display:none}summary:focus-visible{outline:2px solid var(--go);border-radius:10px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:0 28px}@media(max-width:860px){.two{grid-template-columns:1fr}}.two>div{min-width:0}h3{font-size:14px;color:var(--dim);font-weight:500;margin:16px 0 4px}#all{font-size:18px;margin:6px 0 2px}.top{display:flex;gap:12px;justify-content:space-between;align-items:baseline}.t{font-weight:600}.r{white-space:nowrap;font-size:14px;color:var(--dim);text-align:right}.d{color:var(--dim);font-size:15px}.f{font-size:14px;color:var(--dim);margin-top:4px}
.bar{height:6px;border-radius:3px;background:var(--line);margin-top:8px;overflow:hidden}.bar i{display:block;height:100%;background:var(--go)}
.good{color:var(--good);font-weight:600}.bad{color:var(--bad);font-weight:600}.unclear{color:var(--huh);font-weight:600}
.in{padding:4px 14px 14px;border-top:1px solid var(--line)}.in p{margin:10px 0}.x{overflow-x:auto}table{border-collapse:collapse;font-size:14px;margin:10px 0}td,th{padding:4px 14px 4px 0;text-align:left;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}th{color:var(--dim);font-weight:500}.s{font-size:13px;color:var(--dim)}"""
JS = """const now=()=>Date.now()/1e3,D=document,H=t=>{const d=new Date(t*1e3),h=d.toLocaleTimeString([],{hour:'numeric',minute:'2-digit'});return d.toDateString()==new Date().toDateString()?h:d.toLocaleDateString([],{weekday:'short',month:'short',day:'numeric'})+', '+h};
const L=s=>{const m=Math.max(1,Math.round(s/60));return m<60?m+' min':m<1440?Math.floor(m/60)+' h '+(m%60?m%60+' min':''):Math.round(m/1440)+' days'};
function tick(){D.querySelectorAll('[data-eta]').forEach(e=>{const t=+e.dataset.eta;e.textContent=t-now()>60?'done in about '+L(t-now())+' ('+H(t)+')':'done any minute'});D.querySelectorAll('[data-at]').forEach(e=>e.textContent=H(+e.dataset.at));
const a=D.getElementById('age'),s=now()-+a.dataset.t;a.className=s>300?'old':'';a.textContent=s>300?'NOT UPDATED for '+L(s)+'. The laptop was asleep, or the PC is off: this is how it was then.':'Updated '+(s<90?'just now':L(s)+' ago')}
let o={};try{o=JSON.parse(localStorage.bfu||'{}')}catch(e){}D.querySelectorAll('details').forEach(e=>{if(o[e.id])e.open=true;e.addEventListener('toggle',()=>{o[e.id]=e.open?1:0;try{localStorage.bfu=JSON.stringify(o)}catch(x){}})});
try{scrollTo(0,+sessionStorage.y||0)}catch(e){}tick();setInterval(tick,5e3);setTimeout(()=>{try{sessionStorage.y=scrollY}catch(e){}location.reload()},6e4)"""


def esc(x) -> str:
    return html.escape(str(x))


def steps(n: float) -> str:
    return f"{n / 1e6:.3g}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def foe(o: str) -> str:
    o = o.replace("Self-play A", "Ian")
    p = [x for x in o.split("/") if x not in ("final.pt", "final")]
    return re.sub(r"(_[0-9a-f]{8})?\.pt$", "", p[-1]) if p else o


def table(S: dict, order: list[str], says: dict) -> str:
    """% of rounds won, a row an arm: the mean of its runs"""
    nets: dict[str, dict[str, float]] = {}
    for k, v in S.items():
        n, _, o = k.partition(" vs ")
        nets.setdefault(n, {})[foe(o)] = 100 * v["win"]
    arms: dict[str, list[dict]] = {}
    for n, x in nets.items():
        arms.setdefault(re.sub(r"_\d+$", "", n), []).append(x)
    arms = {a: arms[a] for a in [*(a for a in order if a in arms), *(a for a in arms if a not in order)]}
    foes = list(dict.fromkeys(o for x in nets.values() for o in x))
    mean = lambda v: f"{sum(v) / len(v):.0f}%" if v else ""
    row = lambda a, ns: f"<tr><td>{esc((says.get(a) or {}).get('title') or a)}</td><td><b>{mean([y for n in ns for y in n.values()])}</b></td>" + "".join(f"<td>{mean([n[o] for n in ns if o in n])}</td>" for o in foes) + "</tr>"
    return f"<p class=s>Rounds won against each bot:</p><div class=x><table><tr><th></th><th>average</th>{''.join(f'<th>{esc(o)}</th>' for o in foes)}</tr>{''.join(row(a, ns) for a, ns in arms.items())}</table></div>"


def card(j: dict) -> str:
    n, done = len(j["runs"]), [x for x in j["runs"] if x["state"] in ("done", "cut", "failed")]
    where = {"pc": "desktop", "laptop": "laptop"}.get(j["machine"], "") if j["state"] in ("done", "problem") else ""
    facts = [f"{n} runs of {steps(j['size'])} steps" if n > 1 else f"{steps(j['size'])} steps" if j["size"] else "", where]
    kinds = {a: sum(x["arm"] == a for x in j["runs"]) for a in j["arms"]}
    what = ", ".join(f"{(j['says'].get(a) or {}).get('title') or a}" + (f" ({k} runs)" if k > 1 else "") for a, k in kinds.items()) if len(kinds) > 1 else ""
    right, bar, state = "", "", j["state"]
    if state in ("running", "waiting"):
        right = f"<span data-eta={j['eta']:.0f}></span>" if j.get("eta") else "no time yet"
        if n > 1:
            facts.append(f"{len(done)} of {n} runs finished")
        if state == "running" and j["size"] and n:
            bar = f"<div class=bar><i style='width:{100 * sum(min(1, x['step'] / j['size']) if x['state'] not in ('cut', 'failed') else 1 for x in j['runs']) / n:.0f}%'></i></div>"
            if n == 1:
                facts.append("trained, its last check is left" if j["runs"][0]["state"] == "last check" else f"at {steps(j['runs'][0]['step'])}")
        facts += [j["note"], "last seen before its machine went to sleep" if j.get("unseen") else ""]
    elif state == "problem":
        right = "<span class=bad>Needs a fix</span>"
    else:
        v = j["verdict"]
        right = f"<span class={v if v in ('good', 'bad', 'unclear') else 'd'}>{WORD.get(v, 'Finished, no result yet')}</span> · <span data-at={j['at']:.0f}></span>"
    inside = [f"<p class=d>{esc(j['about'])}</p>"] if state == "done" else []
    if state == "done":
        inside.append(f"<p>{esc(j['answer'])}</p>" if j["answer"] else "<p>It has finished. Nobody has written down the result yet." + (f" ({esc(j['ends'])})" if j["ends"] else "") + "</p>")
    elif j["ends"]:
        inside.append(f"<p>{esc(j['ends'])}</p>")
    if j.get("S"):
        inside.append(table(j["S"], j["arms"], j["says"]))
    if what:
        inside.append(f"<p class=s>What it trains: {esc(what)}</p>")
    if n == 1 and j["runs"][0]["win"] is not None:
        inside.append(f"<p>{'It won' if done else 'It wins'} {j['runs'][0]['win']:.0f}% of its practice rounds{'' if done else ' so far'}.</p>")
    elif n == 1 and not inside:
        inside.append("<p>It has not begun yet.</p>")
    if n > 1:
        say = dict(waits="waiting", trains="training", done="finished", cut="cut early, clearly worse", failed="failed", stopped="stopped")
        inside.append("<div class=x><table><tr><th>run</th><th></th><th>steps</th><th>practice rounds won</th></tr>" + "".join(
            f"<tr><td>{esc(x['name'])}</td><td>{say.get(x['state'], x['state'])}</td><td>{steps(x['step']) if x['step'] else ''}</td><td>{'' if x['win'] is None else str(round(x['win'])) + '%'}</td></tr>" for x in j["runs"]) + "</table></div>")
    if j["why"] and j["why"] != j["about"]:
        inside.append(f"<p class=s>Notes for Claude: {esc(j['why'])}</p>")
    return (f"<details id='{esc(j['id'])}'><summary><div class=top><span class=t>{esc(j['title'])}</span><span class=r>{right}</span></div>{'' if state == 'done' else f"<div class=d>{esc(j['about'])}</div><div class=f>{esc(' · '.join(x for x in facts if x))}</div>{bar}"}</summary>"
            f"<div class=in>{''.join(inside)}{f'<p class=s>{esc(chr(183).join(f" {x} " for x in facts if x).strip())}</p>' if state == 'done' else ''}</div></details>")


def page(J: dict, now: float, away: list[str] = ()) -> str:
    part = lambda s: [j for j in J.values() if j["state"] == s]
    run, wait = (sorted(part(s), key=lambda j: (j.get("eta") or 9e12, j["id"])) for s in ("running", "waiting"))
    end = lambda js: max((j["eta"] for j in js if j.get("eta")), default=0)
    till = lambda t, say: f"{say} <b data-eta={t:.0f}></b>" if t else "Nothing to wait for"

    def machine(m: str, name: str) -> str:
        r, w = ([j for j in js if j["machine"] == m] for js in (run, wait))
        off = "<p class=bad>No answer right now: asleep or offline. Below is how it was last seen.</p>" if m in away else ""
        return (f"<div><h2>{name}</h2><div class=d>{till(end(r + w), 'Everything here is')}</div>{off}<h3>Running ({len(r)})</h3>{''.join(map(card, r)) or '<p class=d>Nothing is running.</p>'}"
                f"<h3>Waiting in line ({len(w)})</h3>{''.join(map(card, w)) or '<p class=d>Nothing is waiting.</p>'}</div>")
    bad, done = part("problem"), sorted(part("done"), key=lambda j: -j["at"])[:KEEP]
    more = "<details id=older><summary class=t>Older ones (%d)</summary><div class=in>%s</div></details>" % (len(done) - 15, "".join(map(card, done[15:]))) if len(done) > 15 else ""
    fix = f"<h2>Broke ({len(bad)})</h2><p class=d>A Claude session has to fix these.</p>{''.join(map(card, bad))}" if bad else ""
    return (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Bot jobs: {len(run)} running</title><style>{CSS}</style></head><body><main>"
            f"<h1>Bot jobs</h1><div id=all>{till(end(run + wait), 'All jobs')}</div><div id=age data-t={now:.0f}></div><div class=two>{machine('laptop', 'Laptop')}{machine('pc', 'Desktop')}</div>{fix}"
            f"<h2>Done ({len(done)})</h2><p class=d>Click one to see the result.</p>{''.join(map(card, done[:15]))}{more}</main><script>{JS}</script></body></html>")


# ------------------------------------------------------------------------------------------------------------- process
def tick(bfu) -> str:
    """One look at everything. Returns the page's path."""
    R = bfu.ask_all("report", "30")
    now, mem, W = time.time(), load(home() / "jobs.json"), load(home() / "words.json")
    speeds = mem.get("speeds", {})
    for m, r in R.items():
        if isinstance(r, dict) and (s := [x["sps"] for x in r["runs"] if x["state"] == "trains" and x["sps"] > 500 and not x.get("halted")]):
            speeds[m] = round(.8 * speeds.get(m, statistics.median(s)) + .2 * statistics.median(s))
    J = jobs(R, W, mem.get("jobs", {}), now, speeds)
    for k, w in W.items():
        for x in w.get("files", []) if w.get("verdict") else []:
            if x not in w.get("got", []) and isinstance(R.get(x[0]), dict):
                with contextlib.suppress(bfu.Bad):
                    words(k, S={**load(home() / "words.json")[k].get("S", {}), **bfu.there(x[0], "scores", x[1])}, got=[*w.get("got", []), x])
    for j in J.values():
        if j["state"] == "done" and j.get("scores") and not j.get("S") and isinstance(R.get(j["machine"]), dict):
            with contextlib.suppress(bfu.Bad):
                j["S"] = bfu.there(j["machine"], "scores", j["scores"])
    save(home() / "jobs.json", dict(jobs=J, speeds=speeds))
    W = load(home() / "words.json")
    F = finished(J, W)
    for k, j in F.items():
        j["S"] = W.get(k, {}).get("S") or j.get("S")
    t = page(F, now, [m for m, r in R.items() if not isinstance(r, dict)])
    save(home() / "bfu-jobs.html", t)
    if isinstance(R.get("laptop"), dict):
        bfu.on("laptop", "cat > bfu-jobs.html.part && mv bfu-jobs.html.part bfu-jobs.html", t.encode(), t=30)
    return str(home() / "bfu-jobs.html")


def loop(bfu) -> int:
    beat, me = home() / "beat.json", os.getpid()
    code = {f: f.stat().st_mtime for f in (Path(__file__), Path(bfu.__file__), Path(bfu.__file__).with_name("bfu_there.py"))}
    save(beat, dict(pid=me, at=time.time()))
    while load(beat).get("pid") == me:  # another one took over: this one goes
        t = time.time()
        try:
            tick(bfu)
            say = ""
        except Exception as e:  # noqa: BLE001  one bad look must not end it
            say = f"{type(e).__name__}: {e}"[:500]
        if load(beat).get("pid") != me:
            break
        save(beat, dict(pid=me, at=time.time(), took=round(time.time() - t, 1), wrong=say))
        if any(f.exists() and f.stat().st_mtime != t0 for f, t0 in code.items()):  # newer code: only if it can be read at all
            with contextlib.suppress(SyntaxError, OSError):
                for f in code:
                    ast.parse(f.read_text(encoding="utf-8"))
                return spawn()
        time.sleep(max(5, EVERY - (time.time() - t)))
    return 0


def spawn() -> int:
    log = open(home() / "loop.log", "w")
    cmd = [sys.executable, "-X", "utf8", str(Path(__file__).with_name("bfu.py")), "board", "--loop"]
    kw = dict(stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=str(Path.home()))
    if os.name != "nt":
        subprocess.Popen(cmd, start_new_session=True, **kw)
        return 0
    no_window, group, away = 0x08000000, 0x200, 0x01000000  # away: not in the job of the session that calls, or it ends with it
    try:
        subprocess.Popen(cmd, creationflags=no_window | group | away, **kw)
    except OSError:
        subprocess.Popen(cmd, creationflags=no_window | group, **kw)
    return 0


def ensure() -> bool:
    """Every bfu command calls this: starts the process if it is silent. True if it had to."""
    if os.name != "nt" or os.environ.get("BFU_RUNS"):  # only this PC has it, and no test
        return False
    if time.time() - load(home() / "beat.json").get("at", 0) < STALE:
        return False
    with alone("beat"):
        if time.time() - load(home() / "beat.json").get("at", 0) < STALE:
            return False
        save(home() / "beat.json", dict(pid=0, at=time.time() - STALE + 60))
        spawn()
    return True


def board(a, bfu) -> int:
    if a.loop:
        return loop(bfu)
    new = ensure()
    b = load(home() / "beat.json")
    f = tick(bfu)
    print(f"on the laptop: ~/bfu-jobs.html, here: {f}\n" + ("its process was not there and starts now" if new else f"its process is well, last look {time.time() - b.get('at', 0):.0f} s ago" + (f", but: {b['wrong']}" if b.get("wrong") else "")))
    if a.open:
        bfu.on("laptop", 'open -a "Google Chrome" ~/bfu-jobs.html')
    return 0


def result(a, bfu) -> int:
    W, J = load(home() / "words.json"), load(home() / "jobs.json").get("jobs", {})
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
