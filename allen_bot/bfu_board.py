"""The page with all jobs (Allen, 2026-12-31: "just something extremely simple i can view to just track what are all the jobs in queue, ongoing, and done [...] make it super simple and reliable").

  bfu board                 writes it now, says where it is, and sees to it that it stays fresh; --open shows it on the laptop
  bfu result JOB good|bad|unclear "one or two plain sentences"     the answer of a job, shown when Allen opens it     (bfu help result)

One file: bfu-jobs.html in the home folder of the laptop, and ~/.bfu_runs/board/ on this PC. No server: a small process on this PC asks both machines once a minute and writes the file anew.
Every bfu command looks whether that process lives and starts it again if not, so it comes back after a restart of the PC. If it stands still, the page itself says so in red.
Here is only how it looks and the process that keeps it fresh. What it shows comes from bfu_jobs.look(), and from nowhere else."""
from __future__ import annotations

import ast
import contextlib
import html
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import bfu_league
import bfu_meta
from bfu_jobs import WORD, alone, home, load, look, save, usage

EVERY, STALE, KEEP = 60, 300, 300  # s between two looks, s until a silent process counts as gone, finished jobs that stay on the page


# ---------------------------------------------------------------------------------------------------------------- page
CSS = """:root{color-scheme:light dark;--bg:#f6f6f4;--card:#fff;--ink:#1c1c1a;--dim:#6b6b66;--line:#e2e2dd;--go:#2a78d6;--good:#1a7f37;--bad:#c4321c;--huh:#8a6100}
@media(prefers-color-scheme:dark){:root{--bg:#191918;--card:#242423;--ink:#f1f1ee;--dim:#a3a39c;--line:#383836;--go:#5b9fe8;--good:#4cc06a;--bad:#ff7b66;--huh:#e0b040}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 system-ui,sans-serif}main{max-width:1180px;margin:0 auto;padding:24px 16px 60px}
h1{font-size:22px;margin:0}h2{font-size:17px;margin:30px 0 8px}#age{color:var(--dim);font-size:14px}#age.old{color:var(--bad);font-weight:600;font-size:16px}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:8px 0}summary{cursor:pointer;padding:12px 14px;list-style:none}summary::-webkit-details-marker{display:none}summary:focus-visible{outline:2px solid var(--go);border-radius:10px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:0 28px}@media(max-width:860px){.two{grid-template-columns:1fr}}.two>div{min-width:0}h3{font-size:14px;color:var(--dim);font-weight:500;margin:16px 0 4px}#all{font-size:18px;margin:6px 0 2px}.top{display:flex;gap:12px;justify-content:space-between;align-items:baseline}.t{font-weight:600}.r{white-space:nowrap;font-size:14px;color:var(--dim);text-align:right}.d{color:var(--dim);font-size:15px}.f{font-size:14px;color:var(--dim);margin-top:4px}
.bar{height:6px;border-radius:3px;background:var(--line);margin-top:8px;overflow:hidden}.bar i{display:block;height:100%;background:var(--go)}
.use{display:grid;grid-template-columns:1.6fr 1fr 1fr 1.4fr;gap:0 16px;margin:10px 0 4px}.use b{display:block;font-size:17px;white-space:nowrap;font-variant-numeric:tabular-nums}.use .bar{margin-top:4px;height:4px}.use .s{margin-top:3px}.good{color:var(--good);font-weight:600}.bad{color:var(--bad);font-weight:600}.unclear{color:var(--huh);font-weight:600}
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


def later(j: dict) -> str:
    """Why a finished job has no result (Allen, 2026-12-31: "Why do a lot of the finished tests have no results?")"""
    if not (r := j.get("rest")):
        return "It has finished. A Claude session still has to judge it and write down the result."
    when = f" The group is <span data-eta={r['eta']:.0f}></span>." if r.get("eta") else ""
    return f"Its training is over. It is judged together with the others of its group, {r['left']} still have to finish.{when}" if r["left"] else "Its training is over, and so is that of its group. They are being judged."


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
        if j.get("speed"):
            facts.append(f"{j['speed']:,} steps/s")
        if state == "running" and j["size"] and n:
            bar = f"<div class=bar><i style='width:{100 * sum(min(1, x['step'] / j['size']) if x['state'] not in ('cut', 'failed') else 1 for x in j['runs']) / n:.0f}%'></i></div>"
            if n == 1:
                facts.append("trained, its last check is left" if j["runs"][0]["state"] == "last check" else f"at {steps(j['runs'][0]['step'])}")
        facts += [j["note"], "last seen before its machine went to sleep" if j.get("unseen") else ""]
    elif state == "later":
        right = f"after {esc(j['after'])}"
    elif state == "problem":
        right = "<span class=bad>Needs a fix</span>"
    else:
        v = j["verdict"]
        right = f"<span class={v if v in ('good', 'bad', 'unclear') else 'd'}>{WORD.get(v, 'Trained, not judged yet')}</span> · <span data-at={j['at']:.0f}></span>"
    inside = [f"<p class=d>{esc(j['about'])}</p>"] if state == "done" else []
    if state == "done":
        inside.append(f"<p>{esc(j['answer'])}</p>" if j["answer"] else f"<p>{later(j)}" + (f" ({esc(j['ends'])})" if j["ends"] else "") + "</p>")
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
        say = dict(later="lined up", waits="waiting", trains="training", done="finished", cut="cut early, clearly worse", failed="failed", stopped="stopped")
        inside.append("<div class=x><table><tr><th>run</th><th></th><th>steps</th><th>speed</th><th>practice rounds won</th></tr>" + "".join(
            f"<tr><td>{esc(x['name'])}</td><td>{say.get(x['state'], x['state'])}</td><td>{steps(x['step']) if x['step'] else ''}</td><td>{f"{x['sps']:,}/s" if x.get('sps') else ''}</td><td>{'' if x['win'] is None else str(round(x['win'])) + '%'}</td></tr>" for x in j["runs"]) + "</table></div>")
    if j["why"] and j["why"] != j["about"]:
        inside.append(f"<p class=s>Notes for Claude: {esc(j['why'])}</p>")
    return (f"<details id='{esc(j['id'])}'><summary><div class=top><span class=t>{esc(j['title'])}</span><span class=r>{right}</span></div>{'' if state == 'done' else f"<div class=d>{esc(j['about'])}</div><div class=f>{esc(' · '.join(x for x in facts if x))}</div>{bar}"}</summary>"
            f"<div class=in>{''.join(inside)}{f'<p class=s>{esc(chr(183).join(f" {x} " for x in facts if x).strip())}</p>' if state == 'done' else ''}</div></details>")


def tiles(r: dict) -> str:
    return "<div class=use>" + "".join(f"<div><span class=f>{k}</span><b>{esc(v)}</b>" + (f"<div class=bar><i style='width:{min(100, p)}%'></i></div>" if p is not None else "") + (f"<div class=s>{esc(more)}</div>" if more else "") + "</div>"
                                       for k, v, p, more in usage(r)) + "</div>"


def metas() -> str:
    try:
        return bfu_meta.tab(bfu_league.read(), bfu_meta.playable())
    except (OSError, ValueError, KeyError) as e:  # the jobs are shown all the same
        return f"<p class=bad>The list of bots cannot be read: {esc(e)}</p>"


def page(S: dict) -> str:
    """S: what bfu_jobs.look() returns"""
    J, now = S["jobs"], S["at"]
    part = lambda s: [j for j in J.values() if j["state"] == s]
    run, wait = (sorted(part(s), key=lambda j: (j.get("eta") or 9e12, j["id"])) for s in ("running", "waiting"))
    end = lambda js: max((j["eta"] for j in js if j.get("eta")), default=0)
    till = lambda t, say: f"{say} <b data-eta={t:.0f}></b>" if t else "Nothing to wait for"

    def machine(m: str, name: str) -> str:
        r, w = ([j for j in js if j["machine"] == m] for js in (run, wait))
        x = S["machines"].get(m)
        off = tiles(x) if isinstance(x, dict) else f"<p class=bad>{'No answer right now: asleep or offline' if 'asleep' in str(x) or 'no answer' in str(x) or not x else 'Asking it went wrong, a Claude session has to fix that'}. Below is how it was last seen.</p>"
        if h := isinstance(x, dict) and x.get("hot"):
            off = f"<p class=bad>Too hot: it slows itself down and everything here takes longer. {'Its lid is closed: please open it and' if h['shut'] else 'Please'} put it on something hard with air around it.</p>{off}"
        return (f"<div><h2>{name}</h2><div class=d>{till(end(r + w), 'Everything here is')}</div>{off}<h3>Running ({len(r)})</h3>{''.join(map(card, r)) or '<p class=d>Nothing is running.</p>'}"
                f"<h3>Waiting in line ({len(w)})</h3>{''.join(map(card, w)) or '<p class=d>Nothing is waiting.</p>'}"
                + (f"<h3>Starts later ({len(l)})</h3>{''.join(map(card, l))}" if (l := sorted((j for j in part('later') if j['machine'] == m), key=lambda j: j['at'])) else "") + "</div>")
    over = sorted(part("done"), key=lambda j: -j["at"])
    bad, done, wait4 = part("problem"), [j for j in over if j["verdict"]][:KEEP], [j for j in over if not j["verdict"]][:KEEP]
    short = lambda js, i, n, say: "".join(map(card, js[:n])) + (f"<details id={i}><summary class=t>{say} ({len(js) - n})</summary><div class=in>{''.join(map(card, js[n:]))}</div></details>" if len(js) > n else "")
    trained = f"<h2>Trained, result still to come ({len(wait4)})</h2><p class=d>Click one to see what it waits for.</p>{short(wait4, 'trained', 5, 'More of them')}" if wait4 else ""
    fix = f"<h2>Broke ({len(bad)})</h2><p class=d>A Claude session has to fix these.</p>{''.join(map(card, bad))}" if bad else ""
    return (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Bot jobs: {len(run)} running</title><style>{CSS}{bfu_meta.CSS}</style></head><body><main>"
            f"<nav><a href='#jobs'>Bot jobs</a><a href='#meta'>Meta bots</a></nav><div id=age data-t={now:.0f}></div><div id=meta-tab hidden>{metas()}</div><div id=jobs-tab><div id=all>{till(end(run + wait), 'All jobs')}</div><div class=two>{machine('laptop', 'Laptop')}{machine('pc', 'Desktop')}</div>{fix}{trained}"
            f"<h2>Done ({len(done)})</h2><p class=d>Click one to see the result.</p>{short(done, 'older', 15, 'Older ones')}</div></main><script>{JS.replace('let o=', bfu_meta.JS + chr(10) + 'let o=', 1)}</script></body></html>")


# ------------------------------------------------------------------------------------------------------------- process
def tick(bfu) -> str:
    """One look at everything, written down here and on the laptop. Returns the page's path."""
    S = look(bfu)
    t = page(S)
    save(home() / "bfu-jobs.html", t)
    if isinstance(S["machines"].get("laptop"), dict):
        bfu.on("laptop", "cat > bfu-jobs.html.part && mv bfu-jobs.html.part bfu-jobs.html", t.encode(), t=30)
        import bfu_play
        with contextlib.suppress(bfu.Bad):  # a click on a bot needs the game's server: after a restart of the laptop it is gone
            bfu_play.server("laptop", bfu, lambda s: None)
    return str(home() / "bfu-jobs.html")


def loop(bfu) -> int:
    beat, me = home() / "beat.json", os.getpid()
    code = {f: f.stat().st_mtime for f in (Path(__file__).with_name(n) for n in ("bfu.py", "bfu_board.py", "bfu_jobs.py", "bfu_there.py", "trainq.py", "bfu_meta.py", "bfu_league.py", "bfu_limit.py"))}
    save(beat, dict(pid=me, at=time.time()))
    if os.name == "nt" and not os.environ.get("BFU_RUNS"):  # the robot sessions' calculations, D310; ends with this process
        import threading

        import bfu_limit
        bfu_limit.start(threading.Event())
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
