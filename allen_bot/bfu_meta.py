"""The tab "Meta bots" of Allen's page (bfu_board.py). Allen, 2027-01-01: "a new tab for meta bots [...] show the table [...] a selector so i can see by generation. and a flagship box. and i want to be able
to click a box and it should open up boomerang fu with that bot selected into the menu. make sure design is minimalistic".

Who is there: league.toml, and nobody else. Who can be clicked: the bots `bfu league` has put into the laptop's game (playable.json on this PC, written by bfu_league.py)."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from urllib.parse import quote

GAME = "http://localhost:8765/?mode=playtest&bot="
WEAPONS = {"slash": "Slash", "direct": "Throw", "bounce": "Bounced throw", "recall": "Recall", "map": "Map (falls, clock)"}  # what most of its kills are made with
ROWS = {"few far": "Few dashes, from afar", "few close": "Few dashes, up close", "many far": "Many dashes, from afar", "many close": "Many dashes, up close"}
CSS = """nav{display:flex;gap:20px;margin-bottom:8px}nav a{font-size:22px;font-weight:600;color:var(--dim);text-decoration:none;border-bottom:2px solid transparent}nav a.on{color:var(--ink);border-color:var(--ink)}
[hidden]{display:none!important}.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-right:auto}.seg button{font:inherit;font-size:14px;color:var(--dim);background:none;border:0;padding:6px 14px;cursor:pointer}.seg button.on{background:var(--line);color:var(--ink)}
.flag{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 6px;display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:0 20px}
.head{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;margin:28px 0 10px}.head h2{margin:0}
.b{display:flex;gap:8px;align-items:baseline;padding:4px 8px;border-radius:6px;font-size:14px;color:var(--ink);text-decoration:none;white-space:nowrap}a.b:hover{background:var(--line)}a:focus-visible,button:focus-visible{outline:2px solid var(--go);outline-offset:-2px}span.b{color:var(--dim)}.b i{font-style:normal;color:var(--dim);margin-left:auto;font-variant-numeric:tabular-nums}.b small{color:var(--dim)}
#grid{width:100%;min-width:900px;table-layout:fixed;background:var(--card);border:1px solid var(--line);border-collapse:separate;border-spacing:0;border-radius:10px;margin:0}#grid th,#grid td{border:0;border-top:1px solid var(--line);border-left:1px solid var(--line);padding:8px 6px;vertical-align:top}#grid tr:first-child>*{border-top:0}#grid tr>:first-child{border-left:0;padding-left:14px;width:130px}#grid th{padding:10px 14px}#grid td.none::after{content:'–';color:var(--dim);padding:4px 8px;display:block;font-size:14px}"""
JS = """const G=D.querySelectorAll('.seg button'),T=D.querySelectorAll('nav a');
function gen(g){if(![...G].some(b=>b.dataset.g==g))g='all';G.forEach(b=>{b.classList.toggle('on',b.dataset.g==g);b.setAttribute('aria-pressed',b.dataset.g==g)});D.querySelectorAll('[data-gen]').forEach(e=>e.hidden=g!='all'&&e.dataset.gen!=g);
D.querySelectorAll('#grid td').forEach(e=>e.classList.toggle('none',!e.querySelector('.b:not([hidden])')));const o=D.getElementById('odd');if(o)o.hidden=!o.querySelector('.b:not([hidden])');try{localStorage.bfuGen=g}catch(x){}}
function tab(){const m=location.hash=='#meta';T.forEach((a,i)=>a.classList.toggle('on',m==!!i));D.getElementById('jobs-tab').hidden=m;D.getElementById('meta-tab').hidden=!m}
G.forEach(b=>b.onclick=()=>gen(b.dataset.g));addEventListener('hashchange',()=>{tab();scrollTo(0,0)});let g0='all';try{g0=localStorage.bfuGen||g0}catch(x){}if(G.length)gen(g0);tab();"""


def file() -> Path:
    return Path(os.environ.get("BFU_RUNS") or Path.home() / ".bfu_runs") / "board/playable.json"


def playable() -> dict:
    """{name: sum of the net that is in the laptop's game}"""
    try:
        return json.loads(file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def bot(n: str, x: dict, can: dict) -> str:
    score = x.get("exam") if x["kind"] == "flagship" else x.get("win")
    inside = html.escape(x.get("title") or n) + (" <small>walls</small>" if x["kind"] == "meta" and x.get("box", "").endswith(" wall") else "") + (f"<i>{score:.0f}%</i>" if score is not None else "")
    g = f" data-gen={x.get('gen', 0)}" if x["kind"] == "meta" else ""
    if can.get(n) != x["sum"]:
        return f"<span class=b{g} title='Not in the game yet'>{inside}</span>"
    return f"<a class=b{g} href='{GAME}{quote(f'reg:league-{n.lower()}')}' target=bfu-game>{inside}</a>"


def tab(L: dict, can: dict) -> str:
    """L: bfu_league.read()"""
    meta, flag = ({n: x for n, x in sorted(L.items(), key=lambda i: -(i[1].get(by) or 0)) if x["kind"] == k} for k, by in (("meta", "win"), ("flagship", "exam")))
    cells: dict[tuple[str, str], list[str]] = {}
    odd = []
    for n, x in meta.items():
        w, dash, far = (x.get("box", "").split() + ["", "", ""])[:3]
        (cells.setdefault((f"{dash} {far}", w), []) if w in WEAPONS and f"{dash} {far}" in ROWS else odd).append(bot(n, x, can))
    gens = sorted({x.get("gen", 0) for x in meta.values()})
    seg = "".join(f"<button data-g={g}>{say}</button>" for g, say in [("all", "All"), *((g, f"Gen {g}") for g in gens)])
    rows = "".join(f"<tr><th>{say}</th>{''.join(f'<td>{"".join(cells.get((r, w), []))}</td>' for w in WEAPONS)}</tr>" for r, say in ROWS.items())
    return (f"<p class=d>Click a bot to play against it.</p><div class=head><h2>Flagships</h2><span class=s>% won against Ian, Ammar and Chiraag</span></div><div class=flag>{''.join(bot(n, x, can) for n, x in flag.items())}</div>"
            f"<div class=head><h2>Meta bots</h2><div class=seg>{seg}</div><span class=s>% won against PC_s55, our old best</span></div>"
            f"<div class=x><table id=grid><tr><th></th>{''.join(f'<th>{w}</th>' for w in WEAPONS.values())}</tr>{rows}</table></div>"
            + (f"<div id=odd><h3>No clear style</h3><div class=flag>{''.join(odd)}</div></div>" if odd else ""))
