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
WEAPONS = {"slash": "Slash", "direct": "Throw", "bounce": "Bounced throw", "recall": "Calls it back", "return": "Comes back by itself", "map": "The map", "squish": "Squished by a wall"}  # what most of its kills are made with
ROWS = {"few far": ("Few dashes", "from afar"), "few close": ("Few dashes", "up close"), "many far": ("Many dashes", "from afar"), "many close": ("Many dashes", "up close")}
STRONG, HEALTHY, FIRST = 45, 65, 4  # % against PC_s55 from which a style counts as covered (D246), % against the three friends from which a flagship is healthy (D288), bots a box shows before "more"
CSS = """main:has(#meta-tab:not([hidden])){max-width:1360px}nav{display:flex;gap:22px;margin-bottom:10px}nav a{font-size:22px;font-weight:650;color:var(--dim);text-decoration:none;padding-bottom:4px;border-bottom:3px solid transparent}nav a.on{color:var(--ink);border-color:var(--go)}
[hidden]{display:none!important}.head{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;margin:30px 0 14px}.head h2{margin:0;font-size:20px}.head .s:last-child{margin-left:auto}
.seg{display:inline-flex;gap:2px;background:var(--line);border-radius:999px;padding:3px}.seg button{font:inherit;font-size:14px;font-weight:600;color:var(--dim);background:none;border:0;border-radius:999px;padding:5px 16px;cursor:pointer}.seg button.on{background:var(--card);color:var(--ink);box-shadow:0 1px 3px #0003}
a.b:focus-visible,a.fl:focus-visible,.seg button:focus-visible,.more:focus-visible{outline:2px solid var(--go);outline-offset:1px}
.ok{--c:var(--good)}.weak{--c:var(--huh)}.miss{--c:var(--bad)}.no{--c:var(--dim)}.plain{--c:var(--dim)}
.flags{display:grid;grid-template-columns:repeat(6,1fr);gap:12px}@media(max-width:1000px){.flags{grid-template-columns:repeat(3,1fr)}}@media(max-width:560px){.flags{grid-template-columns:repeat(2,1fr)}}
.fl{display:block;color:var(--ink);text-decoration:none;background:color-mix(in srgb,var(--c) 11%,var(--card));border:1px solid color-mix(in srgb,var(--c) 45%,transparent);border-radius:14px;padding:14px 16px;transition:transform .12s,border-color .12s}a.fl:hover{transform:translateY(-2px);border-color:var(--c)}.fl b{display:block;font-size:30px;line-height:1.1;color:var(--c);font-variant-numeric:tabular-nums}.fl span{display:block;font-size:14px;font-weight:600;margin-top:6px}
.old{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}.old .b{background:var(--card);border:1px solid var(--line)}
#grid{display:grid;grid-template-columns:104px repeat(7,minmax(168px,1fr));gap:12px;min-width:1370px}.col{font-weight:650;font-size:15px;padding:0 4px}.row{font-weight:650;font-size:15px;align-self:center}.row small{display:block;font-weight:400;font-size:13px;color:var(--dim)}
.cell{background:color-mix(in srgb,var(--c) 11%,var(--card));border:1px solid color-mix(in srgb,var(--c) 45%,transparent);border-radius:14px;padding:12px 8px 8px;min-height:104px}.cell.no{background:none;border-style:dashed;border-color:var(--line)}
.st{display:flex;justify-content:space-between;font-size:12px;font-weight:700;letter-spacing:.02em;color:var(--c);padding:0 8px 6px}.st em{font-style:normal;font-weight:500;color:var(--dim)}
.b{display:flex;gap:6px;align-items:baseline;padding:4px 8px;border-radius:8px;font-size:14px;font-weight:550;color:var(--ink);text-decoration:none;white-space:nowrap}a.b:hover{background:color-mix(in srgb,var(--go) 22%,transparent)}span.b{color:var(--dim)}.b i{font-style:normal;font-weight:650;color:var(--c);margin-left:auto;font-variant-numeric:tabular-nums}.b small{font-weight:400;font-size:12px;color:var(--dim)}
.more{font:inherit;font-size:13px;color:var(--dim);background:none;border:0;border-radius:8px;padding:4px 8px;cursor:pointer}.more:hover{color:var(--ink)}"""
JS = """const G=D.querySelectorAll('.seg button'),T=D.querySelectorAll('nav a');let open=[];try{open=JSON.parse(sessionStorage.bfuOpen||'[]')}catch(x){}
function cells(){D.querySelectorAll('.cell').forEach(c=>{const all=[...c.querySelectorAll('.b')],on=all.filter(e=>!e.dataset.off),o=open.includes(c.id),m=c.querySelector('.more'),far=c.dataset.no&&!on.length,good=on.some(e=>+e.dataset.win>=STRONG),new_=on.length&&!on.some(e=>e.dataset.win);
all.forEach(e=>e.hidden=!!e.dataset.off||(!o&&on.indexOf(e)>=FIRST));c.className='cell '+(good?'ok':new_?'plain':on.length?'weak':far?'no':'miss');c.querySelector('.st').innerHTML=(good?'✓ Covered':new_?'? No score yet':on.length?'! Weak only':far?c.dataset.no:'✕ Missing')+(on.length?'<em>'+on.length+(on.length>1?' bots':' bot')+'</em>':'');
m.hidden=on.length<=FIRST;m.textContent=o?'Show less':'+ '+(on.length-FIRST)+' more'})}
function gen(g){if(![...G].some(b=>b.dataset.g==g))g='all';G.forEach(b=>{b.classList.toggle('on',b.dataset.g==g);b.setAttribute('aria-pressed',b.dataset.g==g)});D.querySelectorAll('[data-gen]').forEach(e=>{if(g!='all'&&e.dataset.gen!=g)e.dataset.off=1;else delete e.dataset.off});cells();
const o=D.getElementById('odd');if(o){o.querySelectorAll('.b').forEach(e=>e.hidden=!!e.dataset.off);o.hidden=!o.querySelector('.b:not([hidden])')}try{localStorage.bfuGen=g}catch(x){}}
function tab(){const m=location.hash=='#meta';T.forEach((a,i)=>a.classList.toggle('on',m==!!i));D.getElementById('jobs-tab').hidden=m;D.getElementById('meta-tab').hidden=!m}
D.querySelectorAll('.more').forEach(b=>b.onclick=()=>{const i=b.parentElement.id;open=open.includes(i)?open.filter(x=>x!=i):[...open,i];try{sessionStorage.bfuOpen=JSON.stringify(open)}catch(x){}cells()});
G.forEach(b=>b.onclick=()=>gen(b.dataset.g));addEventListener('hashchange',()=>{tab();scrollTo(0,0)});let g0='all';try{g0=localStorage.bfuGen||g0}catch(x){}if(G.length)gen(g0);tab();""".replace("STRONG", str(STRONG)).replace("FIRST", str(FIRST))


def file() -> Path:
    return Path(os.environ.get("BFU_RUNS") or Path.home() / ".bfu_runs") / "board/playable.json"


def playable() -> dict:
    """{name: sum of the net that is in the laptop's game}"""
    try:
        return json.loads(file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def bot(n: str, x: dict, can: dict) -> str:
    """One name to click. Green from STRONG on, else yellow: as the boxes"""
    flag, name = x["kind"] == "flagship", html.escape(x.get("title") or n)
    score = x.get("exam") if flag else x.get("win")
    if flag and score is not None:
        look, inside = f"fl {'ok' if score >= HEALTHY else 'weak'}", f"<b>{score:.0f}%</b><span>{name}</span>"
    else:
        look = "b " + ("plain" if score is None else "ok" if score >= STRONG else "weak")
        inside = name + (" <small>walls</small>" if not flag and x.get("box", "").endswith(" wall") else "") + (f"<i>{score:.0f}%</i>" if score is not None else "")
    more = "" if flag else f" data-gen={x.get('gen', 0)}" + (f" data-win={score}" if score is not None else "")
    if can.get(n) != x["sum"]:
        return f"<span class='{look}'{more} title='Not in the game yet'>{inside}</span>"
    return f"<a class='{look}'{more} href='{GAME}{quote(f'reg:league-{n.lower()}')}' target=bfu-game>{inside}</a>"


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

    def cell(r: str, w: str) -> str:
        # a slash only reaches up close. The other two were left out with Allen's "ok" (D268): of 2,546 bounced kills 22% are from close, never more than 4 in 100 rounds of any bot, and of 1,616 kills by the map 3% are from afar
        never = "Not possible" if w == "slash" and r.endswith("far") else "Hardly happens" if (w, r.split()[1]) in (("bounce", "close"), ("map", "far")) else ""
        no = f" data-no='{never}'" * bool(never)
        return f"<div class=cell id='c-{r.replace(' ', '-')}-{w}'{no}><div class=st></div>{''.join(cells.get((r, w), []))}<button class=more hidden></button></div>"
    rows = "".join(f"<div class=row>{a}<small>{b}</small></div>{''.join(cell(r, w) for w in WEAPONS)}" for r, (a, b) in ROWS.items())
    big, old = ("".join(bot(n, x, can) for n, x in flag.items() if (x.get("exam") is not None) == scored) for scored in (True, False))
    return (f"<div class=head><h2>Flagships</h2><span class=s>% won against Ian, Ammar and Chiraag</span></div><div class=flags>{big}</div><div class=old>{old}</div>"
            f"<div class=head><h2>Meta bots</h2><div class=seg>{seg}</div><span class=s>% won against PC_s55, our old best</span></div>"
            f"<div class=x><div id=grid><div></div>{''.join(f'<div class=col>{w}</div>' for w in WEAPONS.values())}{rows}</div></div>"
            + (f"<div id=odd class=old><span class='b plain' style='border:0;background:none'>No clear style:</span>{''.join(odd)}</div>" if odd else ""))
