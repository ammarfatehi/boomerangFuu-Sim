#!/usr/bin/env python3
"""Build the recap slide deck from scripts/party_recap.py output.

    python scripts/party_recap_deck.py replays/recap/2026-12-20
    -> replays/recap/2026-12-20/index.html, open via the Bot Match server:
       http://127.0.0.1:8790/replays/recap/2026-12-20/index.html

Text comes from roasts.json in the same folder (written by hand / by Claude after reading stats.json and
each bot's code). Missing? A roasts.template.json is written with every key to fill, and the deck uses
plain stat captions meanwhile. Shape:
  {"title": "...", "subtitle": "...",
   "bots": {"<bot name>": {"approach": "one line", "roasts": ["...", "...", "..."],
                           "highlight": "clip caption", "blooper": "clip caption"}},
   "awards": [{"award": "Fastest Trigger", "bot": "<bot name>", "line": "..."}],
   "closing": "..."}

Keys: right/space = next, left = back, P = pause auto-advance, F = fullscreen.
"""

from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path

COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
CHARACTERS = ["Avocado (green)", "Coffee (brown)", "Bacon (red)", "Donut (pink)", "Sushi (orange)", "Eggplant (purple)"]
E = html.escape


def fmt_int(n: float) -> str:
    n = float(n)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= div:
            return f"{n / div:.1f}{suf}".replace(".0", "")
    return f"{n:.0f}"


def fmt_bytes(b: float) -> str:
    for div, suf in ((1 << 30, "GB"), (1 << 20, "MB"), (1 << 10, "KB")):
        if b >= div:
            return f"{b / div:.1f} {suf}"
    return f"{b:.0f} B"


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.0f}%"


# ---------------------------------------------------------------------------- charts (SVG)
def bar_chart(rows: list[tuple[str, float, str]], unit: str, w: int = 1100, limit: float | None = None,
              second: dict[str, float] | None = None, second_label: str = "") -> str:
    """Horizontal bars, direct labels. rows = (label, value, color). second = lighter overlay value per label."""
    rh, pad_l, pad_r = 46, 300, 140
    h = rh * len(rows) + 40
    vmax = max([v for _, v, _ in rows] + list((second or {}).values()) + [limit or 0]) or 1
    sx = (w - pad_l - pad_r) / vmax
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">']
    for i, (lab, v, col) in enumerate(rows):
        y = 20 + i * rh
        out.append(f'<text x="{pad_l - 16}" y="{y + 26}" class="lab" text-anchor="end">{E(lab)}</text>')
        if second and lab in second:
            sv = second[lab]
            out.append(f'<rect x="{pad_l}" y="{y + 8}" width="{max(sv * sx, 2):.1f}" height="24" rx="4" fill="{col}" opacity=".35">'
                       f'<title>{E(lab)} {second_label}: {sv:.2f} {unit}</title></rect>')
            out.append(f'<text x="{pad_l + sv * sx + 10:.1f}" y="{y + 26}" class="val dim">{sv:.2f}</text>')
        out.append(f'<rect x="{pad_l}" y="{y + 8}" width="{max(v * sx, 2):.1f}" height="24" rx="4" fill="{col}">'
                   f'<title>{E(lab)}: {v:.2f} {unit}</title></rect>')
        if not second:
            out.append(f'<text x="{pad_l + v * sx + 10:.1f}" y="{y + 26}" class="val">{v:,.2f} {unit}</text>')
        else:
            out.append(f'<text x="{pad_l + 6}" y="{y + 26}" class="val in">{v:.2f}</text>')
    if limit:
        x = pad_l + limit * sx
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="10" y2="{h - 10}" class="limit"/>'
                   f'<text x="{x + 6:.1f}" y="{h - 6}" class="val dim">{limit:g} {unit} limit</text>')
    out.append("</svg>")
    return "".join(out)


def grid_chart(names: list[str], grid: dict, games: dict, short: dict[str, str]) -> str:
    n = len(names)
    cell = min(220, 760 // max(n, 1))
    pad = 230
    w, h = pad + cell * n + 20, pad + cell * n + 20
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart grid" role="img">']
    for j, b in enumerate(names):
        x = pad + j * cell + cell / 2
        out.append(f'<text x="{x:.0f}" y="{pad - 14}" class="lab" text-anchor="start" '
                   f'transform="rotate(-40 {x:.0f} {pad - 14})">{E(short[b])}</text>')
    for i, a in enumerate(names):
        y = pad + i * cell
        out.append(f'<text x="{pad - 14}" y="{y + cell / 2 + 8:.0f}" class="lab" text-anchor="end">{E(short[a])}</text>')
        for j, b in enumerate(names):
            x = pad + j * cell
            if a == b:
                out.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cell - 4}" height="{cell - 4}" rx="4" fill="#232323"/>')
                continue
            v = grid[a].get(b)
            if v is None:
                continue
            # diverging: orange (loses) -> gray (50%) -> blue (wins)
            t = (v - 0.5) * 2
            col = f"rgba(51,140,237,{abs(t):.2f})" if t >= 0 else f"rgba(231,102,36,{abs(t):.2f})"
            out.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cell - 4}" height="{cell - 4}" rx="4" fill="#2c2c2c"/>'
                       f'<rect x="{x + 2}" y="{y + 2}" width="{cell - 4}" height="{cell - 4}" rx="4" fill="{col}">'
                       f'<title>{E(a)} beat {E(b)} in {v:.0%} of {games[a][b]} rounds</title></rect>'
                       f'<text x="{x + cell / 2:.0f}" y="{y + cell / 2 + 9:.0f}" class="cellv" text-anchor="middle">{v * 100:.0f}</text>')
    out.append("</svg>")
    return "".join(out)


def scatter(points: list[tuple[str, float, float, str]], xl: str, yl: str, w: int = 1100, h: int = 560) -> str:
    """x = params (log10, 0 params pinned left), y = rating."""
    pl, pr, pt, pb = 110, 60, 30, 70
    xs = [math.log10(max(p, 1)) for _, p, _, _ in points]
    ys = [r for _, _, r, _ in points]
    x0, x1 = 0, max(max(xs) + 0.5, 3)
    y0, y1 = min(ys) - 40, max(ys) + 40
    fx = lambda v: pl + (v - x0) / (x1 - x0) * (w - pl - pr)
    fy = lambda v: h - pb - (v - y0) / (y1 - y0) * (h - pt - pb)
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">',
           f'<line x1="{pl}" x2="{w - pr}" y1="{h - pb}" y2="{h - pb}" class="axis"/>']
    for k in range(int(x1) + 1):
        out.append(f'<text x="{fx(k):.0f}" y="{h - pb + 30}" class="val dim" text-anchor="middle">'
                   f'{"none" if k == 0 else fmt_int(10 ** k)}</text>')
    out.append(f'<text x="{(pl + w - pr) / 2:.0f}" y="{h - 12}" class="lab dim" text-anchor="middle">{E(xl)}</text>')
    for yv in range(int(math.ceil(y0 / 50) * 50), int(y1) + 1, 50):
        out.append(f'<line x1="{pl}" x2="{w - pr}" y1="{fy(yv):.0f}" y2="{fy(yv):.0f}" stroke="#303030"/>'
                   f'<text x="{pl - 12}" y="{fy(yv) + 7:.0f}" class="val dim" text-anchor="end">{yv}</text>')
    out.append(f'<text x="24" y="{(pt + h - pb) / 2:.0f}" class="lab dim" text-anchor="middle" '
               f'transform="rotate(-90 24 {(pt + h - pb) / 2:.0f})">{E(yl)}</text>')
    for (lab, p, r, col), xv in zip(points, xs):
        cx, cy = fx(xv), fy(r)
        left = cx > w - pr - 260  # near the right edge: label on the left of the dot
        out.append(f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="12" fill="{col}" stroke="#191919" stroke-width="2">'
                   f'<title>{E(lab)}: {p:,.0f} params, rating {r:.0f}</title></circle>'
                   f'<text x="{cx - 20 if left else cx + 20:.0f}" y="{cy + 8:.0f}" class="lab" '
                   f'text-anchor="{"end" if left else "start"}">{E(lab)} <tspan class="dim">{r:.0f}</tspan></text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------------------- deck
def auto_awards(order: list[str], B: dict, rating: dict) -> list[dict]:
    def pick(key, rev=False):
        vals = [(n, key(B[n])) for n in order if key(B[n]) is not None]
        return (max if rev else min)(vals, key=lambda t: t[1])[0] if vals else None
    aw = [
        ("Fastest Brain", pick(lambda b: b["latency_ms"]["p99"]), lambda b: f'p99 {b["latency_ms"]["p99"]:.2f} ms'),
        ("Slowest Brain", pick(lambda b: b["latency_ms"]["p99"], True), lambda b: f'p99 {b["latency_ms"]["p99"]:.2f} ms'),
        ("Biggest Brain", pick(lambda b: b["params"], True), lambda b: f'{fmt_int(b["params"])} parameters'),
        ("Most Aggressive", pick(lambda b: b["avg_enemy_dist"]), lambda b: f'{b["avg_enemy_dist"]:.1f} units from the enemy on average'),
        ("Couch Potato", pick(lambda b: b["idle_frac"], True), lambda b: f'standing still {b["idle_frac"]:.0%} of the time'),
        ("Kill Leader", pick(lambda b: b["per_round"]["kills"], True), lambda b: f'{b["per_round"]["kills"]:.2f} kills per round'),
        ("Self-Destruct Button", pick(lambda b: b["per_round"]["self_kills"] + b["per_round"]["hazard_deaths"] or None, True),
         lambda b: f'{b["totals"]["self_kills"] + b["totals"]["hazard_deaths"]} deaths with no help from anyone'),
    ]
    return [{"award": a, "bot": n, "line": f(B[n])} for a, n, f in aw if n]


def build(folder: Path) -> Path:
    S = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
    rpath = folder / "roasts.json"
    R = json.loads(rpath.read_text(encoding="utf-8")) if rpath.is_file() else {}
    B, rating = S["bots"], S["rating"]
    order = sorted(B, key=lambda n: -rating[n])  # standings
    color = {n: COLORS[i] if i < len(COLORS) else "#8a8a8a" for i, n in enumerate(S["meta"]["order"])}
    owner = {n: B[n]["owner"][:1].upper() + B[n]["owner"][1:] for n in B}
    short = {n: f"{n}" for n in B}
    if not rpath.is_file():
        tmpl = {"title": "The Bot League", "subtitle": "", "closing": "",
                "bots": {n: {"approach": "", "roasts": ["", "", ""], "highlight": "", "blooper": ""} for n in order},
                "awards": auto_awards(order, B, rating)}
        (folder / "roasts.template.json").write_text(json.dumps(tmpl, indent=1), encoding="utf-8")
    RB = R.get("bots", {})
    total_rounds = sum(b["rounds"] for b in B.values()) // 2

    slides: list[tuple[int, str]] = []  # (seconds, html)
    meta: list[dict] = []  # per slide, for the video composer

    def add(secs: int, h: str, **m) -> None:
        slides.append((secs, h))
        meta.append(m)

    add(8, f'''<div class="title"><div class="kicker">Christmas {E(S["meta"]["date"][:4])} · {len(B)} bots · {total_rounds:,} simulated rounds</div>
<h1>{E(R.get("title", "The Bot League"))}</h1><p class="sub">{E(R.get("subtitle", "Everyone's AI, judged by a computer. Feelings were not consulted."))}</p></div>''', kind='title')

    rows = "".join(
        f'<tr><td class="rank">{i + 1}</td><td><span class="dot" style="background:{color[n]}"></span>{E(n)}</td>'
        f'<td class="dim">{E(owner[n])}</td><td class="num">{rating[n]:.0f}</td><td class="num">{pct(B[n]["duel"]["win_rate"])}</td>'
        f'<td class="num">{B[n]["per_round"]["kills"]:.2f}</td><td class="num">{B[n]["latency_ms"]["p99"]:.2f} ms</td>'
        f'<td class="num">{fmt_int(B[n]["params"])}</td></tr>' for i, n in enumerate(order))
    add(14, f'''<h2>Final standings <span class="dim">(sim round-robin)</span></h2>
<table class="tbl"><tr><th></th><th>Bot</th><th>Who</th><th class="num">Rating</th><th class="num">Duel win</th>
<th class="num">Kills/round</th><th class="num">p99 think</th><th class="num">Params</th></tr>{rows}</table>
<p class="foot">Rating: Bradley-Terry on {S["meta"]["duel_rounds_per_pair"]} duel rounds per pair, Elo scale. 1500 = average.</p>''', kind='standings')

    for n in reversed(order):  # worst first, champion last
        b, rb = B[n], RB.get(n, {})
        roasts = [r for r in rb.get("roasts", []) if r]
        lm = b["latency_ms"]
        place = order.index(n) + 1
        facts = [("Parameters", fmt_int(b["params"])), ("Lines of code", f'{b["loc"]:,}'),
                 ("Model size", fmt_bytes(b["model_bytes"]) if b["model_bytes"] else "no model"),
                 ("Python files", str(b["py_files"])), ("Obs version", f'v{b.get("obs_version", "?")}'),
                 ("Imports", ", ".join([d for d in b["deps"] if d not in ("bfu_sim", "training", "tournament")][:3])
                  + (" …" if len(b["deps"]) > 3 else "") or "nothing")]
        tiles = "".join(f'<div class="tile"><div class="tv{" small" if len(v) > 12 else ""}">{E(v)}</div><div class="tl">{E(k)}</div></div>' for k, v in facts)
        add(15, f'''<div class="who" style="--c:{color[n]}"><div class="place">#{place} of {len(order)}</div>
<h1>{E(owner[n])}</h1><div class="botname">{E(n)}</div>
<p class="approach">{E(rb.get("approach") or "Approach: see code. The code declined to comment.")}</p>
<div class="tiles">{tiles}</div>{f'<p class="roast">{E(roasts[0])}</p>' if roasts else ""}</div>''', kind='who', bot=n)

        kc = b.get("kill_causes") or {}
        kc_s = ", ".join(f"{v} by {k.replace('_', ' ')}" for k, v in sorted(kc.items(), key=lambda t: -t[1])) or "none"
        dc = b.get("death_causes") or {}
        dc_s = ", ".join(f"{v} {k.replace('_', ' ').replace('self:', 'own ')}" for k, v in sorted(dc.items(), key=lambda t: -t[1])) or "never died"
        stats = [("Duel win rate", pct(b["duel"]["win_rate"])), ("Kills / round", f'{b["per_round"]["kills"]:.2f}'),
                 ("Think time median", f'{lm["median"]:.2f} ms'), ("p99 / worst", f'{lm["p99"]:.1f} / {lm["max"]:.1f} ms'),
                 ("Standing still", pct(b["idle_frac"])), ("Avg distance to enemy", f'{b["avg_enemy_dist"]:.1f}'),
                 ("Kills by", kc_s), ("Deaths", dc_s), ("Nemesis", b.get("nemesis") or "nobody")]
        if b["ffa"]["win_rate"] is not None:
            stats.insert(1, ("FFA win rate", pct(b["ffa"]["win_rate"])))
        st = "".join(f'<div class="srow"><span>{E(k)}</span><b>{E(v)}</b></div>' for k, v in stats)
        for kind, secs in (("highlight", 25), ("blooper", 20)):
            c = b.get("clips", {}).get(kind)
            if not c:
                continue
            seat_lines = " · ".join(f'{E(nm)} = {CHARACTERS[S["meta"]["order"].index(nm) % 6]}' for nm in c["names"])
            cap = rb.get(kind) or (f'{n}: {c["kills"]} kill(s) on {c["arena"]}' if kind == "highlight" else
                                   f'{n}, {"self-destructing" if c["self_kill"] else "thinking very hard"} on {c["arena"]}')
            roast = roasts[1 if kind == "highlight" else 2] if len(roasts) > (1 if kind == "highlight" else 2) else ""
            side = st if kind == "highlight" else (f'<p class="roast big">{E(roast)}</p>' if roast else "")
            add(secs, f'''<div class="clipwrap"><div class="clip" data-replay="{E(c["file"])}"></div>
<div class="side"><div class="kicker" style="color:{color[n]}">{E(owner[n])} · {"the tape" if kind == "highlight" else "the blooper reel"}</div>
<h2>{E(cap)}</h2><div class="seats">{seat_lines}</div>{side}
{f'<p class="roast">{E(roast)}</p>' if (roast and kind == "highlight") else ""}</div></div>''', kind='clip', bot=n, clip=kind, file=c['file'], meta=c)

    names = S["meta"]["order"]
    if len(names) >= 2:
        add(15, f'''<h2>Who beats whom <span class="dim">(row's win % vs column, duels)</span></h2>
<div class="center">{grid_chart(order, S["duel_grid"], S["duel_games"], short)}</div>''', kind='grid')
    lat_rows = [(n, B[n]["latency_ms"]["median"], color[n]) for n in sorted(B, key=lambda k: B[k]["latency_ms"]["p99"])]
    add(14, f'''<h2>Think time per tick <span class="dim">(solid = median, faded = p99)</span></h2>
{bar_chart(lat_rows, "ms", second={n: B[n]["latency_ms"]["p99"] for n in B}, second_label="p99", limit=5.0)}''', kind='latency')
    add(14, f'''<h2>Does a bigger brain help?</h2>
{scatter([(n, B[n]["params"], rating[n], color[n]) for n in order], "parameters (log scale)", "rating")}''', kind='scatter')
    style_rows = "".join(
        f'<tr><td><span class="dot" style="background:{color[n]}"></span>{E(n)}</td>'
        f'<td class="num">{B[n]["per_round"]["kills"]:.2f}</td><td class="num">{B[n]["per_round"]["throws"]:.1f}</td>'
        f'<td class="num">{B[n]["per_round"]["dashes"]:.1f}</td><td class="num">{B[n]["per_round"]["slashes"]:.1f}</td>'
        f'<td class="num">{pct(B[n]["idle_frac"])}</td><td class="num">{B[n]["speed_units_s"]:.1f}</td>'
        f'<td class="num">{B[n]["avg_enemy_dist"]:.1f}</td><td class="num">{B[n]["charge_s"]["max"]:.1f}s</td></tr>' for n in order)
    add(14, f'''<h2>Play style <span class="dim">(per round)</span></h2>
<table class="tbl"><tr><th>Bot</th><th class="num">Kills</th><th class="num">Throws</th><th class="num">Dashes</th>
<th class="num">Slashes</th><th class="num">Idle</th><th class="num">Speed</th><th class="num">Enemy dist</th>
<th class="num">Longest aim</th></tr>{style_rows}</table>''', kind='style')

    for a in R.get("awards") or auto_awards(order, B, rating):
        if a.get("bot") not in B:
            continue
        ak = sum(1 for m in meta if m.get("kind") == "award")
        art_img = f'<img class="artimg" src="art/award_{ak}.png">' if (folder / "art" / f"award_{ak}.png").is_file() else '<div class="art"></div>'
        add(8, f'''<div class="award">{art_img}<div class="kicker">Award</div><h1>{E(a["award"])}</h1>
<div class="botname" style="color:{color[a["bot"]]}">{E(a["bot"])} <span class="dim">· {E(owner[a["bot"]])}</span></div>
<p class="roast big">{E(a.get("line", ""))}</p></div>''', kind='award', bot=a['bot'], award=a['award'], line=a.get('line', ''))
    champ = order[0]
    add(20, f'''<div class="title"><div class="kicker">Champion</div><h1 style="color:{color[champ]}">{E(owner[champ])}</h1>
<div class="botname">{E(champ)}</div><p class="sub">{E(R.get("closing", "Congratulations. It is still just a sim."))}</p></div>''', kind='champion', bot=champ)

    body = "".join(f'<section class="slide" data-secs="{s}">{h}</section>' for s, h in slides)
    (folder / "slides.json").write_text(json.dumps([{**m, "secs": sec} for (sec, _), m in zip(slides, meta)], indent=1,
                                                   default=str), encoding="utf-8")
    out = folder / "index.html"
    out.write_text(PAGE.replace("{{BODY}}", body).replace("{{TITLE}}", E(R.get("title", "Bot League recap"))), encoding="utf-8")
    return out


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{{TITLE}}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#191919;--ink:#efefef;--dim:#9c9c9c;--line:#303030}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:#0f0f0f;color:var(--ink);font-family:"Segoe UI",system-ui,sans-serif;overflow:hidden}
#stage{position:absolute;left:50%;top:50%;width:1920px;height:1080px;transform-origin:0 0}
.slide{position:absolute;inset:0;padding:80px 110px;background:var(--bg);display:none;flex-direction:column;justify-content:center}
.slide.on{display:flex}
h1{font-size:120px;margin:0;line-height:1.02;letter-spacing:-2px;text-wrap:balance}h2{font-size:58px;margin:0 0 36px}
.kicker{font-size:30px;text-transform:uppercase;letter-spacing:4px;color:var(--dim);margin-bottom:20px}
.sub{font-size:44px;color:var(--dim);max-width:1500px}.dim{color:var(--dim);font-weight:400}
.title,.award{text-align:center;align-items:center;display:flex;flex-direction:column}
.title .sub,.award .roast{margin-left:auto;margin-right:auto}
.award .art{width:520px;height:520px;margin-bottom:24px}
.award .artimg{width:500px;height:500px;object-fit:cover;border-radius:28px;margin-bottom:28px;box-shadow:0 20px 60px rgba(0,0,0,.55)}.award h1{font-size:96px}
.botname{font-size:52px;font-weight:600;margin-top:10px}
.who h1{color:var(--c)}.place{font-size:34px;color:var(--dim)}
.approach{font-size:40px;max-width:1600px;margin:34px 0}
.tiles{display:grid;grid-template-columns:repeat(6,1fr);gap:20px;margin:10px 0 30px}
.tile{background:#232323;border-radius:12px;padding:22px}.tv{font-size:40px;font-weight:700;word-break:break-word}.tl{font-size:24px;color:var(--dim);margin-top:6px}
.roast{font-size:44px;font-style:italic;color:#f2c27a;max-width:1650px;margin:18px 0 0}.roast.big{font-size:52px}
.clipwrap{display:grid;grid-template-columns:1120px 1fr;gap:44px;height:100%;align-items:center}
.clip{width:1120px;height:900px;border-radius:14px;overflow:hidden;background:#000}.clip iframe{width:100%;height:100%;border:0}
.side h2{font-size:42px;margin-bottom:12px}.seats{font-size:22px;color:var(--dim);margin-bottom:16px}
.srow{display:flex;justify-content:space-between;gap:20px;font-size:25px;padding:6px 0;border-bottom:1px solid var(--line)}.srow span{color:var(--dim)}.srow b{text-align:right}
.side .roast{font-size:32px}.side .roast.big{font-size:44px}.tv.small{font-size:26px}
.tbl{border-collapse:collapse;font-size:36px;width:100%}.tbl th{font-size:26px;color:var(--dim);text-align:left;font-weight:500;padding:10px 18px;border-bottom:1px solid #474747}
.tbl td{padding:14px 18px;border-bottom:1px solid var(--line)}.num{text-align:right}.rank{color:var(--dim);width:60px}
.dot{display:inline-block;width:22px;height:22px;border-radius:50%;margin-right:16px;vertical-align:-2px}
.foot{font-size:24px;color:var(--dim);margin-top:26px}
.center{display:flex;justify-content:center}
.chart{width:100%;max-height:800px}.chart.grid{width:auto;height:820px}
.chart .lab{fill:var(--ink);font-size:26px}.chart .val{fill:var(--ink);font-size:22px}.chart .dim{fill:var(--dim)}.chart .in{fill:#fff;font-weight:700}
.chart .cellv{fill:#fff;font-size:44px;font-weight:700}.chart .limit{stroke:#eb6263;stroke-width:2;stroke-dasharray:8 6}.chart .axis{stroke:#474747;stroke-width:2}
#bar{position:fixed;left:0;bottom:0;height:5px;background:#338ced;width:0}
#hud{position:fixed;right:16px;bottom:12px;font-size:14px;color:#666}
</style></head><body><div id="stage">{{BODY}}</div><div id="bar"></div><div id="hud"></div>
<script>
const slides=[...document.querySelectorAll('.slide')];let i=0,paused=false,t0=0,left=0;
const stage=document.getElementById('stage'),bar=document.getElementById('bar'),hud=document.getElementById('hud');
function fit(){const s=Math.min(innerWidth/1920,innerHeight/1080);stage.style.transform=`scale(${s}) translate(-50%,-50%)`;}
addEventListener('resize',fit);fit();
const base=location.pathname.replace(/[^/]*$/,'');
const HIDE='#tab-replay,#tab-playtest,#tab-botmatch,#replay-controls,#history-sidebar,#match-sidebar,#status-toast,#drop-overlay,#replay-empty,.tabs,header,nav{display:none!important}.workspace{display:block!important;height:100vh!important}.stage-column{width:100%!important;height:100vh!important}#canvas-wrap{width:100%!important;height:100%!important}';
function mountClip(el){if(el.firstChild)return;const f=document.createElement('iframe');
 f.src='/?mode=replay&replay='+encodeURIComponent(base+el.dataset.replay);
 f.onload=()=>{try{const d=f.contentDocument,st=d.createElement('style');st.textContent=HIDE;d.head.appendChild(st);
  setTimeout(()=>{d.querySelectorAll('[id^=tab-]').forEach(x=>{const p=x.parentElement;if(p&&p!==d.body)p.style.display='none'})},300);
  /* loop: restart the replay when it ends */
  setInterval(()=>{const b=d.getElementById('winner-banner');if(b&&!b.classList.contains('hidden')){setTimeout(()=>{const again=d.getElementById('btn-replay-again');again&&again.click()},2500)}},2600);
 }catch(e){}};el.appendChild(f);}
function unmount(){document.querySelectorAll('.clip').forEach(c=>{if(!c.closest('.on'))c.innerHTML=''});}
function show(k){i=(k+slides.length)%slides.length;slides.forEach((s,j)=>s.classList.toggle('on',j===i));
 unmount();slides[i].querySelectorAll('.clip').forEach(mountClip);left=+slides[i].dataset.secs*1000;t0=performance.now();}
function tick(now){if(!paused){const el=now-t0;bar.style.width=Math.min(100,el/left*100)+'%';if(el>=left)show(i+1);}
 else{t0=now-(left*parseFloat(bar.style.width||0)/100);}hud.textContent=`${i+1}/${slides.length}${paused?' · paused':''}`;requestAnimationFrame(tick);}
addEventListener('keydown',e=>{if(e.key==='ArrowRight'||e.key===' '||e.key==='PageDown')show(i+1);
 else if(e.key==='ArrowLeft'||e.key==='PageUp')show(i-1);else if(e.key==='p'||e.key==='P')paused=!paused;
 else if(e.key==='f'||e.key==='F')document.documentElement.requestFullscreen();});
addEventListener('click',e=>{if(!e.target.closest('.clip'))show(i+1)});
const still=new URLSearchParams(location.search).get('still');
if(new URLSearchParams(location.search).get('clear')){const st=document.createElement('style');st.textContent='html,body,.slide{background:transparent!important}';document.head.appendChild(st);}
if(still!==null){document.getElementById('bar').style.display='none';hud.style.display='none';paused=true;
 const k=+still;slides.forEach((s,j)=>s.classList.toggle('on',j===k));
 const c=slides[k].querySelector('.clip');window.__clipRect=null;
 if(c){const r=c.getBoundingClientRect(),st=stage.getBoundingClientRect(),sc=st.width/1920;
  window.__clipRect={x:Math.round((r.left-st.left)/sc),y:Math.round((r.top-st.top)/sc),w:Math.round(r.width/sc),h:Math.round(r.height/sc)};}
 const ab=slides[k].querySelector('.art');window.__artRect=null;
 if(ab){const r=ab.getBoundingClientRect(),st=stage.getBoundingClientRect(),sc=st.width/1920;
  window.__artRect={x:Math.round((r.left-st.left)/sc),y:Math.round((r.top-st.top)/sc),w:Math.round(r.width/sc),h:Math.round(r.height/sc)};}
 window.__ready=true;}
else{show(0);requestAnimationFrame(tick);}
</script></body></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(build(Path(sys.argv[1])))
