"""D184: Allen's ideas as a checklist (IDEAS.md), so none is dropped halfway. ("I'm throwing a lot of ideas at you, but that doesn't mean I don't want to finish up the previous ideas too.")

  python -m allen_bot.ideas        what is open or running, and what is wrong with the list
  python -m allen_bot.ideas new    Allen's messages since the list was last gone through (Windows PC: Claude Code's own logs)"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRY = 3_000_000
LOGS = Path.home() / ".claude/projects/C--Users-Allen-src-bfu-bots"


def rows(text: str) -> list[tuple[str, ...]]:
    r = [tuple(c.strip() for c in l.strip()[1:-1].split("|")) for l in text.splitlines() if re.match(r"\|\s*\d+\s*\|", l)]
    return [(*x, "", "", "", "")[:5] for x in r]


def problems(text: str, log: str) -> list[str]:
    out, rs = [], rows(text)
    if [r[0] for r in rs] != [str(i + 1) for i in range(len(rs))] or not rs:
        out.append("rows must be numbered 1, 2, 3 ... without gaps: a row went missing")
    for n, idea, status, proof, nxt in rs:
        what = f"#{n} {idea[:80]}"
        if status not in ("in", "running", "open", "out"):
            out.append(f"{what}: unknown status {status!r}")
        if status in ("in", "out") and not proof:
            out.append(f"{what}: '{status}' without the D-number that shows it")
        if status in ("open", "running") and not nxt:
            out.append(f"{what}: no next step")
        out += [f"{what}: {d} is not in DESIGN_LOG.md" for d in re.findall(r"D\d+", proof) if not re.search(rf"\b{d}\b", log)]
    return out


def check(train_args: list[str], say=print, idea: str | None = None) -> list[str]:
    """A long run has to say which idea it tests."""
    text = (HERE / "IDEAS.md").read_text(encoding="utf8"); bad = problems(text, (HERE / "DESIGN_LOG.md").read_text(encoding="utf8"))
    total = int(float(train_args[train_args.index("--total") + 1])) if "--total" in train_args else TRY + 1
    if total <= TRY:
        return bad
    idea = os.environ.get("IDEA", "") if idea is None else idea
    hit = [r for r in rows(text) if r[0] == idea]
    if not hit:
        return bad + ["which idea does this run test? IDEA=<row of IDEAS.md>"]
    if hit[0][2] in ("in", "out"):
        bad.append(f"IDEA={idea} is already '{hit[0][2]}': {hit[0][1][:80]}. Reopen the row first")
    say(f"tests idea #{idea}: {hit[0][1][:100]}")
    return bad


def new(since: str) -> list[tuple[str, str]]:
    out, seen = [], set()
    for f in LOGS.glob("*.jsonl"):
        for l in f.open(encoding="utf8", errors="ignore"):
            if '"timestamp":"' not in l or ('"type":"user"' not in l and '"queued_command"' not in l):
                continue
            try:
                d = json.loads(l)
            except ValueError:
                continue
            if d.get("isSidechain") or d.get("isMeta") or d.get("timestamp", "")[:16] <= since:
                continue
            a = d.get("attachment") or {}
            c = d.get("message", {}).get("content", "") if d.get("type") == "user" else a.get("prompt", "") if a.get("type") == "queued_command" else ""
            for t in [c] if isinstance(c, str) else [b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text"]:
                t = re.sub(r"<system-reminder>.*?</system-reminder>", "", t, flags=re.S).strip()
                if t and t[:150] not in seen and "NOT USER INPUT" not in t[:200] and "task-notification" not in t[:300] and not t.startswith(("<", "This session is being", "Tool loaded", "[Request", "Base directory", "One of your commands", "While bypass")):
                    seen.add(t[:150]); out.append((d["timestamp"][:16], t))
    return sorted(out)


if __name__ == "__main__":
    T = (HERE / "IDEAS.md").read_text(encoding="utf8")
    if sys.argv[1:] == ["new"]:
        m = new(re.search(r"^Read up to: (\S+)", T, re.M)[1]); print("\n".join(f"{a} {t[:600]}" for a, t in m) or "nothing new"); sys.exit(0)
    R = rows(T); p = problems(T, (HERE / "DESIGN_LOG.md").read_text(encoding="utf8"))
    for s in ("running", "open"):
        for r in R:
            if r[2] == s: print(f"{s:7s} #{r[0]:2s} {r[1][:78]} -> {r[4][:110]}")
    print({s: sum(r[2] == s for r in R) for s in ("in", "running", "open", "out")}); print("\n".join(p) or "list ok"); sys.exit(bool(p))
