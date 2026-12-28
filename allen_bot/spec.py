"""D181: is it what Allen asked for? Our other checks only ask whether what we built works.

D177 left out four things Allen had asked for (switches, water, crates, its own net), called itself "built your way", passed every test and trained.
The table in SPEC_AUTOROUTER.md holds the words; this reads it.   python -m allen_bot.spec [SPEC_X.md]"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = {"--goals": "SPEC_AUTOROUTER.md"}  # training flag -> what was asked
TRY = 3_000_000  # steps: shorter runs are for trying parts out


def rows(text: str) -> list[tuple[str, str, str, str]]:
    r = [tuple(c.strip() for c in l.strip().strip("|").split("|")) for l in text.splitlines() if re.match(r"\|\s*\d+\s*\|", l)]
    return [(*x, "", "", "")[:4] for x in r]


def problems(text: str) -> list[str]:
    """What stands between this build and what was asked."""
    out, rs = [], rows(text)
    if not rs:
        return ["no rows: nothing says what was asked"]
    for n, words, status, proof in rs:
        what = f"#{n} {words[:110]}"
        if status == "done":
            m = re.search(r"(test_\w+\.py)::(test_\w+)", proof)
            f = HERE / m[1] if m else None
            if not m or not f.exists() or not re.search(rf"^def {m[2]}\(", f.read_text(encoding="utf8"), re.M):
                out.append(f"{what}: called done, but no such test: {proof or 'none named'}")
        elif status == "later":
            if '"' not in proof:
                out.append(f"{what}: put off without Allen's words agreeing to it")
        else:
            out.append(f"{what}: {'not built' if status == 'open' else 'unknown status ' + repr(status)}")
    return out


def check(train_args: list[str], say=print) -> list[str]:
    total = int(float(train_args[train_args.index("--total") + 1])) if "--total" in train_args else TRY + 1
    bad = []
    for flag, name in SPECS.items():
        if flag in train_args:
            p = problems((HERE / name).read_text(encoding="utf8"))
            for x in p:
                say(f"{'FAIL' if total > TRY else 'open'} asked for: {x}")
            if p and total > TRY:
                bad.append(f"{flag} is not what Allen asked for yet: {len(p)} open in {name}. Up to {TRY // 1_000_000}M steps is fine for trying parts")
    return bad


if __name__ == "__main__":
    p = problems((HERE / (sys.argv[1] if len(sys.argv) > 1 else "SPEC_AUTOROUTER.md")).read_text(encoding="utf8"))
    print("\n".join(p) or "everything asked for is built and has its test"); sys.exit(bool(p))
