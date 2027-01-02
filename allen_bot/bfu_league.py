"""`bfu league`: the one list of who is in the league (league.toml), and the same net files on both machines.
Allen, 2026-12-31: "All the meta bots should always just be in the league", in generations, without the tournament bots. Until then every run carried a list of its own, and the newest practice bots were in none of them."""
from __future__ import annotations

import hashlib
import re
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIST = HERE / "league.toml"
AT = "~/.bfu/league"
KINDS = ("flagship", "meta")
NEVER = {"ian", "ammar", "chiraag", "self-play a", "self_play_a"}  # the test: nothing trains against them


def read(f: Path = LIST) -> dict[str, dict]:
    """{name: {kind, gen, box, win, sum}}; bots that are out are not in it"""
    d = tomllib.loads(f.read_text(encoding="utf-8"))
    out = {}
    for kind in KINDS:
        for n, x in d.get(kind, {}).items():
            if n in out:
                raise ValueError(f"{n} is in {f.name} twice")
            if n.lower() in NEVER:
                raise ValueError(f"{n} is a tournament bot: they are the test and never in the league")
            if not re.fullmatch(r"[A-Za-z0-9_]+", n) or not re.fullmatch(r"[0-9a-f]{16}", x.get("sum", "")):
                raise ValueError(f"{f.name}: {n} needs a plain name and the sum of its file")
            out[n] = dict(kind=kind, **x)
    return out


def shares(kind: str, f: Path = LIST) -> list[str]:
    """[shares.flagship] or [shares.meta] of league.toml as --pool-split wants it: practice, strong, rest, slipping. The one place that says who gets how much of the time"""
    x = tomllib.loads(f.read_text(encoding="utf-8")).get("shares", {}).get(kind, {}); names = ("practice", "strong", "rest", "slipping")
    if sorted(x) != sorted(names) or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in x.values()) or abs(sum(x.values()) - 1) > 1e-6:
        raise ValueError(f"{f.name}: [shares.{kind}] needs {', '.join(names)}, together 1")
    return [f"{x[n]:g}" for n in names]


def pool(f: Path = LIST) -> dict[str, float]:
    """what [pool] league = 1 stands for, besides the practice bots"""
    return {f"past:{AT}/{n}.pt": 1 for n in read(f)}


def families(pool: list[str], f: Path = LIST) -> list[int]:
    """Row 230: one number for every opponent; the same bot at several steps of its training (`of` in league.toml) has the same one, and together they get one bot's time. [] if nobody in the pool has a relative there"""
    L = read(f)
    who = [L[m[1]].get("of", m[1]) if (m := re.fullmatch(rf"past:(?:(?:pc|laptop):)?{re.escape(AT)}/(\w+)\.pt", k)) and m[1] in L else k for k in pool]
    first = {x: i for i, x in reversed(list(enumerate(who)))}
    return [first[x] for x in who] if len(first) < len(who) else []


def strong(f: Path = LIST, least: int = 10) -> set[str]:
    """D303: every flagship, and the newest generation of meta bots; with the one before it while the newest has under `least` bots.
    Of a bot that is in the league at several steps of its training (`of`, `at`: D317) only the furthest: up to 20 of each would leave the flagships next to nothing of this share"""
    L = read(f); out = {n for n, x in L.items() if x["kind"] == "flagship"}; new: set[str] = set()
    for g in sorted({x.get("gen", 0) for x in L.values() if x["kind"] == "meta"}, reverse=True):
        if len(new) >= least:
            break
        far: dict[str, str] = {}
        for n, x in L.items():
            if x["kind"] == "meta" and x.get("gen", 0) == g and ((o := x.get("of", n)) not in far or x.get("at", 0) > L[far[o]].get("at", 0)):
                far[o] = n
        new |= set(far.values())
    return {f"past:{AT}/{n}.pt" for n in out | new}


def lacks(m: str, B, f: Path = LIST) -> list[str]:
    """whose file is not on machine m, or is another one"""
    got = dict(x.split()[::-1] for x in B.text(B.on(m, f"mkdir -p {AT} && cd {AT} && for f in *.pt; do [ -e $f ] && echo $( (sha256sum $f 2>/dev/null || shasum -a 256 $f) | cut -c1-16) ${{f%.pt}}; done")).splitlines() if len(x.split()) == 2)
    return [n for n, x in read(f).items() if got.get(n) != x["sum"]]


def sync(m: str, B, say=print) -> None:
    """every net of the list on machine m, taken from the other one"""
    if not (want := lacks(m, B)):
        return
    other = B.MACHINES[m == "pc"]
    if gone := sorted(set(want) & set(lacks(other, B))):
        raise B.Bad(f"on neither machine as it is in league.toml: {', '.join(gone)}")
    for n in want:
        B.put(m, f"{AT}/{n}.pt", B.fetch(other, f"{AT}/{n}.pt"))
    say(f"league: {len(want)} nets copied to the {m}")


def game(B, say=print) -> None:
    """Every bot of the list into the laptop's game, so that Allen can play it from the page (bfu_meta.py)"""
    import json

    import bfu_meta
    import bfu_play
    L = read()
    gone = bfu_play.league_in_game({n: dict(sum=x["sum"], title=x.get("title")) for n, x in L.items()}, B, say)
    f = bfu_meta.file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({n: x["sum"] for n, x in L.items() if n not in gone}), encoding="utf-8")
    say(f"laptop: {len(L) - len(gone)} of {len(L)} can be played from the page with all jobs")


def show(B) -> None:
    L = read()
    for kind in KINDS:
        for g in sorted({x.get("gen", 0) for x in L.values() if x["kind"] == kind}):
            own = {n: x for n, x in L.items() if x["kind"] == kind and x.get("gen", 0) == g}
            print(f"\n{'FLAGSHIPS' if kind == 'flagship' else f'META BOTS, GEN {g}'} ({len(own)})")
            for n, x in sorted(own.items(), key=lambda i: (i[1].get("box", ""), -i[1].get("win", 0))):
                print(f"  {n:10s} {x.get('box', '-'):32s}" + (f" {x['win']:3.0f}% against PC_s55" if "win" in x else "") + (f"   {x['note']}" if x.get("note") else ""))
    out = tomllib.loads(LIST.read_text(encoding="utf-8")).get("out", {})
    print("\nOUT, on purpose: " + "; ".join(f"{n} ({w})" for n, w in out.items()))


def replaced(s: str, new: str, old: list[str], box: str, why: str) -> str:
    """The text of league.toml with `old` taken out for `new` (Allen, 2026-12-31: "If the bot devolves into a different form of playstyle, but it ends up performing better than the bot that was tuned for that specific playstyle, we could just replace it").
    Only a meta bot of the same box; its file stays, and under [out] it says who took its place"""
    d = tomllib.loads(s)
    for n in old:
        x = d["meta"].get(n)
        if x is None:
            raise ValueError(f"{n} is no meta bot of the league: only those are replaced, a flagship stays")
        if x.get("box") != box:
            raise ValueError(f"{n} plays another way ({x.get('box')}): {new} takes the place of bots of its own box, {box}")
        s, k = re.subn(rf"(?m)^{n} = \{{.*\}}\n?", "", s)
        assert k == 1, n
        s = s.rstrip("\n") + f'\n{n} = "{why}, {new} took its place"\n'
    if list(tomllib.loads(s))[-1] != "out" or any(n not in tomllib.loads(s)["out"] for n in old):
        raise ValueError("[out] has to be the last part of league.toml")
    return s


def with_line(s: str, kind: str, row: str) -> str:
    """The text of league.toml with one more line under [kind]"""
    head = f"[{kind}]\n"
    i = s.index(head) + len(head)
    j = s.find("\n[", i)
    j = len(s) if j < 0 else j + 1
    return s[:j].rstrip("\n") + "\n" + row + ("\n" + s[j:] if j < len(s) else "")


def put_in(n: str, m: str, path: str, says: str, kind: str, B) -> None:
    """One net onto both machines, and its line into league.toml. says: what stands there before its sum"""
    b = B.fetch(m, path)
    for k in B.MACHINES:
        B.put(k, f"{AT}/{n}.pt", b)
    LIST.write_text(with_line(LIST.read_text(encoding="utf-8"), kind, f'{n} = {{ {says}sum = "{hashlib.sha256(b).hexdigest()[:16]}" }}\n'), encoding="utf-8")
    read()


def from_stages(plan: str, gen: int, runs: dict, book: dict, have: set[str]) -> list[tuple[str, str, str]]:
    """Row 225 (Allen, 2027-01-01: "every single checkpointed bot can be added into our league"): (name, file, what it is) of every net of a plan with style_every that kept its style and is not in yet"""
    out = []
    for n, looks in book.items():
        for x in looks:
            of, at = f"G{gen}_{re.sub(r'^[A-Z]_', '', runs[n]['arm'])}", x["at"] // 1_000_000; name = f"{of}_{at}"
            if not x["lost"] and name not in have:
                out.append((name, f"~/src/bfu-{plan}/{x['net']}", f'gen = {gen}, of = "{of}", at = {at}, box = "{runs[n]["style"]}", '))
    return out


def stages(plan: str, gen: int, B) -> int:
    import json
    m, _ = B.find_plan(plan)
    p = json.loads(B.fetch(m, f"~/src/bfu-{plan}/plan.json"))
    if not p.get("style_every"):
        raise B.Bad(f"{plan} does not train in steps (style_every)")
    book = json.loads(B.fetch(m, f"~/src/bfu-{plan}/out/stages.json"))
    runs = {n: dict(arm=r["arm"], style=p["says"][r["arm"]]["style"]) for n, r in p["runs"].items()}
    new = from_stages(plan, gen, runs, book, set(read()) | set(tomllib.loads(LIST.read_text(encoding="utf-8")).get("out", {})))
    for n, path, says in new:
        put_in(n, m, path, says, "meta", B)
        print(f"in: {n}", flush=True)
    print(f"{len(new)} new bots from {plan}" + (". Commit allen_bot/league.toml, then `bfu league`" if new else ""))
    return 0


def main(a, B) -> int:
    if a.what == "stages":
        if not a.net:
            raise B.Bad("bfu league stages PLAN [--gen 3]")
        return stages(a.net, a.gen or 3, B)
    if a.what == "add":
        if not (x := re.fullmatch(r"(\w+)=((?:pc|laptop):.+\.pt)", a.net or "")):
            raise B.Bad("bfu league add NAME=laptop:~/.../net.pt --box \"slash many close open\" [--gen 0] [--win 61] [--flagship]")
        n, (m, path) = x.group(1), x.group(2).split(":", 1)
        if n in read() or n in tomllib.loads(LIST.read_text(encoding="utf-8")).get("out", {}):
            raise B.Bad(f"{n} is in the league already. Another net gets another name: a run of before has to mean the same bot")
        if not a.box and not a.flagship:
            raise B.Bad('--box "slash many close open": how it plays, by bfu style')
        old = [x for x in (a.replaces or "").split(",") if x]
        s = LIST.read_text(encoding="utf-8")
        if old:
            if len((a.why or "").split()) < 3 or '"' in a.why:
                raise B.Bad('--why "85 against 48 over the three main bots": what it is better by, on the same rounds')
            try:
                s = replaced(s, n, old, a.box, a.why)
            except ValueError as e:
                raise B.Bad(str(e)) from None
        b = B.fetch(m, path)
        for k in B.MACHINES:
            B.put(k, f"{AT}/{n}.pt", b)
        if bool(a.of) != (a.at is not None) or a.of and not re.fullmatch(r"\w+", a.of):
            raise B.Bad("--of L300 --at 200: a save of the bot L300 at 200M steps. All saves of one bot share one bot's time")
        says = f"gen = {a.gen}, " * (not a.flagship) + (f'of = "{a.of}", at = {a.at}, ' if a.of else "") + (f'box = "{a.box}", ' if a.box else "") + (f"win = {a.win:g}, " if a.win is not None else "")
        LIST.write_text(with_line(s, "flagship" if a.flagship else "meta", f'{n} = {{ {says}sum = "{hashlib.sha256(b).hexdigest()[:16]}" }}\n'), encoding="utf-8")
        read()
        if old:
            print(f"out, their files stay: {', '.join(old)}")
        print(f"{n} is in the league on both machines. Commit allen_bot/league.toml, the next plan with league = 1 trains against it. Then `bfu league`: Allen can play it from the page")
        return 0
    show(B)
    for m in B.MACHINES:
        try:
            sync(m, B)
            print(f"{m}: all {len(read())} nets are there")
        except B.Bad as e:
            print(f"{m}: {e}")
    try:
        game(B)
    except B.Bad as e:
        print(f"the game: {e}")
    return 0
