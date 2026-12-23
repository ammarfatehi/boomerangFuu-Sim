"""Find tournament bots: built-ins, `submissions/<folder>/`, and the central bot registry
(`~/.bfu/bots.json`, or `$BFU_BOTS`; legacy fallback: `bots.local.json`). Registry bots load as `reg:<id>`.

A submission is a folder under `submissions/` (gitignored) holding a `bot.json`:

    {"name": "Allen v2", "owner": "allen", "spec": "submission_v2.py:AllenBotV2", "character": "carrot"}

`spec` is relative to the folder (anything `training.agents.load_agent` takes: .onnx, .pt, .npz,
file.py[:Class]). The folder itself goes on sys.path, so a bot script can import its own helper
modules. A folder without bot.json but with exactly one model or .py file at its top level is
accepted too, named after the folder.

Build an event config from everything found:
    python -m tournament.submissions --out tournament/event_config.json [--builtins] [--local]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS_DIR = REPO_ROOT / "submissions"
LOCAL_BOTS = REPO_ROOT / "bots.local.json"  # legacy; used only when the central registry is missing
# Central bot registry shared by every checkout (Bot Match, tournaments, real_match, playtest servers).
REGISTRY = Path(os.environ.get("BFU_BOTS") or Path.home() / ".bfu" / "bots.json")
MODEL_EXTS = {".onnx", ".npz", ".pt", ".pth", ".ts"}
# What a bot can look like in a match (viewer ids); the first twelve are the base game's.
CHARACTERS = ("avocado", "coffee", "bacon", "donut", "sushi", "eggplant", "banana", "milk", "watermelon", "ice_cream", "bread", "carrot",
              "burger", "hot_sauce", "boba_tea", "fries", "pineapple", "ramen", "chocolate", "jello", "grapes", "salt_and_pepper", "fish", "coconut")
BUILTINS = [("Chaser", "bot:chaser"), ("Spammer", "bot:spammer"), ("Random", "bot:random")]


def character_of(entry: dict) -> str | None:
    """The character its maker chose for a bot, or None: then it gets a random one."""
    c = str(entry.get("character") or "").strip().lower().replace(" ", "_").replace("-", "_")
    return c if c in CHARACTERS else None


def _abs_spec(folder: Path, spec: str) -> str:
    if spec.lower().startswith("bot:"):
        return spec
    head, sep, cls = spec.rpartition(":") if ":" in spec[2:] else (spec, "", "")
    if not sep:
        head, cls = spec, ""
    p = Path(head)
    if not p.is_absolute():
        p = (folder / p).resolve()
    return str(p).replace("\\", "/") + (f":{cls}" if cls else "")


def find_submissions(root: Path = SUBMISSIONS_DIR) -> tuple[list[dict[str, str]], list[str]]:
    """(entrants, problems). Each entrant: name, owner, spec (absolute), path (folder for sys.path)."""
    out: list[dict[str, str]] = []
    problems: list[str] = []
    if not root.is_dir():
        return out, problems
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        manifest = d / "bot.json"
        if manifest.is_file():
            try:
                m = json.loads(manifest.read_text(encoding="utf-8"))
                char = character_of(m)
                if m.get("character") and not char:
                    problems.append(f"{d.name}/bot.json: no character {m['character']!r}; there are {', '.join(CHARACTERS)}")
                out.append({"name": str(m.get("name") or d.name), "owner": str(m.get("owner") or d.name),
                            "spec": _abs_spec(d, str(m["spec"])), "path": str(d).replace("\\", "/"), **({"character": char} if char else {})})
            except (OSError, ValueError, KeyError) as exc:
                problems.append(f"{d.name}/bot.json: {exc}")
            continue
        cands = [p for p in d.iterdir() if p.is_file() and (p.suffix.lower() in MODEL_EXTS or
                 (p.suffix == ".py" and not p.name.startswith("_")))]
        if len(cands) == 1:
            out.append({"name": d.name, "owner": d.name, "spec": str(cands[0]).replace("\\", "/"),
                        "path": str(d).replace("\\", "/")})
        else:
            problems.append(f"{d.name}/: add a bot.json (found {len(cands)} candidate files)")
    # Every bot may share one Python process (sim runs), so importable top-level names must not clash:
    # two folders both shipping `features.py` or a `bot/` package would load each other's code.
    # this repo's own top-level names (scripts/ is a namespace package, so any folder counts)
    reserved = {p.name for p in REPO_ROOT.iterdir() if p.is_dir() and not p.name.startswith(".")}
    owner_of: dict[str, str] = dict.fromkeys(reserved, "this repo")
    for e in out:
        d = Path(e["path"])
        mods = {p.stem for p in d.glob("*.py")} | {p.name for p in d.iterdir() if p.is_dir() and (p / "__init__.py").is_file()}
        for m in mods:
            if m in owner_of and owner_of[m] != d.name:
                problems.append(f"module name {m!r} is in both {owner_of[m]}/ and {d.name}/: rename one "
                                f"(put your code in a uniquely named package, e.g. {d.name}_bot/)")
            owner_of.setdefault(m, d.name)
    names = [e["name"] for e in out]
    for n in {x for x in names if names.count(x) > 1}:
        problems.append(f"duplicate bot name {n!r}")
    return out, problems


def registry_bots() -> list[dict]:
    """Raw entries of the central registry (else legacy bots.local.json).

    Entry: {"id", "name", "spec", "path"?, "kwargs"?, "note"?, "character"?}. `id` defaults to `name`.
    """
    for f in (REGISTRY, LOCAL_BOTS):
        if f.is_file():
            try:
                bots = json.loads(f.read_text(encoding="utf-8")).get("bots", [])
            except (OSError, ValueError):
                return []
            return [{**b, "id": str(b.get("id") or b["name"])} for b in bots if b.get("name") and b.get("spec")]
    return []


def registry_entry(key: str) -> dict | None:
    """Registry entry by id or name (case-insensitive)."""
    k = key.strip().lower()
    for b in registry_bots():
        if k in (b["id"].lower(), str(b["name"]).lower()):
            return b
    return None


def local_entries() -> list[dict[str, str]]:
    # exposed as reg:<id> specs so kwargs (e.g. weights) travel with the bot everywhere it's loaded
    return [{"name": str(e["name"]), "owner": str(e.get("owner", "local")), "spec": f"reg:{e['id']}",
             **({"path": str(e["path"])} if e.get("path") else {}),
             **({"character": c} if (c := character_of(e)) else {})} for e in registry_bots()]


def all_bots(*, builtins: bool = True, local: bool = True) -> list[dict[str, str]]:
    bots = [{"name": n, "owner": "built-in", "spec": s, "source": "built-in"} for n, s in BUILTINS] if builtins else []
    if local:
        bots += [{**e, "source": "local"} for e in local_entries()]
    bots += [{**e, "source": "submissions"} for e in find_submissions()[0]]
    return bots


def extra_paths() -> list[str]:
    return [e["path"] for e in all_bots(builtins=False) if e.get("path")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build an event config from submissions/.")
    ap.add_argument("--out", default=str(REPO_ROOT / "tournament" / "event_config.json"))
    ap.add_argument("--name", default="event")
    ap.add_argument("--dir", default=str(SUBMISSIONS_DIR), help="submissions folder (default: submissions/)")
    ap.add_argument("--builtins", action="store_true", help="also enter the built-in bots (as baselines)")
    ap.add_argument("--local", action="store_true", help="also enter bots from bots.local.json")
    ap.add_argument("--validate", action="store_true", help="load + validate every bot now")
    a = ap.parse_args(argv)
    ents, problems = find_submissions(Path(a.dir))
    if a.local:
        ents = local_entries() + ents
    if a.builtins:
        ents += [{"name": n, "owner": "built-in", "spec": s} for n, s in BUILTINS]
    for p in problems:
        print(f"! {p}")
    bad = 0
    if a.validate:
        from scripts.validate_agent import validate_agent_instance
        from training.agents import load_agent

        for e in ents:
            if e["spec"].startswith("bot:"):
                continue  # built-in baselines are random by design (they'd fail determinism); trusted
            if e.get("path") and e["path"] not in sys.path:
                sys.path.append(e["path"])
            try:
                rep = validate_agent_instance(load_agent(e["spec"]), agent_label=e["name"], benchmark_iters=300)
                ok, why = rep.passed, "; ".join(rep.errors[:2])
                lat = f"{rep.latency.p95_ms:.2f} ms p95" if rep.latency else ""
            except Exception as exc:  # noqa: BLE001 - report any broken submission
                ok, why, lat = False, f"{type(exc).__name__}: {exc}", ""
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {e['name']:<24} {lat} {why}")
    template = json.loads((REPO_ROOT / "tournament" / "example_config.json").read_text(encoding="utf-8"))
    cfg = {**template, "name": a.name, "entrants": ents}
    Path(a.out).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"{len(ents)} entrants -> {a.out}")
    return 1 if (problems or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
