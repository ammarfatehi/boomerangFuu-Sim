#!/usr/bin/env python3
"""Claude Code hook: keep this shared repo in sync with origin (see AGENTS.md).

Wired in .claude/settings.json for three events (Claude Code's equivalents of
the Antigravity hooks in .agents/):

- SessionStart: turns on the versioned git hooks (core.hooksPath=.githooks),
  fetches origin, fast-forwards the current branch when the tree is clean, and
  reports sync status into the session.
- UserPromptSubmit: fetches origin at most every 3 minutes; if the branch is
  behind or diverged, tells Claude to pull before editing.
- Stop: if tracked files are modified or commits are unpushed, blocks the stop
  once and tells Claude to test, commit with a descriptive message, pull and push.

Commit-message quality and main-branch protection are enforced by .githooks/
(commit-msg, pre-push), so they also apply to humans.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

FETCH_INTERVAL_S = 180


def git(repo: Path, *args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", LC_ALL="C")
    try:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                              timeout=timeout, env=env, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 124, "", "timeout")


def out(repo: Path, *args: str) -> str:
    r = git(repo, *args)
    return r.stdout.strip() if r.returncode == 0 else ""


def fetch(repo: Path, force: bool) -> None:
    stamp = Path(out(repo, "rev-parse", "--absolute-git-dir") or repo / ".git") / "claude-last-fetch"
    try:
        last = float(stamp.read_text())
    except (OSError, ValueError):
        last = 0.0
    if force or time.time() - last > FETCH_INTERVAL_S:
        git(repo, "fetch", "--quiet", "origin", timeout=8.0)
        try:
            stamp.write_text(str(time.time()))
        except OSError:
            pass


def status(repo: Path) -> dict:
    branch = out(repo, "symbolic-ref", "--quiet", "--short", "HEAD")
    upstream = out(repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    ahead = behind = 0
    if upstream:
        counts = out(repo, "rev-list", "--left-right", "--count", f"HEAD...{upstream}").split()
        if len(counts) == 2:
            ahead, behind = int(counts[0]), int(counts[1])
    porcelain = out(repo, "status", "--porcelain", "--untracked-files=no")
    conflicts = [ln[3:] for ln in porcelain.splitlines() if ln[:2] in ("UU", "AA", "DD", "AU", "UA", "DU", "UD")]
    return {"branch": branch, "upstream": upstream, "ahead": ahead, "behind": behind,
            "dirty": [ln[3:] for ln in porcelain.splitlines()], "conflicts": conflicts}


def describe(st: dict) -> str:
    if not st["branch"]:
        return "detached HEAD"
    if not st["upstream"]:
        return f"'{st['branch']}' has no upstream; push with `git push -u origin {st['branch']}`"
    parts = [f"'{st['branch']}' vs {st['upstream']}: {st['ahead']} ahead, {st['behind']} behind"]
    if st["dirty"]:
        parts.append(f"{len(st['dirty'])} modified tracked file(s)")
    if st["conflicts"]:
        parts.append("UNRESOLVED CONFLICTS: " + ", ".join(st["conflicts"][:5]))
    return "; ".join(parts)


def session_start(repo: Path) -> None:
    notes = []
    if out(repo, "config", "core.hooksPath") != ".githooks" and (repo / ".githooks").is_dir():
        git(repo, "config", "core.hooksPath", ".githooks")
        notes.append("Enabled versioned git hooks (core.hooksPath=.githooks).")
    fetch(repo, force=True)
    st = status(repo)
    if st["behind"] and not st["dirty"] and not st["conflicts"]:
        r = git(repo, "pull", "--quiet", "--rebase" if st["ahead"] else "--ff-only", timeout=30.0)
        notes.append("Pulled latest origin." if r.returncode == 0
                     else f"Auto-pull failed, pull manually: {r.stderr.strip()[:200]}")
        st = status(repo)
    elif st["behind"]:
        notes.append("Branch is behind origin but has local changes: commit or stash, then `git pull --rebase`.")
    notes.append("Git sync: " + describe(st))
    notes.append("Team rules (AGENTS.md): pull regularly; after each verified step, commit with a "
                 "descriptive message and push to origin.")
    print("\n".join(notes))


def prompt_submit(repo: Path) -> None:
    fetch(repo, force=False)
    st = status(repo)
    if st["behind"] or st["conflicts"]:
        print("[git-sync] Collaborators pushed new work: " + describe(st)
              + ". Pull (`git pull --rebase --autostash`) before editing shared files.")


def stop(repo: Path, payload: dict) -> None:
    if payload.get("stop_hook_active"):
        return  # already reminded once this turn
    st = status(repo)
    if not st["branch"] or st["conflicts"]:
        return
    if st["dirty"] or st["ahead"]:
        reason = ("[git-sync] This shared repo has local progress that collaborators can't see: "
                  + describe(st) + ". If the work is in a verified state, run the tests, commit "
                  "with a descriptive message (what changed and why), `git pull --rebase`, and "
                  "`git push`. If it is unfinished on purpose, tell the user why it isn't pushed.")
        print(json.dumps({"decision": "block", "reason": reason}))


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        payload = {}
    repo = Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or ".")
    if not (repo / ".git").exists():
        return
    event = payload.get("hook_event_name", "")
    if event == "SessionStart":
        session_start(repo)
    elif event == "UserPromptSubmit":
        prompt_submit(repo)
    elif event == "Stop":
        stop(repo, payload)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never break the session on a hook bug
        print(f"[git-sync] hook error: {e}", file=sys.stderr)
