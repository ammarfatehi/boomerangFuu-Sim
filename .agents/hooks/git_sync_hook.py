#!/usr/bin/env python3
"""Antigravity lifecycle hook for collaborative Git sync enforcement.

Handles:
- SessionStart: fetches origin, reports live git sync/conflict/hooks status.
- PreInvocation: on invocationNum == 0, snapshots turn baseline, periodically
  fetches origin (every 3 minutes), and alerts when behind/diverged/conflicted.
- PreToolUse (run_command): enforces descriptive commit messages, blocks
  force-pushing to main/master, and blocks `git push` when the remote branch
  has commits not yet pulled into local HEAD.
- Stop: if changes or commits were made during the turn and remain uncommitted
  or unpushed, blocks stopping once and prompts the agent to pull, commit, and push.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

FETCH_INTERVAL_SECONDS = 180
FETCH_TIMEOUT_SECONDS = 6
MIN_COMMIT_SUBJECT_LEN = 12

GENERIC_COMMIT_SUBJECTS = {
    "wip",
    "update",
    "updates",
    "updated",
    "fix",
    "fixes",
    "fixed",
    "bugfix",
    "change",
    "changes",
    "misc",
    "stuff",
    "temp",
    "tmp",
    "test",
    "tests",
    "testing",
    "commit",
    "sync",
    "push",
    "progress",
    "done",
    "minor",
    "checkpoint",
    "save",
    "asdf",
    "foo",
    "bar",
    "ok",
    "init",
    "cleanup",
    "refactor",
    "tweak",
    "tweaks",
    "small fix",
    "quick fix",
    "more changes",
    "work in progress",
    "minor changes",
    "minor fix",
    "update files",
}

AUTO_COMMIT_PREFIXES = (
    "Merge ",
    "Revert ",
    "fixup! ",
    "squash! ",
    "amend! ",
)


def emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj))
    sys.stdout.flush()


def run_git(
    repo: Path,
    args: list[str],
    timeout: float = 5.0,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("LC_ALL", "C")
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def find_repo_root(payload: dict[str, Any]) -> Path | None:
    candidates: list[Path] = []
    if payload.get("cwd"):
        candidates.append(Path(payload["cwd"]))
    for wp in payload.get("workspacePaths") or []:
        candidates.append(Path(wp))
    # Script lives in <repo>/.agents/hooks/git_sync_hook.py
    candidates.append(Path(__file__).resolve().parents[2])

    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            res = run_git(candidate, ["rev-parse", "--show-toplevel"], timeout=3.0)
            if res.returncode == 0 and res.stdout.strip():
                return Path(res.stdout.strip())
        except Exception:
            continue
    return None


def get_git_dir(repo: Path) -> Path:
    res = run_git(repo, ["rev-parse", "--git-dir"], timeout=3.0)
    raw = res.stdout.strip() if res.returncode == 0 else ".git"
    p = Path(raw)
    return p if p.is_absolute() else (repo / p)


def get_state_file(payload: dict[str, Any], git_dir: Path) -> Path:
    artifact_dir = payload.get("artifactDirectoryPath")
    if artifact_dir:
        scratch = Path(artifact_dir) / "scratch"
        try:
            scratch.mkdir(parents=True, exist_ok=True)
            return scratch / "git_sync_state.json"
        except Exception:
            pass
    return git_dir / "agy_git_sync_state.json"


def load_json(path: Path) -> dict[str, Any]:
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_json(path: Path, data: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass


def maybe_fetch_origin(repo: Path, git_dir: Path, force: bool = False) -> bool:
    stamp_file = git_dir / "agy_last_fetch_ts"
    now = time.time()
    if not force:
        try:
            if stamp_file.exists():
                last_ts = float(stamp_file.read_text(encoding="utf-8").strip())
                if (now - last_ts) < FETCH_INTERVAL_SECONDS:
                    return False
        except Exception:
            pass

    # Only fetch if origin remote exists
    rem = run_git(repo, ["remote"], timeout=2.0)
    if rem.returncode != 0 or "origin" not in rem.stdout.splitlines():
        return False

    try:
        res = run_git(
            repo,
            ["fetch", "--quiet", "origin"],
            timeout=FETCH_TIMEOUT_SECONDS,
        )
        if res.returncode == 0:
            try:
                stamp_file.write_text(f"{now:.3f}\n", encoding="utf-8")
            except Exception:
                pass
            return True
    except Exception:
        pass
    return False


def collect_repo_status(repo: Path, git_dir: Path) -> dict[str, Any]:
    branch_res = run_git(repo, ["symbolic-ref", "--quiet", "--short", "HEAD"])
    branch = branch_res.stdout.strip() if branch_res.returncode == 0 else "HEAD"

    head_res = run_git(repo, ["rev-parse", "--verify", "HEAD"])
    head_sha = head_res.stdout.strip() if head_res.returncode == 0 else ""

    upstream = ""
    up_res = run_git(repo, ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
    if up_res.returncode == 0 and up_res.stdout.strip():
        upstream = up_res.stdout.strip()
    elif branch != "HEAD":
        fallback = f"origin/{branch}"
        chk = run_git(repo, ["rev-parse", "--verify", "--quiet", f"refs/remotes/{fallback}"])
        if chk.returncode == 0:
            upstream = fallback

    ahead = 0
    behind = 0
    if upstream and head_sha:
        cnt = run_git(repo, ["rev-list", "--left-right", "--count", f"HEAD...{upstream}"])
        if cnt.returncode == 0:
            parts = cnt.stdout.strip().split()
            if len(parts) == 2:
                ahead = int(parts[0])
                behind = int(parts[1])

    porcelain_res = run_git(repo, ["status", "--porcelain=v1"])
    porcelain = porcelain_res.stdout if porcelain_res.returncode == 0 else ""
    lines = [ln for ln in porcelain.splitlines() if ln]

    unmerged_files: list[str] = []
    dirty_files: list[str] = []
    for ln in lines:
        xy = ln[:2]
        path_part = ln[3:].strip()
        if "U" in xy or xy in ("AA", "DD"):
            unmerged_files.append(path_part)
        else:
            dirty_files.append(path_part)

    merge_in_progress = (git_dir / "MERGE_HEAD").exists()
    rebase_in_progress = (git_dir / "REBASE_HEAD").exists() or (
        git_dir / "rebase-merge"
    ).exists() or (git_dir / "rebase-apply").exists()

    # Build a fast, accurate content fingerprint for change detection across a turn
    h = hashlib.sha256()
    h.update(head_sha.encode("utf-8"))
    h.update(b"\0")
    h.update(porcelain.encode("utf-8"))
    for diff_args in (["diff", "--no-ext-diff"], ["diff", "--cached", "--no-ext-diff"]):
        d_res = run_git(repo, diff_args, timeout=4.0)
        h.update(b"\0")
        h.update(d_res.stdout.encode("utf-8", errors="replace"))
    # Include mtime/size of untracked files so edits to new files are detected
    for ln in lines:
        if ln.startswith("?? "):
            rel = ln[3:].strip()
            fp = repo / rel
            try:
                st = fp.stat()
                h.update(f"\0{rel}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
            except Exception:
                pass

    hooks_path_res = run_git(repo, ["config", "--get", "core.hooksPath"])
    hooks_path = hooks_path_res.stdout.strip() if hooks_path_res.returncode == 0 else ""

    return {
        "branch": branch,
        "head": head_sha,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "dirty_files": dirty_files,
        "unmerged_files": unmerged_files,
        "merge_in_progress": merge_in_progress,
        "rebase_in_progress": rebase_in_progress,
        "fingerprint": h.hexdigest(),
        "hooks_path": hooks_path,
    }


def format_sync_summary(st: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    branch = st["branch"]
    upstream = st["upstream"]
    ahead = st["ahead"]
    behind = st["behind"]

    if st["merge_in_progress"] or st["unmerged_files"]:
        cnt = len(st["unmerged_files"])
        notes.append(
            f"ACTIVE MERGE WITH {cnt} UNMERGED CONFLICT(S) on '{branch}' "
            f"({', '.join(st['unmerged_files'][:5])})"
        )
    elif st["rebase_in_progress"]:
        notes.append(f"ACTIVE REBASE IN PROGRESS on '{branch}'")

    if upstream:
        if behind > 0 and ahead > 0:
            notes.append(
                f"Branch '{branch}' has DIVERGED from '{upstream}' "
                f"({ahead} local commit(s) ahead, {behind} remote commit(s) behind). "
                "Pull and integrate collaborators' commits before pushing."
            )
        elif behind > 0:
            notes.append(
                f"Branch '{branch}' is BEHIND '{upstream}' by {behind} commit(s). "
                "Run `git pull` before starting edits so you are working on the latest code."
            )
        elif ahead > 0:
            notes.append(
                f"Branch '{branch}' is AHEAD of '{upstream}' by {ahead} unpushed commit(s). "
                "Push to origin once verified so collaborators stay up to date."
            )
    else:
        notes.append(f"Branch '{branch}' has no upstream tracking branch yet.")

    if st["dirty_files"]:
        notes.append(f"{len(st['dirty_files'])} uncommitted modified/untracked file(s) in working tree.")

    return notes


def handle_session_start(payload: dict[str, Any], repo: Path, git_dir: Path) -> None:
    maybe_fetch_origin(repo, git_dir, force=True)
    st = collect_repo_status(repo, git_dir)

    lines = [
        "Collaborative Git Sync Policy (active for this repository):",
        "- Pull regularly from origin before starting edits and during long tasks.",
        "- After making meaningful progress, commit with a clear, descriptive message and push to origin.",
    ]

    summary = format_sync_summary(st)
    if summary:
        lines.append("Current repo status:")
        for item in summary:
            lines.append(f"  * {item}")
    else:
        lines.append(
            f"Current repo status: '{st['branch']}' is clean and up to date with '{st['upstream']}'."
        )

    if st["hooks_path"] != ".githooks" and (repo / ".githooks").is_dir():
        lines.append(
            "Note: Local Git hooks are not yet enabled (`core.hooksPath` != `.githooks`). "
            "Run `git config core.hooksPath .githooks` to activate them."
        )

    emit(
        {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": "\n".join(lines),
                    }
                }
            ]
        }
    )


def handle_pre_invocation(payload: dict[str, Any], repo: Path, git_dir: Path) -> None:
    # Only run turn-level sync checks and baseline snapshot at the start of each user turn.
    if payload.get("invocationNum", 0) != 0:
        emit({})
        return

    maybe_fetch_origin(repo, git_dir, force=False)
    st = collect_repo_status(repo, git_dir)

    state_file = get_state_file(payload, git_dir)
    state = load_json(state_file)
    conv_id = str(payload.get("conversationId") or "default")
    conv_state = state.get(conv_id) if isinstance(state.get(conv_id), dict) else {}

    # Record baseline at turn start so Stop hook knows if THIS turn made changes.
    conv_state["turn_baseline"] = {
        "head": st["head"],
        "fingerprint": st["fingerprint"],
        "dirty_count": len(st["dirty_files"]),
        "ahead": st["ahead"],
    }

    needs_attention = (
        st["behind"] > 0
        or st["merge_in_progress"]
        or st["rebase_in_progress"]
        or bool(st["unmerged_files"])
        or st["ahead"] > 0
    )

    notice_key = (
        f"{st['branch']}|{st['head']}|{st['ahead']}|{st['behind']}|"
        f"{st['merge_in_progress']}|{len(st['unmerged_files'])}"
    )

    should_inject = False
    if st["behind"] > 0 or st["merge_in_progress"] or st["rebase_in_progress"] or st["unmerged_files"]:
        # Always alert when remote has new commits or merge/rebase conflicts are active.
        should_inject = True
    elif needs_attention and conv_state.get("last_notice_key") != notice_key:
        should_inject = True

    if should_inject:
        conv_state["last_notice_key"] = notice_key

    state[conv_id] = conv_state
    save_json(state_file, state)

    if not should_inject:
        emit({})
        return

    summary = format_sync_summary(st)
    msg = "[Git Sync Check] " + " ".join(summary)
    emit(
        {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": msg,
                    }
                }
            ]
        }
    )


def validate_commit_message(msg: str) -> str | None:
    lines = [
        ln.strip()
        for ln in msg.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        return "Commit message cannot be empty."

    subject = lines[0]
    if subject.startswith(AUTO_COMMIT_PREFIXES):
        return None

    if len(subject) < MIN_COMMIT_SUBJECT_LEN:
        return (
            f"Commit subject '{subject}' is too short ({len(subject)} chars; "
            f"minimum {MIN_COMMIT_SUBJECT_LEN}). Describe clearly what changed and why."
        )

    normalized = re.sub(r"[^a-z0-9\s]", " ", subject.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if normalized in GENERIC_COMMIT_SUBJECTS:
        return (
            f"Commit subject '{subject}' is too generic. "
            "Write a descriptive message explaining the specific change and its purpose."
        )

    return None


def split_shell_commands(cmd: str) -> list[list[str]]:
    """Split a shell command line into simple command token lists on &&, ||, ;, |, newline."""
    try:
        lex = shlex.shlex(cmd, posix=True)
        lex.whitespace_split = True
        lex.commenters = ""
        tokens = list(lex)
    except ValueError:
        return []

    segments: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in ("&&", "||", ";", "|", "&"):
            if cur:
                segments.append(cur)
                cur = []
        else:
            # Handle operators attached without whitespace, e.g. `foo;git`
            if ";" in tok and not tok.startswith(("/", ".")):
                parts = tok.split(";")
                for idx, part in enumerate(parts):
                    if part:
                        cur.append(part)
                    if idx < len(parts) - 1 and cur:
                        segments.append(cur)
                        cur = []
            else:
                cur.append(tok)
    if cur:
        segments.append(cur)
    return segments


def extract_git_subcommand(tokens: list[str]) -> tuple[str, list[str]] | None:
    """Find `git [global-opts] <subcommand> [args]` in a command segment."""
    idx = 0
    # Skip leading env assignments like FOO=bar
    while idx < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return None
    if os.path.basename(tokens[idx]) != "git":
        return None
    idx += 1

    # Skip git global options that take an argument
    opts_with_arg = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"}
    while idx < len(tokens) and tokens[idx].startswith("-"):
        opt = tokens[idx]
        idx += 1
        if opt in opts_with_arg and idx < len(tokens):
            idx += 1
    if idx >= len(tokens):
        return None
    return tokens[idx], tokens[idx + 1 :]


def handle_pre_tool_use(payload: dict[str, Any], repo: Path) -> None:
    tool_call = payload.get("toolCall") or {}
    args = tool_call.get("args") or {}
    cmd = str(args.get("CommandLine") or "")
    if "git" not in cmd:
        emit({"decision": "allow"})
        return

    segments = split_shell_commands(cmd)
    pulled_earlier_in_cmd = False
    for seg in segments:
        parsed = extract_git_subcommand(seg)
        if not parsed:
            continue
        subcmd, subargs = parsed

        if subcmd == "pull":
            pulled_earlier_in_cmd = True
            continue

        if subcmd == "push":
            positional = [a for a in subargs if not a.startswith("-")]
            branch_res = run_git(repo, ["symbolic-ref", "--quiet", "--short", "HEAD"])
            cur_branch = branch_res.stdout.strip() if branch_res.returncode == 0 else ""

            has_hard_force = any(
                a == "--force" or (a.startswith("-") and not a.startswith("--") and "f" in a[1:])
                for a in subargs
            )
            if has_hard_force:
                targets_protected = False
                if len(positional) <= 1:
                    targets_protected = cur_branch in ("main", "master")
                else:
                    for refspec in positional[1:]:
                        dest = refspec.split(":", 1)[-1].lstrip("+")
                        if dest in ("main", "master", "refs/heads/main", "refs/heads/master"):
                            targets_protected = True
                        elif dest == "HEAD" and cur_branch in ("main", "master"):
                            targets_protected = True

                if targets_protected:
                    emit(
                        {
                            "decision": "deny",
                            "reason": (
                                "Force-pushing to 'main'/'master' is blocked in this collaborative "
                                "repository. Pull and merge/rebase collaborators' work instead."
                            ),
                        }
                    )
                    return

            # Mandatory Pull-Before-Push Rule: fetch remote and block push if remote has commits not in HEAD.
            if not pulled_earlier_in_cmd:
                remote_name = positional[0] if positional else "origin"
                target_branch = cur_branch
                if len(positional) >= 2:
                    dest = positional[1].split(":", 1)[-1].lstrip("+")
                    if dest.startswith("refs/heads/"):
                        target_branch = dest[len("refs/heads/") :]
                    elif dest and dest != "HEAD":
                        target_branch = dest
                if target_branch:
                    try:
                        fetch_res = run_git(
                            repo,
                            ["fetch", "--quiet", remote_name, target_branch],
                            timeout=FETCH_TIMEOUT_SECONDS,
                        )
                        if fetch_res.returncode == 0:
                            rem_sha_res = run_git(repo, ["rev-parse", "--verify", "FETCH_HEAD"])
                            head_sha_res = run_git(repo, ["rev-parse", "--verify", "HEAD"])
                            if rem_sha_res.returncode == 0 and head_sha_res.returncode == 0:
                                rem_sha = rem_sha_res.stdout.strip()
                                head_sha = head_sha_res.stdout.strip()
                                anc = run_git(
                                    repo,
                                    ["merge-base", "--is-ancestor", rem_sha, head_sha],
                                )
                                if anc.returncode != 0:
                                    emit(
                                        {
                                            "decision": "deny",
                                            "reason": (
                                                f"Mandatory Pull-Before-Push Rule: '{remote_name}/{target_branch}' "
                                                f"has newer commits ({rem_sha[:8]}) not yet integrated into HEAD "
                                                f"({head_sha[:8]}). Run `git pull --no-rebase {remote_name} "
                                                f"{target_branch}` (resolve any conflicts and verify tests/builds) "
                                                "before pushing."
                                            ),
                                        }
                                    )
                                    return
                    except Exception:
                        pass

        elif subcmd == "commit":
            if "--no-edit" in subargs:
                continue
            messages: list[str] = []
            i = 0
            while i < len(subargs):
                a = subargs[i]
                if a in ("-m", "--message") and i + 1 < len(subargs):
                    messages.append(subargs[i + 1])
                    i += 2
                    continue
                if a.startswith("--message="):
                    messages.append(a.split("=", 1)[1])
                    i += 1
                    continue
                if a.startswith("-") and not a.startswith("--") and "m" in a[1:]:
                    m_pos = a.find("m")
                    rest = a[m_pos + 1 :]
                    if rest:
                        messages.append(rest)
                        i += 1
                    elif i + 1 < len(subargs):
                        messages.append(subargs[i + 1])
                        i += 2
                    else:
                        i += 1
                    continue
                i += 1

            if messages:
                err = validate_commit_message("\n\n".join(messages))
                if err:
                    emit({"decision": "deny", "reason": err})
                    return

    emit({"decision": "allow"})


def handle_stop(payload: dict[str, Any], repo: Path, git_dir: Path) -> None:
    if payload.get("terminationReason") != "NO_TOOL_CALL":
        emit({"decision": "allow"})
        return
    if not payload.get("fullyIdle", True):
        emit({"decision": "allow"})
        return
    if payload.get("continuationActive", False):
        # Never loop infinitely: if we already asked once this turn, let the agent stop.
        emit({"decision": "allow"})
        return

    st = collect_repo_status(repo, git_dir)

    state_file = get_state_file(payload, git_dir)
    state = load_json(state_file)
    conv_id = str(payload.get("conversationId") or "default")
    conv_state = state.get(conv_id) if isinstance(state.get(conv_id), dict) else {}
    baseline = conv_state.get("turn_baseline")

    made_changes = True
    if isinstance(baseline, dict):
        made_changes = (
            st["head"] != baseline.get("head")
            or st["fingerprint"] != baseline.get("fingerprint")
        )

    if not made_changes:
        emit({"decision": "allow"})
        return

    # Changes were made during this turn. Check if everything is committed and pushed.
    fully_synced = (
        not st["dirty_files"]
        and not st["unmerged_files"]
        and not st["merge_in_progress"]
        and not st["rebase_in_progress"]
        and bool(st["upstream"])
        and st["ahead"] == 0
    )

    if fully_synced:
        emit({"decision": "allow"})
        return

    details: list[str] = []
    if st["unmerged_files"] or st["merge_in_progress"]:
        details.append(f"active merge with {len(st['unmerged_files'])} unmerged conflict(s)")
    if st["dirty_files"]:
        details.append(f"{len(st['dirty_files'])} uncommitted file(s)")
    if st["ahead"] > 0:
        details.append(f"{st['ahead']} unpushed commit(s) ahead of {st['upstream']}")
    if st["behind"] > 0:
        details.append(f"{st['behind']} commit(s) behind {st['upstream']}")
    if not st["upstream"]:
        details.append(f"branch '{st['branch']}' has no upstream tracking branch")

    detail_str = "; ".join(details) if details else "workspace not synced with origin"
    emit(
        {
            "decision": "continue",
            "reason": (
                f"Collaborative git enforcement: You made changes during this turn that are not yet "
                f"committed and pushed ({detail_str}). Pull the latest changes from origin if needed, "
                "commit your progress with a clear descriptive message, and push to origin before "
                "finishing. If pushing is blocked (for example, pre-existing unresolved merge "
                "conflicts or work the user explicitly asked to keep local), explain clearly why "
                "to the user."
            ),
        }
    )


def main() -> None:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        emit({})
        return

    event = str(payload.get("hookEventName") or "")

    try:
        repo = find_repo_root(payload)
        if not repo:
            emit({"decision": "allow"} if event in ("PreToolUse", "Stop") else {})
            return

        git_dir = get_git_dir(repo)

        if event == "SessionStart":
            handle_session_start(payload, repo, git_dir)
        elif event == "PreInvocation":
            handle_pre_invocation(payload, repo, git_dir)
        elif event == "PreToolUse":
            handle_pre_tool_use(payload, repo)
        elif event == "Stop":
            handle_stop(payload, repo, git_dir)
        else:
            emit({})
    except Exception:
        # Fail open cleanly on unexpected errors.
        emit({"decision": "allow"} if event in ("PreToolUse", "Stop") else {})


if __name__ == "__main__":
    main()
