# Project Memory & Collaboration Rules (`boomerangFuu-Sim`)

This repository is actively developed by multiple collaborators sharing `origin` (`https://github.com/ammarfatehi/boomerangFuu-Sim.git`). Every agent session and contributor must keep local and remote state continuously synchronized.

## 1. Pull Regularly & Mandatory Pull-Before-Push Rule

- **MANDATORY Pull-Before-Push Rule**: **Whenever you run `git push`, you MUST pull first** (`git fetch origin && git pull --no-rebase origin <branch>` or `git pull --rebase`), resolve any merge conflicts cleanly, and re-verify relevant tests/builds before pushing. Never run `git push` blindly against a remote branch that may have moved ahead.
- **Before starting work**: Fetch and integrate the latest remote changes (`git fetch origin` followed by `git pull --rebase` on a clean tree, or `git pull` / stash-then-pull when local WIP exists).
- **During long tasks**: Pull periodically—especially before editing shared hotspots (`sim_core/`, `bfu_sim/`, `data/arenas/`, `viewer/`, `recorder/`) and ALWAYS immediately before pushing.
- **When behind or diverged**: Never ignore a stale branch. Integrate remote commits promptly and resolve conflicts carefully without silently discarding collaborators' work.

## 2. Commit & Push After Every Meaningful Progress

- **Push after progress**: Whenever you complete a meaningful step, fix, feature, or milestone (after verifying relevant tests/builds), stage your changes, commit, pull/rebase if remote moved, and push to `origin`.
- **Write descriptive commit messages**:
  - Use a clear, specific subject line (at least 12 characters) describing *what* changed and *why*—e.g. `fix(sim_core): clamp dash rebound velocity at arena hazards` or `feat(viewer): render boomerang return arc indicator`.
  - Add short body bullets for multi-file or behavior-changing commits.
  - Never use vague one-word messages (`wip`, `update`, `fix`, `changes`, `misc`, `stuff`, `progress`, `sync`).
- **Keep `main` safe**:
  - Never force-push (`--force` / `-f`) to `main` or `master`.
  - Never commit copyrighted or ignored local files (`raw_game_files/`, `raw_extracted/`, `tools/`, large replays, checkpoints).
- **Pre-existing dirty state or merge conflicts**: Do not blindly commit or overwrite unrelated in-progress work or unresolved merge conflicts. Inspect carefully, resolve cleanly (or ask the user if intent is ambiguous), and then commit and push.

## 3. Automated Hooks & Enforcement

This project ships two layers of automated enforcement:

1. **Antigravity Lifecycle Hooks** (`.agents/hooks.json` -> `.agents/hooks/git_sync_hook.py`):
   - `SessionStart`: Fetches `origin`, checks branch ahead/behind/conflict state and `core.hooksPath`, and injects live sync status into the session.
   - `PreInvocation`: At the start of each user turn (`invocationNum == 0`), snapshots the repo baseline, refreshes `git fetch origin` at most once every 3 minutes, and alerts the agent if the branch is behind, diverged, or has unresolved conflicts.
   - `PreToolUse` (`run_command`): Blocks vague/too-short `git commit` messages, blocks force-pushes to `main`/`master`, and enforces the **Mandatory Pull-Before-Push Rule** by fetching `origin` and denying `git push` whenever the remote branch has commits not yet integrated into local `HEAD`.
   - `Stop`: When files were modified or local commits were created during the turn and remain uncommitted or unpushed, blocks stopping once and instructs the agent to pull, commit with a good description, and push to `origin`.

2. **Versioned Git Hooks** (`.githooks/`):
   - `commit-msg`: Enforces descriptive commit messages for all commits (human or agent).
   - `pre-push`: Blocks force-pushing `main`/`master`, rejects pushing ANY branch when the remote branch has commits not yet in local `HEAD` (enforcing pull-before-push), and blocks tracked files under `raw_game_files/` or `raw_extracted/`.
   - `post-commit`: Reminds you how many unpushed commits are waiting to be pushed.
   - `post-merge`: Highlights dependency/build file changes after pulling (`uv.lock`, `Cargo.toml`, `package.json`).

### One-Time Collaborator Setup

Enable the versioned Git hooks in your local clone:

```bash
git config core.hooksPath .githooks
```

## 4. Policy Branches Are Off-Limits (Anti-Cheating Rule)

Collaborators develop their own RL / bot policies on personal branches (named `policy/<user>/...`, or any branch containing a `POLICY_PRIVATE.md` notice).

- **Do not read, diff, check out, cherry-pick, merge, or copy from another collaborator's policy branch** — not its code, reward shaping, hyperparameters, network architecture, checkpoints, or notes. Doing so is cheating.
- Only work on policy branches that belong to the user you are working for. If unsure who owns a branch, ask before opening it.
- Never merge a policy branch into `main` or into another user's branch.
- Shared infrastructure (sim, env wrappers, viewer, recorder) belongs on `main` and is fair to use.
