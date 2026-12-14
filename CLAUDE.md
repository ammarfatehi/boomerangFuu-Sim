# Claude Code notes for boomerangFuu-Sim

Shared repo with several collaborators. Follow **AGENTS.md** (pull regularly, **MANDATORY Pull-Before-Push Rule: always run `git fetch origin && git pull` and resolve conflicts + verify builds/tests before every `git push`**, push after every verified step, descriptive commits, never force-push main).

Enforcement for Claude Code lives in `.claude/settings.json` -> `.claude/hooks/git_sync.py` (SessionStart auto-pull + enables `.githooks`, per-prompt fetch with behind warnings, Stop check for unpushed work). Humans: run `git config core.hooksPath .githooks` once.

Build/test: `uv sync`, `maturin develop --release` (in `.venv`), `pytest -q tests`. Real-game parity: `python recorder/validate/sim_core_parity.py`.

**Policy branches are private** (AGENTS.md §4): never look at, diff, or copy from another collaborator's `policy/<user>/...` branch or any branch with a `POLICY_PRIVATE.md` — that is cheating.
