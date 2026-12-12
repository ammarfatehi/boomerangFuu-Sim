# Claude Code notes for boomerangFuu-Sim

Shared repo with several collaborators. Follow **AGENTS.md** (pull regularly, push after every verified step, descriptive commits, never force-push main).

Enforcement for Claude Code lives in `.claude/settings.json` -> `.claude/hooks/git_sync.py` (SessionStart auto-pull + enables `.githooks`, per-prompt fetch with behind warnings, Stop check for unpushed work). Humans: run `git config core.hooksPath .githooks` once.

Build/test: `uv sync`, `maturin develop --release` (in `.venv`), `pytest -q tests`. Real-game parity: `python recorder/validate/sim_core_parity.py`.
