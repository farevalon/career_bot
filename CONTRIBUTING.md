# Contributing

These rules follow a reusable set of engineering principles (project structure, git and PRs, changelog and cost
tracking, documentation, testing, security, LLM applications), applied here to this project.

## Setup

```bash
uv sync                         # Python 3.14 + dependencies + dev tools (pytest, ruff, pre-commit)
cp .env.example .env            # OPENROUTER_API_KEY
uv run pre-commit install       # hooks run on every commit, the same ones GitHub CI runs
```

## Layout

- `main.py` (root) is the entry point. Code is grouped by concern in `src/career_bot/`: `core/`, `data/`,
  `retrieval/`, `assessment/`, `chat/`, `ui/` (see the README's structure). Put new modules in the matching
  subpackage; no generic `modules/` or `utils/` folder. Prompts live in `prompts/*.md`, settings in
  `core/config.py` (`Settings`).
- Generated or personal data stays in gitignored folders: `data/`, `sessions/`, `site/`. `docs/` is documentation.

## Checks

```bash
uv run pre-commit run --all-files                  # file checks, ruff, uv.lock check, reuse lint, pytest
uv run python -m pytest --cov=career_bot           # tests with coverage (no network or API key)
uv run --no-project --with-requirements docs/requirements.txt mkdocs build --strict
```

- Test the entry point (`tests/test_main.py`, Streamlit `AppTest`) and every principal function; use fake LLMs and
  stores, never real API calls.
- Never skip hooks with `--no-verify`.
- Licensing follows [REUSE](https://reuse.software): `REUSE.toml` marks every file as MIT. Files from third
  parties under another licence need their own annotation in `REUSE.toml` and the licence text in `LICENSES/`.

## Branches, commits and pull requests

- Work on a feature branch (`feature/…`, `fix/…`, `docs/…`); never commit to `main`.
- Commits made through the Claude Code CLI end with `Co-Authored-By: Claude <noreply@anthropic.com>`.
- Before opening a PR, update in the same PR:
  1. `.gitignore`: new generated, local or secret files
  2. `CLAUDE.md`: architecture, commands, conventions
  3. `README.md`: setup, usage, structure
  4. `CHANGELOG.md`: a section for the PR with the changes and the OpenRouter usage line from
     `uv run python scripts/openrouter_usage.py`
- Update `docs/` when behaviour changes (`docs/user-guide.md` for users); update `docs/requirements.md` when a
  requirement or optional task changes status.
- The PR template repeats this checklist.

## Security

- Keys only in `.env`; never in code, logs or saved sessions.
- Validate input at the boundary (question length, CV size and type) and bound model-generated tool arguments.
- New tools treat retrieved text as data; keep the safety rules in `prompts/chat_system.md` intact.
