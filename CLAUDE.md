# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project state

Early scaffold: `src/career_bot/__init__.py` only contains a placeholder `main()`. The intended product is a career-assistant bot with a Streamlit UI that calls LLMs through OpenRouter and works with CVs/documents. The declared dependencies show the planned surface: PDF/DOCX input (`pypdf`, `python-docx`), PDF export (`reportlab`), charts (`plotly`, `matplotlib`, `pandas`), and HTTP calls to OpenRouter (`requests`).

## Tooling and commands

Managed with **uv** (`uv_build` backend, src layout). Python is pinned to **3.15** (`.python-version`, `requires-python >=3.15`).

```sh
uv sync                              # install deps into .venv
uv add <pkg>                         # add a dependency (updates pyproject.toml + uv.lock)
uv run career-bot                    # console script -> career_bot:main
uv run streamlit run <path/to/app.py>  # run the Streamlit UI once an app file exists
```

No test, lint, or type-check setup exists yet. `.gitignore` anticipates pytest, ruff, and mypy, so prefer those (`uv add --dev ...`) when adding them.

## Configuration and secrets

- `OPENROUTER_API_KEY` is read from `.env` (loaded via the `dotenv` package). Streamlit secrets would go in `.streamlit/secrets.toml`. Both are gitignored; only `.env.example` may be committed.
- `docs/` is gitignored on purpose: it holds exported session PDFs that contain CV/personal data. Don't commit generated exports or user CVs elsewhere.
- `.deepeval/` is gitignored for a planned LLM-as-judge evaluation script at `scripts/judge_prompts.py` (not yet present).

## Agent skills

`.claude/skills/developing-with-streamlit` and `.agents/skills/developing-with-streamlit` are symlinks into `.venv/Lib/site-packages/streamlit/.agents/skills/`. They break if `.venv` is missing — run `uv sync` to restore them. Use that skill for any Streamlit work.
