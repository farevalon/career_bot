# Setup

## Requirements

- [uv](https://docs.astral.sh/uv/) (installs Python 3.14 from `.python-version` if needed)
- An [OpenRouter API key](https://openrouter.ai/keys)
- VS Code is the intended editor; `.vscode/` is gitignored, so editor settings stay local.

## Install and run

```bash
git clone https://github.com/farevalon/career_bot.git
cd career_bot
uv sync                                     # .venv from uv.lock, including dev tools
cp .env.example .env                        # then set OPENROUTER_API_KEY
uv run python scripts/ingest_wef.py         # optional: pre-build the WEF vector store (a few minutes)
uv run streamlit run main.py
```

The app opens at <http://localhost:8501>.

## Environment variables (`.env`)

| Variable | Required | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | yes | All LLM and embedding calls |
| `CAREER_BOT_MODEL` | no | Default chat model (also selectable in Settings) |
| `EMBEDDING_MODEL` | no | Default embedding model |
| `CAREER_BOT_ROOT` | no | Folder containing `prompts/` when running from elsewhere |
| `OPENROUTER_MANAGEMENT_KEY` | no | Management key, used only by `scripts/openrouter_usage.py` for the CHANGELOG usage lines |

`.env` is gitignored. The API key is never written to saved sessions.

## Developer tools

```bash
uv run pre-commit install                   # once: hooks run on every commit (same as CI)
uv run pre-commit run --all-files           # ruff, uv.lock check, file checks, pytest
uv run python -m pytest                     # tests only (no network or API key needed)
uv run --no-project --with-requirements docs/requirements.txt mkdocs serve   # these docs at :8000
```

!!! note "Moved project folder?"
    If `uv run pytest` reports imports from an old path, the console scripts in `.venv` still point at the
    previous location. Use `uv run python -m pytest`, or recreate the environment with `uv sync --reinstall`.

## Data folders

| Folder | Content | In git |
|---|---|---|
| `data/raw/` | Downloaded WEF report PDFs | no |
| `data/chroma/` | Chroma vector store (one collection per embedding model) | no |
| `sessions/` | Saved sessions, JSON + PDF (contain CV data) | no |
