# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Managed with **uv** (`uv_build` backend, src layout). Python 3.14 (`.python-version`).

```sh
uv sync                                          # install deps (incl. dev: pytest) into .venv
uv run streamlit run src/career_bot/main.py      # run the app
uv run pytest                                    # all tests; no network or API key needed
uv run pytest tests/test_parallel.py::test_settings_workers   # single test
uv run python scripts/ingest_wef.py [--url URL]  # pre-build the WEF vector store
uv run python scripts/fetch_jobs.py "data scientist" "Berlin" # smoke-test the job sources
```

No linter or type checker is configured. `.gitignore` anticipates ruff and mypy; `uv run --with ruff ruff check src`
works ad hoc.

## Architecture

Streamlit career-advice app: CV → structured profile → job-market data + WEF report RAG → LLM assessments and a
tool-calling chatbot. All LLM and embedding calls go through OpenRouter's OpenAI-compatible API.

**Flow.** `main.py` renders `ui.assessment_panel()` (the single "Generate assessment" button) *above* the tabs, then
the tabs, then `ui.sidebar()` last. Order matters: results produced by the button in a run appear in the tabs in
that same run, and the sidebar's cost totals include calls made during that run. The button is enabled only once
`st.session_state.profile` exists (set by "Extract profile from CV").

**Assessment pipeline** (`ui/assessment.py` → `analysis.py`). Job market analysis → strategic projection →
development plan run sequentially because each prompt consumes the previous output (`{assessment}`, `{strategy}`).
Parallelism lives *inside* `analysis.run_job_market_step`, a dependency-driven `TaskGroup`: job sites ∥ WEF
retrieval; once postings arrive, profile match and chat indexing start; the LLM assessment starts when WEF
passages arrive. Side-task failures are returned as error strings, not raised.

**Parallelism** (`parallel.py`). `run_parallel` / `TaskGroup` run tasks in a copy of the caller's `contextvars`
context and degrade to sequential when `settings.workers == 1` (Settings → Performance toggle off). Worker threads
must not call `st.*`; UI updates go through the calling thread (e.g. `on_progress`).

**Usage/cost tracking** (`usage.py`). The active `UsageTracker` is a `ContextVar`, activated from
`st.session_state.usage` at the start of every run in `main.py`; `usage.feature("...")` labels calls. Recording
happens in two places: `UsageCallbackHandler` (attached to every `ChatOpenAI` in `llm.get_llm`) and
`OpenRouterEmbeddings` in `knowledge_base.py`. New LLM or embedding code must go through `llm.get_llm` /
`kb.get_embeddings` to be counted. Cost comes from OpenRouter's `usage.cost`, else an estimate from its price list.

**LLM settings.** `llm.request_extras` sends `reasoning.effort` and `usage.include` via `extra_body`; `max_tokens`
covers reasoning tokens too.

**RAG** (`rag.py`, `knowledge_base.py`). Query translation (multi-query + step-back) → all variants embedded in one
request → Chroma search per variant → Reciprocal Rank Fusion. Chroma persists in `data/chroma`, with one collection
per embedding model (`collection_name`), so switching embedding models never mixes vector sizes. The WEF store is
auto-built on first use if empty.

**Prompts** live in `prompts/*.md`, not in code. A `---HUMAN---` line splits system and human messages;
`{placeholders}` become template variables, and `tests/test_prompts.py` asserts the exact variable set per prompt,
so update it when adding a variable. The assessment prompts take `{detail}` from `config.DETAIL_LEVELS`.
`chat_system.md` is filled with `str.format` (not a LangChain template), including `{follow_up_instructions}`;
`chatbot.split_follow_ups` strips the suggested questions from the answer.

**Session state** (`state.py`): `DEFAULTS` are cleared by "Reset session"; `settings` and `usage` are deliberately
kept. `session_io.py` serialises the session to JSON/PDF in `docs/` and restores it; add new persistent state there
too (`snapshot`/`restore`, and `SAVED_SETTINGS` for settings fields).

**Job sources** (`market_data.py`): LinkedIn guest endpoint and StepStone are HTML scraping (fragile);
Arbeitsagentur is a public REST API. Each source fails independently into an `errors` dict.

## Configuration and secrets

- `.env` holds `OPENROUTER_API_KEY` (optional: `CAREER_BOT_MODEL`, `EMBEDDING_MODEL`, `CAREER_BOT_ROOT`); copy from
  `.env.example`. `config.find_project_root` locates `prompts/` by walking up from the module or cwd.
- `docs/` (saved sessions with CV data) and `data/` (downloaded reports, Chroma) are gitignored. Don't commit
  generated exports or CVs.
- `.deepeval/` is gitignored for a planned LLM-as-judge script at `scripts/judge_prompts.py` (not yet present).

## Agent skills

`.claude/skills/developing-with-streamlit` and `.agents/skills/developing-with-streamlit` are symlinks into
`.venv/Lib/site-packages/streamlit/.agents/skills/`. They break if `.venv` is missing; run `uv sync` to restore
them. Use that skill for any Streamlit work.

## Testing the UI without API calls

`streamlit.testing.v1.AppTest.from_file("src/career_bot/main.py")` runs the app headlessly. Inject state via
`at.session_state[...]` before `run()`, and monkeypatch `analysis.*` / `state.get_llm` to avoid OpenRouter calls.
