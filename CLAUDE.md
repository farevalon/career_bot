# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Managed with **uv** (`uv_build` backend, src layout). Python 3.14 (`.python-version`).

```sh
uv sync                                          # install deps (incl. dev: pytest, ruff, pre-commit) into .venv
uv run streamlit run main.py                     # run the app (main.py is in the project root)
uv run python -m pytest                          # all tests; no network or API key needed
uv run python -m pytest tests/test_parallel.py::test_settings_workers   # single test
uv run pre-commit run --all-files                # ruff, uv.lock check, reuse lint, file checks, pytest (same as GitHub CI)
uv run ruff check .                              # lint (config in pyproject.toml)
uv run --no-project --with-requirements docs/requirements.txt mkdocs build --strict   # developer docs
uv run python scripts/ingest_wef.py [--url URL]  # pre-build the WEF vector store
uv run python scripts/fetch_jobs.py "data scientist" "Berlin" # smoke-test the job sources
uv run python scripts/job_descriptions.py download|index|search "query"   # job-description corpus (download is free)
uv run python scripts/evaluate_rag.py retrieval|answers|agreement            # evaluation (answers spends credit)
uv run python scripts/openrouter_usage.py        # OpenRouter usage line for the current PR's CHANGELOG entry
```

Use `python -m pytest`, not the `pytest` console script: the `.venv` launchers can point at the project's previous
folder after a move (`uv sync --reinstall` fixes them). No type checker is configured.

## Architecture

Streamlit career-advice app: CV → structured profile → job-market data + WEF report RAG → LLM assessments and a
tool-calling chatbot. All LLM and embedding calls go through OpenRouter's OpenAI-compatible API.

**Layout.** `main.py` (project root) is the Streamlit entry point; it puts `src/` on `sys.path`. Modules are grouped
by concern into subpackages of `src/career_bot/`: `core/` (config, llm, prompts, usage, parallel), `data/` (models,
cv_parser, market_data, job_descriptions, session_io), `retrieval/` (knowledge_base, rag, rerank), `assessment/` (analysis, matching), `chat/`
(chatbot, tools), `evaluation/` (dataset, metrics, judge, runner) and `ui/` (Streamlit, incl. state). Import modules by full path, e.g.
`from career_bot.retrieval import rag`; package `__init__` files hold only a docstring (except `ui`, which re-exports
the tab functions). New modules go into the matching subpackage; no generic `modules/` or `utils/` folder.

**Flow.** `main.py` renders `ui.assessment_panel()` (the single "Generate assessment" button) *above* the tabs, then
the tabs, then `ui.sidebar()` last. The theme is in `.streamlit/config.toml`. Tab labels are static
(a changing label resets the selected tab); progress is shown by `common.progress_strip()`. Settings sections are
expanders, so don't nest another expander inside them. Order matters: results produced by the button in a run appear in the tabs in
that same run, and the sidebar's cost totals include calls made during that run. The button is enabled only once
`st.session_state.profile` exists (set by "Extract profile from CV").

**Assessment pipeline** (`ui/assessment.py` → `assessment/analysis.py`). Job market analysis → strategic projection →
development plan run sequentially because each prompt consumes the previous output (`{assessment}`, `{strategy}`).
Parallelism lives *inside* `analysis.run_job_market_step`, a dependency-driven `TaskGroup`: job sites ∥ WEF
retrieval; once postings arrive, profile match and chat indexing start; the LLM assessment starts when WEF
passages arrive. Side-task failures are returned as error strings, not raised.

**Parallelism** (`core/parallel.py`). `run_parallel` / `TaskGroup` run tasks in a copy of the caller's `contextvars`
context and degrade to sequential when `settings.workers == 1` (Settings → Performance toggle off). Worker threads
must not call `st.*`; UI updates go through the calling thread (e.g. `on_progress`).

**Usage/cost tracking** (`core/usage.py`). The active `UsageTracker` is a `ContextVar`, activated from
`st.session_state.usage` at the start of every run in `main.py`; `usage.feature("...")` labels calls. Recording
happens in two places: `UsageCallbackHandler` (attached to every `ChatOpenAI` in `llm.get_llm`) and
`OpenRouterEmbeddings` in `retrieval/knowledge_base.py`. New LLM or embedding code must go through `llm.get_llm` /
`kb.get_embeddings` (or, for reranking, `rerank.rerank`) to be counted. Cost comes from OpenRouter's `usage.cost`, else an estimate from its price list.

**LLM settings.** `llm.request_extras` sends `reasoning.effort` and `usage.include` via `extra_body`; `max_tokens`
covers reasoning tokens too.

**RAG** (`retrieval/rag.py`, `retrieval/knowledge_base.py`). Query translation (multi-query + step-back) → all variants embedded in one
request → per variant a Chroma vector search plus, with `settings.rag_hybrid`, a BM25 keyword search
(`rag.keyword_index`, cached per collection size), both optionally restricted by a metadata filter (`where=`) →
Reciprocal Rank Fusion → with a `reranker` (`retrieval/rerank.py`, OpenRouter `/rerank`, on when
`settings.rag_rerank` and a key is set; `RERANK_MODEL="llm (chat model)"` / `rerank.llm_rerank` scores with the chat
model when guardrails block the rerank models) the fused pool of `rag_candidates` is re-scored; a failing reranker falls
back to the RRF order → `limit_per_doc` caps chunks per `job_id` → top `rag_top_n`. Multi-key `where` filters go
through `rag.chroma_filter` (`$and`). Chroma persists in `data/chroma`, with one collection
per embedding model (`collection_name`), so switching embedding models never mixes vector sizes. The WEF store is
auto-built on first use if empty.

**Job-description corpus** (`data/job_descriptions.py`): Arbeitsagentur search (`pc/v6/jobs`) + details
(`pc/v4/jobdetails/<base64 refnr>`; v4 search returns 403). Positions come from titles (`classify_title`); plain
"Data Scientist" titles are classified from the description (`classify_description`). Saved to
`data/job_descriptions/jobs.jsonl`, indexed into `JD_COLLECTION` with a header line per chunk and `position` /
`job_id` metadata; searched by the `search_job_descriptions` tool.

**Evaluation** (`evaluation/`, `scripts/evaluate_rag.py`, docs in `docs/evaluation.md`). `evals/fit_queries.json`
holds 20 synthetic cases validated by `dataset.EvalCase`. `runner.compare_retrieval` A/B-tests retrieval configs
(relevance = posting position matches the case); `runner.run_answers` asks the real `chatbot.chat` and grades with
`judge.judge_answer` (`prompts/judge_fit_answer.md`, judge model `config.JUDGE_MODEL`, another vendor than the chat
model); `human_review_rows` writes the blind human sheet, `metrics.agreement` compares human and judge. Outputs go
to `data/evals/` (gitignored).

**Prompts** live in `prompts/*.md`, not in code. A `---HUMAN---` line splits system and human messages;
`{placeholders}` become template variables, and `tests/test_prompts.py` asserts the exact variable set per prompt,
so update it when adding a variable. The assessment prompts take `{detail}` from `config.DETAIL_LEVELS`.
`chat_system.md` is filled with `str.format` (not a LangChain template), including `{follow_up_instructions}`;
`chatbot.split_follow_ups` strips the suggested questions from the answer.

**Languages.** `settings.language` fills `{language}` in the three assessment prompts (passed explicitly through
`analysis.*`) and `chat_system.md`. `query_translation.md` always writes English queries because the corpus is English.

**Security and validation.** Safety rules live in `prompts/chat_system.md` (scope, prompt injection, personal data);
input limits in `chatbot.validate_question`, `cv_parser` (`MAX_CV_BYTES`, `MAX_CV_CHARS`) and `tools.MAX_TOOL_INPUT`.
Keep new tools' model-generated arguments bounded the same way.

**Session state** (`ui/state.py`): `DEFAULTS` are cleared by "Reset session"; `settings` and `usage` are deliberately
kept. `data/session_io.py` serialises the session to JSON/PDF in `sessions/` and restores it; add new persistent state there
too (`snapshot`/`restore`, and `SAVED_SETTINGS` for settings fields).

**Job sources** (`data/market_data.py`): LinkedIn guest endpoint and StepStone are HTML scraping (fragile);
Arbeitsagentur is a public REST API. Each source fails independently into an `errors` dict.

## Configuration and secrets

- `.env` holds `OPENROUTER_API_KEY` (optional: `CAREER_BOT_MODEL`, `EMBEDDING_MODEL`, `CAREER_BOT_ROOT`); copy from
  `.env.example`. `config.find_project_root` locates `prompts/` by walking up from the module or cwd.
- `sessions/` (saved sessions with CV data), `data/` (downloaded reports, job descriptions, Chroma, eval runs) and `site/` (built docs) are
  gitignored. Don't commit generated exports or CVs. `docs/` is the documentation and is committed.
- `OPENROUTER_MANAGEMENT_KEY` (optional, maintainers only) lets `scripts/openrouter_usage.py` read OpenRouter's
  analytics API; without it the script sums usage from `sessions/*.json`.
- Licensing: REUSE-compliant via `REUSE.toml` (all files MIT) and `LICENSES/MIT.txt`; the `reuse` pre-commit hook
  checks it. `LICENSE` stays for GitHub's licence detection.
- `.deepeval/` is gitignored in case DeepEval is added; the current LLM-as-judge evaluation is `scripts/evaluate_rag.py`.

## Documentation

- `docs/` + `mkdocs.yml`: one documentation site (user guide, developer docs, API reference), MkDocs' built-in
  `readthedocs` theme, published to GitHub Pages by `.github/workflows/pages.yml` (no Read the Docs). API pages come
  from docstrings via mkdocstrings, so new public functions need docstrings. Keep `mkdocs<2` (2.0 drops the plugin
  system). `docs/requirements.md` maps the project requirements,
  evaluation criteria and optional tasks to the code: update it when one of them changes.
- `docs/user-guide.md`: the detailed guide for non-coders; the README's "For non-developers" section is its short
  version. Update both when user-visible behaviour changes.

## Pull requests and commits

Full contributor rules: `CONTRIBUTING.md`. In short:


- Before opening a PR, update `.gitignore`, `CLAUDE.md`, `README.md` and `CHANGELOG.md`. The CHANGELOG gets one
  section per PR with the changes and the OpenRouter usage line from `scripts/openrouter_usage.py`. The checklist is
  in `.github/pull_request_template.md`.
- `uv run pre-commit run --all-files` must pass. CI (`.github/workflows/ci.yml`) runs the same hooks as the jobs the
  `protect-main` ruleset requires: `lint`, `test (ubuntu-latest)`, `test (windows-latest)`, `docs`. Don't rename
  them without updating the ruleset.
- Commits made from the Claude Code CLI end with `Co-Authored-By: Claude <noreply@anthropic.com>`, so Claude is listed
  as a contributor.
- Work on a feature branch; never commit to `main` directly.

## Agent skills

`.claude/skills/developing-with-streamlit` and `.agents/skills/developing-with-streamlit` are symlinks into
`.venv/Lib/site-packages/streamlit/.agents/skills/`. They break if `.venv` is missing; run `uv sync` to restore
them. Use that skill for any Streamlit work.

## Testing the UI without API calls

`streamlit.testing.v1.AppTest.from_file("main.py")` runs the app headlessly (see `tests/test_main.py`). Inject state via
`at.session_state[...]` before `run()`, and monkeypatch `analysis.*` / `state.get_llm` to avoid OpenRouter calls.
