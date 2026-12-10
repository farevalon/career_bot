# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No release has been tagged yet (the package version is still
0.1.0), so changes are grouped by pull request, newest first.

Each pull request lists the **OpenRouter usage** (calls, tokens, cost) made while it was developed, from
`uv run python scripts/openrouter_usage.py` over the PR's time window. The source is named on each line: OpenRouter's
analytics API when `OPENROUTER_MANAGEMENT_KEY` is set, otherwise the per-call usage the app recorded in saved
sessions (calls from sessions that were never saved are missing). Claude Code's own tokens are not OpenRouter calls
and are not included.

## [Unreleased]

### Job-description RAG, reranking and evaluation (PR pending) - branch `feature/job-descriptions-rag-eval`

**OpenRouter usage:** 71 calls, 141,728 tokens (all input), $0.0028 (source: usage printed by
`scripts/job_descriptions.py index` and `data/evals/<run>/usage.csv` of `scripts/evaluate_rag.py retrieval`;
`scripts/openrouter_usage.py` sees only saved app sessions, of which there were none). 11 embedding calls indexed
676 chunks; 60 query embeddings for the retrieval A/B; the rerank calls were refused by the account's guardrail and
not billed. Probe calls to `/rerank` while debugging were also refused. No chat-model calls.

#### Added
- Job-description corpus: about 100 full postings for Senior Data Scientist, Lead Data Scientist and Senior Research
  Scientist from the Bundesagentur für Arbeit API, classified by title (plain "Data Scientist" titles by seniority
  or leadership signals in the description), filtered, deduplicated and balanced (`data/job_descriptions.py`,
  `scripts/job_descriptions.py download|index|search`, Settings → Knowledge base button).
- Its own Chroma collection with 900-character chunks, a contextual header line (title, employer, location,
  position) and position / employer / URL metadata; the `search_job_descriptions` chat tool with a position filter.
- Cross-encoder reranking through OpenRouter's `/rerank` endpoint (`retrieval/rerank.py`, default
  `cohere/rerank-5-fast`, Settings → Retrieval), on a wider candidate pool, with fallback to the fused order and
  cost tracking; a per-posting diversity cap (`rag.limit_per_doc`) and multi-key metadata filters
  (`rag.chroma_filter`).
- Evaluation (`evaluation/`, `scripts/evaluate_rag.py`, `docs/evaluation.md`): 20 synthetic fit questions with
  reference recommendations, expected points and must-avoid items (`evals/fit_queries.json`); retrieval A/B test
  (vector vs hybrid vs hybrid + rerank: precision, hit rate, MRR, nDCG); LLM-as-judge with a human-centred rubric
  (`prompts/judge_fit_answer.md`, judge from another vendor); a blind human review sheet and judge–human agreement
  (weighted kappa); recommendations for running and extending it.
- An LLM reranker option (`rerank.llm_rerank`, `RERANK_MODEL="llm (chat model)"`) for accounts whose OpenRouter
  guardrails block the rerank models; reranker errors quote OpenRouter's reason.
- REUSE compliance (`REUSE.toml`, `LICENSES/MIT.txt`, `reuse lint` pre-commit hook) and README badges: licence,
  REUSE, project status, CI, docs, Python, uv, Ruff, pre-commit, Streamlit, LangChain.
- Tests for the corpus, reranking, retrieval changes and evaluation (all offline).

#### Fixed
- The Arbeitsagentur job source: the `pc/v4/jobs` search now returns 403, so the app uses `pc/v6/jobs` and its new
  field names.

#### Changed
- Citations of postings show title and employer (`rag.doc_label`); the chat prompt describes the new tool.

### Requirements, docs, tooling and tests (PR pending) - branch `feature/docs-tooling-tests`

**OpenRouter usage:** 0 calls, 0 tokens (0 in / 0 out), $0.0000 (source: saved app sessions). All tests use fake
models; no app session was run on this branch.

#### Added
- CI split into the jobs the `protect-main` ruleset requires: `lint`, `test (ubuntu-latest)`,
  `test (windows-latest)` and `docs` (tests now also run on Windows).
- One documentation site on GitHub Pages (<https://farevalon.github.io/career_bot/>) in the Read the Docs style
  (MkDocs' built-in `readthedocs` theme): user guide, developer docs and API reference. `mkdocs<2` pinned because
  MkDocs 2.0 drops the plugin system mkdocstrings needs.
- UI quick wins: a progress strip of badges (Profile → Assessment → Chat), tab icons, a missing-API-key banner,
  clickable starter questions in the empty chat, Markdown downloads on all three assessment tabs, Settings grouped
  into collapsible sections, a sidebar with API-key status and cost per feature, and a theme in
  `.streamlit/config.toml`.
- Hybrid search (optional task, hard): BM25 keyword ranking (`rag.BM25`) runs next to vector search for every query
  variant and both are fused by RRF; the index is cached per collection size; on by default, toggle in Settings →
  Retrieval, saved with sessions.
- Multi-language support (optional task, hard): Settings → Answer language for the assessments and chat; the chat
  follows the user's language; search queries are always written in English, so questions in any language find
  the English report passages.
- Structured retrieval: `rag.retrieve(where=...)` metadata filter; `search_collected_jobs` can search one job board.
- Security: safety rules in `prompts/chat_system.md` (scope, prompt injection, personal data, protected
  characteristics, legal/visa referral); the CV prompt ignores instructions inside the CV.
- Input validation: chat questions (non-empty, at most 1000 characters, also enforced by the input box), CVs at most
  5 MB, tool arguments at most 200 characters.
- Tests for `main.py` (Streamlit `AppTest`: tabs, chat with a tool call, assessment, errors, reset) and the
  principal functions (tools, LLM factory, CV parsing, WEF ingestion, job-source parsers, assessment prompts,
  usage script, hybrid search, languages): 55 → 92 tests, coverage 57% → 89%.
- Pre-commit hooks (file checks, ruff, `uv.lock` check, pytest) and a GitHub Actions CI that runs the same hooks
  and a strict docs build.
- Documentation: a short non-developer section in the README; one MkDocs site with the detailed user guide
  (`docs/user-guide.md`), architecture, setup,
  usage, development guide, requirements map and API reference generated from docstrings, published to GitHub
  Pages by `.github/workflows/pages.yml` (no Read the Docs, so one host and one build).
- `scripts/openrouter_usage.py`: OpenRouter tokens and cost per PR for this changelog.
- `docs/requirements.md` mirrors the project brief section by section (task description, core requirements,
  optional tasks by level, evaluation criteria, bonus) with status and code locations.
- `.vscode/extensions.json` with the recommended VS Code extensions (the brief's intended editor); `.gitignore`
  keeps the rest of `.vscode/` local.
- `CONTRIBUTING.md` with the contributor rules, MIT `LICENSE`, PR template with the pre-PR checklist, ruff and pytest configuration in `pyproject.toml`.

#### Changed
- Layout: `main.py` moved to the project root (`uv run streamlit run main.py`); `src/career_bot/modules/` removed and
  its modules grouped by concern into subpackages, like `ui/`: `core/` (config, llm, prompts, usage, parallel),
  `data/` (models, cv_parser, market_data, session_io), `retrieval/` (knowledge_base, rag), `assessment/` (analysis,
  matching), `chat/` (chatbot, tools); `state` moved into `ui/`. Imports are `career_bot.<package>.<module>`; module
  names are unchanged. Docs, README, CLAUDE.md, CONTRIBUTING and the API reference (one page per package) follow the
  new layout.
- Saved sessions moved from `docs/` to `sessions/`; `docs/` now holds the documentation.
- `market_data.fetch_job_market` uses the shared `run_parallel` helper instead of its own thread pool.
- Simplified `rag.retrieve` (one code path) and the chat loop (`AIMessage.text`).
- Lint clean under the new ruff rules (`zip(strict=True)`, PEP 695 generics, line length 120).

#### Removed
- The `career-bot` console script, which pointed at a function that did not exist.

### Changelog update ([#4](https://github.com/farevalon/career_bot/pull/4)) - merged 2026-11-30

**OpenRouter usage:** 0 calls, 0 tokens (0 in / 0 out), $0.0000 (source: saved app sessions)

#### Changed
- CHANGELOG entries for the merged PRs #1-#3.

### Refactoring and documentation ([#3](https://github.com/farevalon/career_bot/pull/3)) - merged 2026-11-30

**OpenRouter usage:** 33 calls, 263,479 tokens (257,299 in / 6,180 out), $0.0093 (source: saved app sessions)

#### Changed
- Split `modules/ui.py` (560 lines) into the `modules/ui/` package: `common`, `assessment`, `tabs`, `match_view`,
  `chat`, `settings`, `sidebar`. `main.py` still calls the same `ui.*` functions; behaviour is unchanged.
- Follow-up question parsing in `chatbot.py` reuses `rag.parse_queries` instead of a duplicate regex.
- README rewritten for the current app: setup with `uv sync`, the single assessment button, cost tracking,
  sessions, parallel execution, module map.
- CLAUDE.md rewritten with commands and the cross-module architecture.

#### Added
- `pytest` as a dev dependency, so `uv run pytest` works after `uv sync`.
- `.env.example` listing `OPENROUTER_API_KEY` and the optional environment variables.
- This changelog.

### Parallel execution and a single assessment button ([#2](https://github.com/farevalon/career_bot/pull/2)) - merged 2026-11-30

**OpenRouter usage:** 0 calls, 0 tokens (0 in / 0 out), $0.0000 (source: saved app sessions)

PR #2 was merged into PR #1's branch after PR #1 had already reached `main`, so its commit (`8edc152`) arrived in
`main` via PR #3.

#### Added
- Settings → Performance: toggle for parallel execution and a maximum-workers slider (saved with sessions).
- Job market step starts each task as soon as its inputs are ready: job sites ∥ WEF retrieval, then profile match
  and chat indexing alongside the LLM assessment. Failed side tasks show a warning instead of stopping the step.
- Chat runs several tool calls from one model turn concurrently.
- Embedding batches and WEF report downloads are sent concurrently.
- `modules/parallel.py` with `run_parallel` and `TaskGroup`; worker threads keep the active cost tracker.

#### Changed
- One **Generate assessment** button above the tabs replaces the three per-tab buttons. It runs job market analysis,
  strategic development and personal development in order and is enabled once the profile is extracted.
- One Concise / Detailed switch applies to all three assessments.
- Report search embeds all query variants in one request instead of one request per variant.
- Usage tracker is thread-safe.

### Career consultant app ([#1](https://github.com/farevalon/career_bot/pull/1)) - merged 2026-11-30

**OpenRouter usage:** 25 calls, 26,933 tokens (22,032 in / 4,901 out), $0.0041 (source: saved app sessions)

#### Added
- Streamlit app: user information, job market analysis, strategic development, personal development, career chat
  and settings tabs; CV parsing, job-site retrieval, WEF report RAG with query translation and rank fusion, and a
  tool-calling chatbot, all through OpenRouter.
- Settings for maximum tokens and reasoning effort.
- Concise / Detailed option for the assessments.
- Profile match: embedding similarity between the candidate profile and job postings, shown as radar charts and a
  score table.
- Suggested follow-up questions in the career chat.
- Session saving to `docs/` as restorable JSON and a PDF report; restore from Settings.
- Token and cost tracking for every chat and embedding call, shown in Settings and a sidebar cost tracker.

#### Changed
- "Industry analysis" tab renamed to "Job market analysis".
- Chat box sized to its content until the conversation needs scrolling.

## [0.1.0] - Initial project setup

Not a tagged release: the initial commit (`b3bdfac`), with the version set in `pyproject.toml`.

- Project scaffold managed with uv.

[Unreleased]: https://github.com/farevalon/career_bot/compare/b3bdfac...main
[0.1.0]: https://github.com/farevalon/career_bot/commit/b3bdfac
