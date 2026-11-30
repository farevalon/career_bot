# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No release has been tagged yet (the package version is still
0.1.0), so changes are grouped by pull request, newest first. All three pull requests below are merged into `main`.

## [Unreleased]

### Refactoring and documentation ([#3](https://github.com/farevalon/career_bot/pull/3)) - merged 2026-11-30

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
