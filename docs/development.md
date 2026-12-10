# Development

The contributor rules are in `CONTRIBUTING.md` in the repository root; this page explains the tooling behind them.

## Tests

```bash
uv run python -m pytest                                   # 90+ tests, no network or API key
uv run python -m pytest --cov=career_bot --cov-report=term-missing
```

| File | Covers |
|---|---|
| `test_main.py` | `main.py` end to end with Streamlit `AppTest`: tabs, chat with a tool call, assessment, errors, reset |
| `test_tools.py` | The four chatbot tools, metadata filter, input clipping, failure handling |
| `test_pipeline_functions.py` | LLM factory, CV parsing, WEF ingestion, posting indexing, job-source parsers, assessment prompts |
| `test_rag.py`, `test_chatbot.py` | Query translation, RRF, filtered retrieval, tool loop, question validation |
| `test_job_market_step.py`, `test_parallel.py` | Dependency-driven parallel job market step |
| `test_new_features.py` | Usage tracking, follow-up questions, profile match, sessions |
| `test_openrouter_usage.py` | The CHANGELOG usage script |
| `test_hybrid_and_language.py` | BM25 ranking, hybrid retrieval and its cache, answer language in prompts and sessions |

The LLM is replaced by LangChain fake models; the vector store, job sites and embeddings by small fakes.

## Pre-commit and CI

`.pre-commit-config.yaml` runs file checks, `ruff check --fix`, the `uv.lock` check, `reuse lint` and pytest. Install once with
`uv run pre-commit install`. GitHub Actions (`.github/workflows/ci.yml`) runs the same checks in the four jobs the
`protect-main` ruleset requires before merging:

| Job | What it runs |
|---|---|
| `lint` | `pre-commit run --all-files` without pytest (file checks, ruff, `uv.lock` check, `reuse lint`) |
| `test (ubuntu-latest)`, `test (windows-latest)` | `uv run python -m pytest` on both systems |
| `docs` | `mkdocs build --strict`, the same build GitHub Pages publishes |

The job names are part of the ruleset: renaming a job blocks merging until the ruleset is updated as well.

The docs use MkDocs' built-in `readthedocs` theme and stay on MkDocs 1.x (`mkdocs<2` in `docs/requirements.txt`):
MkDocs 2.0 drops the plugin system that mkdocstrings needs.

## Pull requests

Before opening a PR, update:

1. `.gitignore`: new generated, local or secret files
2. `CLAUDE.md`: architecture, commands or conventions
3. `README.md`: setup or usage
4. `CHANGELOG.md`: a section for the PR with the changes and the OpenRouter usage line:

```bash
uv run python scripts/openrouter_usage.py          # window: since the branch left origin/main, until now
```

With `OPENROUTER_MANAGEMENT_KEY` set, the numbers come from OpenRouter's analytics API (all calls in the window);
otherwise from the per-call usage the app recorded in saved sessions (`sessions/*.json`).

The PR template (`.github/pull_request_template.md`) repeats this checklist.

## Commits made with Claude Code

Commits created through the Claude Code CLI end with the trailer

```text
Co-Authored-By: Claude <noreply@anthropic.com>
```

so GitHub lists Claude as a co-author; PR descriptions end with "🤖 Generated with Claude Code".

## Documentation

- One site for everyone: `docs/` + `mkdocs.yml` (readthedocs theme), published to GitHub Pages by
  `.github/workflows/pages.yml` on every push to `main` that touches the docs or `src/`. API pages are generated
  from docstrings, so documenting a function in code updates the reference.
- The user guide for non-coders is a page of that site: `docs/user-guide.md`.
