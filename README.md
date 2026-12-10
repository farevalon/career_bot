# Career Consultant Bot

**License:**
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![REUSE status](https://api.reuse.software/badge/github.com/farevalon/career_bot)](https://api.reuse.software/info/github.com/farevalon/career_bot)\
**Status:**
[![Project Status: Active](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)
[![CI](https://github.com/farevalon/career_bot/actions/workflows/ci.yml/badge.svg)](https://github.com/farevalon/career_bot/actions/workflows/ci.yml)
[![Docs](https://github.com/farevalon/career_bot/actions/workflows/pages.yml/badge.svg)](https://farevalon.github.io/career_bot/)\
**Built with:**
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com)

Career advice grounded in the **World Economic Forum Future of Jobs Report 2025** and **live job-market data**
(LinkedIn, StepStone, Bundesagentur für Arbeit Jobbörse). Built with LangChain, advanced RAG (query translation,
hybrid BM25 + vector search, structured retrieval, rank fusion), multi-language answers, tool calling, a Chroma vector database and a Streamlit UI. All LLM and
embedding calls go through OpenRouter.

| Documentation | |
|---|---|
| User guide (non-coders) | <https://farevalon.github.io/career_bot/user-guide/> (source: [`docs/user-guide.md`](docs/user-guide.md)) |
| Developer docs and API reference | <https://farevalon.github.io/career_bot/> (MkDocs, built from [`docs/`](docs/index.md)) |
| Requirements, evaluation criteria and optional tasks → code | [`docs/requirements.md`](docs/requirements.md) |
| Changes, tokens and OpenRouter cost per PR | [CHANGELOG.md](CHANGELOG.md) |

## For non-developers (short version)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and download this project (green **Code**
   button → **Download ZIP**, then unzip).
2. Get an API key at [openrouter.ai/keys](https://openrouter.ai/keys) and add a few dollars of credit.
3. Copy `.env.example` to `.env` and paste the key after `OPENROUTER_API_KEY=`.
4. In a terminal in the project folder, run `uv sync`, then `uv run streamlit run main.py`. The app opens in your
   browser.
5. Upload your CV, click **Extract profile from CV**, then **Generate assessment**, and ask questions in **Career
   chat**.

Your CV stays on your computer, apart from the text sent to the AI model. A full assessment costs a few cents.
The **[step-by-step user guide](https://farevalon.github.io/career_bot/user-guide/)** covers each screen, privacy,
costs and common errors.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and an [OpenRouter API key](https://openrouter.ai/keys).

```bash
uv sync                                     # .venv from uv.lock (Python 3.14, dev tools included)
cp .env.example .env                        # add your OPENROUTER_API_KEY
uv run python scripts/ingest_wef.py         # optional: pre-build the WEF vector store
uv run python scripts/job_descriptions.py download && uv run python scripts/job_descriptions.py index  # optional: job descriptions
uv run streamlit run main.py
```

## Using the app

1. **User information**: upload a CV (PDF, DOCX, TXT, MD; up to 5 MB) and click **Extract profile from CV**.
2. **Generate assessment** (above the tabs) runs the job market analysis, strategic projection and development
   plan in order, at the chosen **Concise / Detailed** level.
3. Ask follow-up questions in **Career chat**: answers cite WEF pages and list the tools used.

| Tab | What it shows |
|---|---|
| Job market analysis | Postings and WEF passages assessed by the LLM, cited passages, and a profile match (radar charts + scores) |
| Strategic development | Future demand, emerging roles, development areas, strategic paths |
| Personal development | Plan for 3 months, 6 months and 1–2 years, tailored to seniority; downloadable |
| Career chat | Advanced RAG over WEF + collected postings, tool calling, suggested follow-up questions |
| Settings | Models, temperature, tokens, reasoning, parallelism, sources, retrieval, knowledge base, costs, sessions |

Every OpenRouter call is recorded with tokens and cost (sidebar, Settings → Usage and cost, CSV export).
**Save session** writes a restorable JSON and a PDF report to `sessions/` (gitignored: it contains CV data).

## How it works

- **RAG**: WEF pages are chunked (1200 chars, 150 overlap) and embedded into Chroma. A question is rewritten into
  several queries plus a step-back query (always in English, the report's language). Each runs a vector search and a
  BM25 keyword search (hybrid, optionally with a metadata filter), all results are merged with Reciprocal Rank
  Fusion, and a cross-encoder reranker (OpenRouter `/rerank`) picks the passages for the LLM. Passages are cited
  as `[n]`.
- **Job descriptions**: about 100 full postings for Senior Data Scientist, Lead Data Scientist and Senior Research
  Scientist (Bundesagentur für Arbeit API) in their own Chroma collection, searched by the chat to judge how a
  background fits a role. 20 synthetic fit questions evaluate retrieval (A/B) and answers (LLM-as-judge plus human
  review): [docs/evaluation.md](docs/evaluation.md).
- **Languages**: Settings → Answer language (English, Deutsch, Español, Français, Italiano, Português or any other)
  sets the language of the assessments and chat.
- **Tools**: `search_wef_reports`, `search_collected_jobs` (filterable by job board), `search_job_descriptions`
  (filterable by position), `live_job_search`,
  `skill_gap_analysis`, run by a `bind_tools` loop in `chat/chatbot.py` (max 5 steps).
- **Security**: prompt-injection and scope rules in the prompts, bounded inputs (question, CV, tool arguments),
  API key only in `.env`, personal data kept local.

Details: [docs/architecture.md](docs/architecture.md).

## Structure

```text
main.py                         # Streamlit entry point (uv run streamlit run main.py)
.streamlit/config.toml          # Streamlit theme (accent colour, font)
src/career_bot/                 # the package, grouped by concern (one subpackage per area)
├── core/                       # infrastructure used everywhere
│   ├── config.py               #   Settings (env + Settings tab), model and language lists, detail levels
│   ├── llm.py                  #   ChatOpenAI pointed at OpenRouter (reasoning, usage callback)
│   ├── prompts.py              #   loads prompts/*.md
│   ├── usage.py                #   token / cost tracking
│   └── parallel.py             #   run_parallel / TaskGroup
├── data/                       # data in and out
│   ├── models.py               #   CandidateProfile, preferences, pure helpers
│   ├── cv_parser.py            #   PDF / DOCX / TXT -> text -> structured profile
│   ├── market_data.py          #   LinkedIn / StepStone scraping, Arbeitsagentur API
│   ├── job_descriptions.py     #   ~100 full postings for three positions (download, classify, balance)
│   └── session_io.py           #   session JSON / PDF save and restore
├── retrieval/                  # knowledge base and advanced RAG
│   ├── knowledge_base.py       #   chunking, embeddings, Chroma stores
│   ├── rag.py                  #   query translation, hybrid search (BM25 + vectors), filters, RRF, diversity
│   └── rerank.py               #   cross-encoder reranking via OpenRouter /rerank
├── assessment/                 # the three-step assessment pipeline
│   ├── analysis.py             #   job market step, strategic projection, development plan
│   └── matching.py             #   profile <-> posting embedding similarity
├── chat/                       # the career chatbot
│   ├── chatbot.py              #   tool-calling loop, question validation, follow-ups
│   └── tools.py                #   the five tools
├── evaluation/                 # synthetic fit questions, retrieval metrics, LLM-as-judge, human review
│   ├── dataset.py, metrics.py, judge.py
│   └── runner.py               #   retrieval A/B, answer runs, summaries, blind review sheet
└── ui/                         # Streamlit interface, one module per area
    ├── assessment.py, chat.py, match_view.py, settings.py, sidebar.py, tabs.py, common.py
    └── state.py                #   session-state defaults
prompts/                        # prompt templates (Markdown), incl. the judge prompt
evals/fit_queries.json          # 20 synthetic fit questions with reference labels
scripts/                        # ingest_wef.py, fetch_jobs.py, job_descriptions.py, evaluate_rag.py, openrouter_usage.py
tests/                          # pytest, no network or API key needed
docs/  mkdocs.yml               # documentation site on GitHub Pages: user guide, developer docs, API reference
```

## Development

```bash
uv run pre-commit install                   # once; the same hooks run in GitHub CI
uv run pre-commit run --all-files           # ruff, uv.lock check, file checks, pytest
uv run python -m pytest                     # tests only
uv run --no-project --with-requirements docs/requirements.txt mkdocs serve   # docs at localhost:8000
uv run python scripts/openrouter_usage.py   # OpenRouter usage line for this PR's CHANGELOG entry
uv run python scripts/evaluate_rag.py retrieval   # A/B test of retrieval strategies (cents)
uv run python scripts/evaluate_rag.py answers     # chatbot answers graded by an LLM judge (costs more)
```

Before opening a pull request, update `.gitignore`, `CLAUDE.md`, `README.md` and `CHANGELOG.md` (the PR template
has the checklist). See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/development.md](docs/development.md).

## Contributors

- fernando, author
- Claude (Anthropic), via Claude Code: commits made through the CLI carry
  `Co-Authored-By: Claude <noreply@anthropic.com>`

## Notes

- Scraping LinkedIn and StepStone is fragile and subject to their terms of use; each source fails independently.
  The Arbeitsagentur source is a public API.
- Each embedding model has its own Chroma collection. Changing the chunk size requires deleting `data/chroma`.
- The first assessment with WEF enabled downloads and embeds the report (a few minutes).

## License

[MIT](LICENSE)
