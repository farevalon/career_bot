# Career Consultant Bot

A Streamlit app that gives career advice grounded in the **World Economic Forum Future of Jobs Report 2025** and
**live job postings** (LinkedIn, StepStone, Bundesagentur für Arbeit). It combines:

- **Advanced RAG**: query translation (multi-query + step-back), hybrid search (vectors + BM25 keywords) with
  metadata filters, and Reciprocal Rank Fusion, with numbered source citations.
- **Multi-language**: assessments and chat answers in English, German, Spanish, French, Italian, Portuguese or any
  typed language; retrieval stays accurate through English search queries.
- **Tool calling**: a LangChain loop with four domain tools (report search, posting search, live job search,
  skill-gap analysis).
- **Domain specialisation**: CV → structured profile → job market analysis → strategic projection → personal
  development plan, with career-specific prompts and safety rules.
- **OpenRouter** for every LLM and embedding call (OpenAI-compatible SDK through `langchain-openai`), with token and
  cost tracking per call.

| Audience | Where to go |
|---|---|
| Users (no coding) | [User guide](user-guide.md) |
| Developers | This site: [Setup](setup.md), [Architecture](architecture.md), [API reference](reference/chat.md) |
| Reviewers | [Requirements map](requirements.md): every requirement, evaluation criterion and optional task, with the code that implements it |

## Project layout

```text
main.py                         # Streamlit entry point (uv run streamlit run main.py)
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
docs/  mkdocs.yml               # this site (MkDocs, readthedocs theme, published on GitHub Pages)
```
