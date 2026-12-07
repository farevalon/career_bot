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
| Users (no coding) | The user guide on GitHub Pages (published from `pages/`) |
| Developers | This site: [Setup](setup.md), [Architecture](architecture.md), [API reference](reference/chatbot.md) |
| Reviewers | [Requirements map](requirements.md): every requirement, evaluation criterion and optional task, with the code that implements it |

## Project layout

```text
main.py                     # Streamlit entry point (streamlit run main.py)
src/career_bot/             # the package: one responsibility per module
├── config.py               # Settings (env + Settings tab), model lists, detail levels
├── llm.py                  # ChatOpenAI pointed at OpenRouter (reasoning, usage callback)
├── usage.py                # token / cost tracking
├── parallel.py             # run_parallel / TaskGroup
├── prompts.py              # loads prompts/*.md
├── models.py               # CandidateProfile, preferences, pure helpers
├── cv_parser.py            # PDF / DOCX / TXT -> text -> structured profile
├── market_data.py          # LinkedIn / StepStone scraping, Arbeitsagentur API
├── knowledge_base.py       # chunking, embeddings, Chroma stores
├── rag.py                  # query translation, filtered search, RRF
├── matching.py             # profile <-> posting embedding similarity
├── analysis.py             # job market step, projection, development plan
├── tools.py, chatbot.py    # chatbot tools and the tool-calling loop
├── session_io.py           # session JSON / PDF save and restore
├── state.py                # Streamlit session-state defaults
└── ui/                     # one module per UI area
prompts/                    # all prompt templates (Markdown)
scripts/                    # ingest_wef.py, fetch_jobs.py, openrouter_usage.py
tests/                      # pytest, no network or API key needed
docs/                       # this documentation (MkDocs, Read the Docs)
pages/                      # user guide (GitHub Pages)
```
