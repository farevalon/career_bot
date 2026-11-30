# Career Consultant Bot

Career advice grounded in **World Economic Forum** reports and **live job-market data** (LinkedIn, StepStone,
Bundesagentur für Arbeit Jobbörse). Sprint 2 project: LangChain, advanced RAG with query translation,
tool calling, a vector database (Chroma) and a Streamlit UI. LLM and embeddings run through OpenRouter.
See [CHANGELOG.md](CHANGELOG.md) for what changed.

## Setup (uv)
Requires [uv](https://docs.astral.sh/uv/). Python 3.14 is pinned in `.python-version`; uv installs it if needed.

```bash
uv sync                                    # create .venv from uv.lock (includes pytest)
cp .env.example .env                       # add your OPENROUTER_API_KEY
uv run python scripts/ingest_wef.py        # optional: pre-build the WEF vector store
uv run streamlit run src/career_bot/main.py
uv run pytest                              # no network or API key needed
```

Smoke-test the job sources from your machine:
```bash
uv run python scripts/fetch_jobs.py "data scientist" "Berlin"
```

## Using the app
1. **User information**: upload a CV (PDF, DOCX, TXT, MD) and click **Extract profile from CV**. Experience,
   skills and industries come from the CV; only target role, location and goal are entered manually.
2. **Generate assessment** (above the tabs, enabled once the profile is extracted) runs the three assessments
   in order, at the chosen **Concise / Detailed** level:

| Tab | What it shows |
|---|---|
| Job market analysis | Postings from the job sources plus WEF passages (RAG), assessed by the LLM. Metrics, top titles, cited passages, and a **profile match**: embedding similarity between your profile and each position, drawn as radar (spider) charts with a score table. |
| Strategic development | Future demand, emerging positions, development areas and strategic paths. Builds on the job market analysis. |
| Personal development | Plan for 3 months, 6 months and 1–2 years, tailored to seniority. Builds on both previous tabs. Downloadable. |
| Career chat | Domain chatbot: advanced RAG over WEF + collected postings, with tool calling and optional suggested follow-up questions. |
| Settings | Models, temperature, maximum tokens, reasoning effort, parallel execution, sources, retrieval, WEF knowledge base, usage and cost, session restore/reset. |

The three assessments run sequentially because each uses the previous result. Inside the job market step,
independent work runs in parallel (see below).

### Cost tracking
Every OpenRouter call (chat and embeddings) is recorded with its feature, model, input/output/reasoning tokens
and cost. The cost is the one OpenRouter reports; if it is missing, it is estimated from OpenRouter's price
list. Running totals are in the sidebar; per-feature totals, the full call log and a CSV export are in Settings.

### Saving sessions
**Save session** in the sidebar writes `docs/session_<timestamp>.json` (restorable under Settings → Session)
and a PDF report. `docs/` is gitignored because these files contain CV data. The API key is never saved.

### Parallel execution
Settings → Performance turns it on or off and sets the maximum workers. When on:
- job sites and WEF retrieval are fetched together; once postings arrive, the profile match and chat indexing
  run alongside the LLM assessment;
- the chat runs several tool calls from one turn at the same time;
- embedding batches and WEF report downloads are sent concurrently.

Report search always embeds all query variants in one request.

## Advanced RAG
1. **Query translation**: the LLM writes several reformulations plus one broader *step-back* question.
2. All variants are embedded in one request; each searches Chroma; results are merged with
   **Reciprocal Rank Fusion**.
3. The top passages are passed to the LLM with numbered citations.

## Tools (function calling)
`search_wef_reports`, `search_collected_jobs`, `live_job_search`, `skill_gap_analysis`. The loop in
`chatbot.py` uses `llm.bind_tools()` directly, so it works across LangChain versions and is easy to follow.

## Structure
```
src/career_bot/
├── main.py                 # Streamlit entry point: assessment panel, tabs, sidebar
└── modules/
    ├── config.py           # Settings (env + Settings tab), model lists, detail levels
    ├── llm.py              # ChatOpenAI → OpenRouter (max tokens, reasoning, usage callback)
    ├── usage.py            # token/cost tracking
    ├── parallel.py         # run_parallel / TaskGroup helpers
    ├── prompts.py          # loads /prompts/*.md
    ├── models.py           # CandidateProfile, preferences, pure helpers
    ├── cv_parser.py        # PDF/DOCX/TXT → text → structured profile (LLM)
    ├── market_data.py      # LinkedIn / StepStone scraping, Arbeitsagentur API
    ├── knowledge_base.py   # Chroma stores + OpenRouter embeddings client
    ├── rag.py              # query translation, RRF fusion
    ├── matching.py         # profile ↔ posting embedding similarity
    ├── analysis.py         # job market step, projection, development plan
    ├── tools.py, chatbot.py# chatbot tools and tool-calling loop
    ├── session_io.py       # session JSON / PDF save and restore
    ├── state.py            # session-state defaults
    └── ui/                 # one module per UI area (tabs, assessment panel, chat, settings, sidebar)
prompts/                    # all prompt templates (Markdown)
scripts/                    # ingest_wef.py, fetch_jobs.py
tests/                      # pytest, no network or API key needed
```

## Notes
- Scraping LinkedIn and StepStone is fragile (HTML changes, rate limits) and subject to their terms of use;
  each source fails independently and the app reports which one. The Arbeitsagentur source is a public API.
- Each embedding model has its own Chroma collection. Changing the chunk size requires deleting `data/chroma`
  and rebuilding.
- The first assessment with WEF enabled downloads and embeds the report, which takes a few minutes.
- LinkedIn postings have no description, so their match scores rely mostly on the job title.
