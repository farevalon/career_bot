# Career Consultant Bot

Career advice grounded in **World Economic Forum** reports and **live job-market data** (LinkedIn, StepStone,
Bundesagentur für Arbeit Jobbörse). Sprint 2 project: LangChain, advanced RAG with query translation,
tool calling, a vector database (Chroma) and a Streamlit UI. LLM and embeddings run through OpenRouter.

## Structure
```
career-bot/
├── src/career_bot/
│   ├── __init__.py
│   ├── main.py              # Streamlit entry point (tabs)
│   └── modules/
│       ├── config.py        # Settings (env + Settings tab)
│       ├── llm.py           # ChatOpenAI → OpenRouter
│       ├── prompts.py       # loads /prompts/*.md
│       ├── models.py        # CandidateProfile, preferences, pure helpers
│       ├── cv_parser.py     # PDF/DOCX/TXT → text → structured profile (LLM)
│       ├── market_data.py   # LinkedIn / StepStone scraping, Arbeitsagentur API
│       ├── knowledge_base.py# Chroma: WEF report chunks (own splitter) + job postings
│       ├── rag.py           # multi-query + step-back translation, RRF fusion
│       ├── analysis.py      # assessment, future projection, development plan
│       ├── tools.py         # tools for the chatbot
│       ├── chatbot.py       # tool-calling loop
│       ├── state.py         # session state
│       └── ui.py            # one function per tab
├── prompts/                 # all prompt templates (Markdown)
├── scripts/                 # ingest_wef.py, fetch_jobs.py
├── pyproject.toml           # project metadata + dependencies (managed by uv)
├── uv.lock                  # created by uv add / uv sync
└── tests/                   # pytest, no network or API key needed
```

## Setup (uv)
Requires [uv](https://docs.astral.sh/uv/) and Python 3.10+.

```bash
# 1. Install dependencies (writes them to pyproject.toml, creates uv.lock and .venv)
uv add streamlit langchain-core langchain-openai langchain-chroma pypdf python-docx requests beautifulsoup4 pandas python-dotenv
uv add --dev pytest

# 2. Configure
cp .env.example .env            # add your OPENROUTER_API_KEY

# 3. Optional: pre-build the WEF vector store (otherwise built on the first assessment)
uv run python scripts/ingest_wef.py

# 4. Run
uv run streamlit run src/career_bot/main.py

# 5. Test (no network or API key needed)
uv run pytest
```

After the first `uv add`, collaborators only need `uv sync` to recreate the same environment from `uv.lock`.
Once dependencies live in `pyproject.toml`, `requirements.txt` is redundant and can be deleted.

Smoke-test the job sources from your machine:
```bash
uv run python scripts/fetch_jobs.py "data scientist" "Berlin"
```

<details><summary>Without uv (pip)</summary>

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/career_bot/main.py
pytest
```
</details>

## Tabs
| Tab | What it does |
|---|---|
| User information | Upload CV → **Extract profile from CV** (experience, skills, industries come from the CV). Only target role, location and goal are entered manually. |
| Industry analysis | **Generate assessment**: 1) retrieves postings from the job sources and WEF passages via RAG, 2) one LLM call assesses them. Shows metrics, top titles, postings and cited passages. |
| Strategic development | **Generate future projection**: future demand, emerging positions, development areas and strategic paths from the profile + assessment. |
| Personal development | **Generate development plan** for 3 months, 6 months and 1–2 years, tailored to seniority (years of experience). Downloadable. |
| Career chat | Domain chatbot: advanced RAG over WEF + collected postings, with tool calling. |
| Settings | API key, models, temperature, sources, retrieval options, WEF knowledge base, session reset. |

## Advanced RAG
1. **Query translation**: the LLM writes several reformulations plus one broader *step-back* question.
2. Each query searches Chroma; results are merged with **Reciprocal Rank Fusion**.
3. The top passages are passed to the LLM with numbered citations.

## Tools (function calling)
`search_wef_reports`, `search_collected_jobs`, `live_job_search`, `skill_gap_analysis`. The loop in
`chatbot.py` uses `llm.bind_tools()` directly, so it works across LangChain versions and is easy to follow
(the same pattern grows into Sprint 3 agents).

## Notes
- Scraping LinkedIn and StepStone is fragile (HTML changes, rate limits) and subject to their terms of use;
  each source fails independently and the app reports which one. The Arbeitsagentur source is a public API.
- Changing the embedding model or the chunk size requires deleting `data/chroma` and rebuilding.
- First assessment with WEF enabled downloads and embeds the report, which takes a few minutes.