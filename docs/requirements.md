# Requirements map

Every part of the project brief (task description, task requirements, optional tasks, evaluation criteria) and
where it is implemented. Code paths are relative to `src/career_bot/` unless they start with another folder;
symbols are named (`module.function`) so the map stays valid when lines move. Each module lives in one folder:

| Folder | Modules |
|---|---|
| `core/` | `config`, `llm`, `prompts`, `usage`, `parallel` |
| `data/` | `models`, `cv_parser`, `market_data`, `session_io` |
| `retrieval/` | `knowledge_base`, `rag` |
| `assessment/` | `analysis`, `matching` |
| `chat/` | `chatbot`, `tools` |
| `ui/` | `assessment`, `chat`, `common`, `match_view`, `settings`, `sidebar`, `state`, `tabs` |

So `rag.retrieve` is `retrieve` in `retrieval/rag.py`. The [API reference](reference/chat.md)
links each symbol to its source.

Status: ✅ done · ◐ partly done · ✗ not done.

## 1. Task description

| The brief asks for | Status | Implementation |
|---|---|---|
| Specialised chatbot with advanced RAG and tool calling, valuable in a real-world context | ✅ | Career Consultant Bot (the brief's first example use case): `chatbot.chat`, `rag.retrieve`, `tools.build_tools` |
| LangChain | ✅ | `langchain-core` / `langchain-openai` / `langchain-chroma` (`pyproject.toml`): prompts, `bind_tools`, `@tool`, Chroma |
| Streamlit or Next.js | ✅ | Streamlit: `main.py`, `ui/` |
| Advanced RAG with **query translation** | ✅ | `rag.translate_query` (multi-query + step-back), `prompts/query_translation.md` |
| Advanced RAG with **structured retrieval** | ✅ | Metadata filters `rag.retrieve(where=...)` → `tools.search_collected_jobs(source=...)`; the structured profile (`models.CandidateProfile`, extracted with `with_structured_output`) shapes the search queries (`models.search_keywords`, `analysis._wef_passages`) |
| Tool calling for practical tasks | ✅ | Five tools in `chat/tools.py` (see 2.2) |
| Focus on a specific domain | ✅ | Careers: WEF Future of Jobs Report 2025 + German / international job boards |
| Detailed, context-aware responses | ✅ | The chat receives the candidate profile, the job market assessment and the last 10 messages (`chatbot.chat`, `chatbot.MAX_HISTORY`); assessments have a Concise / Detailed level (`config.DETAIL_LEVELS`) and build on each other |
| VS Code as the editor | ✅ | Recommended extensions in `.vscode/extensions.json` (Python, Ruff, TOML, YAML, Markdown) |

## 2. Task requirements (core)

### 2.1 RAG implementation

| Requirement | Status | Implementation |
|---|---|---|
| Knowledge base relevant to the domain | ✅ | WEF report (`config.WEF_REPORT_URLS`, `knowledge_base.ingest_wef_reports`); job postings (`knowledge_base.index_postings`); about 100 full job descriptions for Senior Data Scientist, Lead Data Scientist and Senior Research Scientist (`job_descriptions.collect`, `knowledge_base.index_job_descriptions`), see [evaluation](evaluation.md) |
| Standard document retrieval with embeddings | ✅ | `knowledge_base.OpenRouterEmbeddings`, Chroma stores via `knowledge_base.get_store` (one collection per embedding model: `knowledge_base.collection_name`) |
| Chunking strategy | ✅ | `knowledge_base.split_text`: 1200 characters, 150 overlap, cut at paragraph / sentence boundaries; page and source kept as metadata. Job descriptions: 900 / 120 with a contextual header line and position, employer and URL metadata (`knowledge_base.job_description_chunks`) |
| Similarity search | ✅ | `rag.retrieve` → `similarity_search_by_vector` (plus BM25 when hybrid search is on), then cross-encoder reranking (`rerank.rerank`) and a per-posting diversity cap (`rag.limit_per_doc`) |

### 2.2 Tool calling

| Requirement | Status | Implementation |
|---|---|---|
| At least 3 different tools | ✅ (5) | `tools.search_wef_reports`, `tools.search_collected_jobs`, `tools.search_job_descriptions`, `tools.live_job_search`, `tools.skill_gap_analysis` |
| Relevant to the domain | ✅ | Report search, posting search, live job-board API / scraping, skill-gap analysis against the CV |
| Examples: data analysis, calculations, API integrations | ✅ | Calculation (skill coverage), API integration (Arbeitsagentur REST API, LinkedIn, StepStone), retrieval |
| Tool-calling loop | ✅ | `chatbot.chat` (`llm.bind_tools`, max 5 steps), errors as text in `chatbot._run_tool` |

### 2.3 Domain specialisation

| Requirement | Status | Implementation |
|---|---|---|
| Specific domain or use case | ✅ | Career consulting |
| Focused knowledge base | ✅ | WEF Future of Jobs Report 2025 + postings for the candidate's target role and location |
| Domain-specific prompts and responses | ✅ | `prompts/cv_extraction.md`, `industry_assessment.md`, `strategic_projection.md`, `development_plan.md`, `chat_system.md` |
| Domain security measures | ✅ | Safety rules in `prompts/chat_system.md` (scope, prompt injection, personal data, protected characteristics, legal / visa referral); CV prompt ignores instructions in the CV; sessions with CV data gitignored. See [Architecture → Security measures](architecture.md#security-measures) |

### 2.4 Technical implementation

| Requirement | Status | Implementation |
|---|---|---|
| LangChain with OpenRouter (OpenAI-compatible SDK) | ✅ | `llm.get_llm`: `ChatOpenAI(base_url=config.Settings.base_url)` = `https://openrouter.ai/api/v1`; embeddings via the OpenAI SDK on the same endpoint |
| Proper error handling | ✅ | Per-source failures (`market_data.fetch_job_market`), WEF retrieval errors as messages (`analysis._wef_passages`), side tasks (`analysis._safe`), failed step reported (`ui/assessment.py`), missing key (`llm.get_llm`, `ui/common.llm_or_warn`). See [Architecture → Error handling](architecture.md#error-handling) |
| User input validation | ✅ | `chatbot.validate_question` (empty, ≤ 1000 chars) + `max_chars` in `ui/chat.py`; `cv_parser.extract_text` (type, ≤ 5 MB, empty / scanned); `tools.MAX_TOOL_INPUT` for model-generated arguments |

### 2.5 User interface

| Requirement | Status | Implementation |
|---|---|---|
| Intuitive interface (Streamlit) | ✅ | Tabs in workflow order (`main.TABS`), one "Generate assessment" button enabled once the profile exists (`ui/assessment.py`) |
| Relevant context and sources | ✅ | "WEF passages used" expander and posting links (`ui/tabs.py`), `[n]` citations with page numbers (`rag.format_docs`) |
| Tool call results | ✅ | "Tools used" expander with arguments and output under each answer (`ui/chat.py`) |
| Progress indicators | ✅ | `st.status` with per-step messages (`ui/assessment.py`); spinners for CV extraction (`ui/tabs.py`), chat (`ui/chat.py`), knowledge base build (`ui/settings.py`), matching (`ui/match_view.py`) |

## 3. Optional tasks

**Bonus target: 2 medium + 1 hard.** Reached: **4 medium ✅ and 4 hard ✅**.

### 3.1 Easy

| Task | Status | Implementation |
|---|---|---|
| Conversation history and export | ✅ | `st.session_state.chat_history`; export as JSON + PDF (`session_io.snapshot`, `session_io.to_pdf`, "Save session" in `ui/sidebar.py`) |
| Visualisation of the RAG process | ◐ | Step-by-step status, retrieved passages with page numbers; query variants and fusion scores are not shown |
| Source citations in responses | ✅ | `rag.format_docs` numbering, citation rules in the prompts |
| Interactive help / chatbot guide | ◐ | Example question, tooltips, clickable follow-up questions (`chatbot.split_follow_ups`, `ui/chat.py`) |

### 3.2 Medium

| Task | Status | Implementation |
|---|---|---|
| Multi-model support (OpenAI, Anthropic, …) | ✅ | `config.MODEL_OPTIONS` via OpenRouter, chosen in Settings → Model |
| Real-time data updates to the knowledge base | ✅ | Postings indexed after each assessment (`analysis.run_job_market_step`) and on every `tools.live_job_search` call |
| Protection against prompt injection | ✅ | Safety rules in `prompts/chat_system.md` and `prompts/cv_extraction.md`; bounded inputs |
| Token usage and costs | ✅ | `usage.record_usage`, `usage.UsageCallbackHandler`; sidebar; Settings → Usage and cost with per-call log and CSV |
| User authentication and personalisation | ◐ | Personalised by the CV profile; no login |
| Visualisation of tool call results | ◐ | Tool outputs shown as text per answer; charts exist for assessment data, not for chat tools |
| Conversation export (PDF, CSV, JSON) | ◐ | PDF and JSON; CSV only for the usage log |
| Tools from a public remote MCP server | ✗ | |
| Rate limiting and API key management | ◐ | Key in `.env`, never saved in sessions; no rate limiting |
| Logging and monitoring | ◐ | Per-call usage log with tokens and cost; Python `logging` for source failures |

### 3.3 Hard

| Task | Status | Implementation |
|---|---|---|
| Hybrid search | ✅ | `rag.BM25` keyword ranking + vector search per query variant, fused by `rag.reciprocal_rank_fusion`; `rag.keyword_index` caches the index per collection size; Settings → Retrieval toggle (`Settings.rag_hybrid`) |
| Multi-language support | ✅ | `Settings.language` (`config.LANGUAGES`, or type any) → `{language}` in the assessment and chat prompts; the chat follows the user's language; search queries always in English (`prompts/query_translation.md`), so questions in any language find English passages. UI labels stay English |
| Automated knowledge base updates | ◐ | WEF store built automatically when empty (`analysis._wef_passages`); no scheduled refresh |
| Advanced analytics dashboard | ◐ | Usage per feature and per call; no trends over time |
| A/B testing of RAG strategies | ✅ | `scripts/evaluate_rag.py retrieval`: vector vs hybrid vs hybrid + rerank on the 20 evaluation cases, same candidate pool, precision@k, hit@k, MRR and nDCG (`runner.compare_retrieval`, `metrics`) |
| Tools as MCP servers | ✗ | |
| RAG evaluation (RAGAs or other) | ✅ | Own framework: 20 synthetic fit questions (`evals/fit_queries.json`), LLM-as-judge with a human-centred rubric (`evaluation.judge`, `prompts/judge_fit_answer.md`), blind human review sheet and judge–human agreement (weighted kappa). See [evaluation](evaluation.md) |

## 4. Evaluation criteria

### 4.1 Understanding core concepts

| Criterion | Where to show it |
|---|---|
| How RAG works | [Architecture → RAG pipeline](architecture.md#rag-pipeline): ingest → chunk → embed → translate query → hybrid search → fuse → cite |
| Tool calling implementation | [Architecture → Tool calling](architecture.md#tool-calling); `chat/tools.py` (schemas from type hints and docstrings), `chatbot.chat` (loop) |
| Code organisation | Modules grouped by concern in `src/career_bot/` (`core/`, `data/`, `retrieval/`, `assessment/`, `chat/`, `ui/`), one responsibility per module, prompts in `prompts/`, settings in `config.Settings`, 90+ tests, pre-commit + CI ([Development](development.md)) |
| Error scenarios and edge cases | [Architecture → Error handling](architecture.md#error-handling); failure-path tests in `tests/test_main.py`, `test_tools.py`, `test_pipeline_functions.py` |

### 4.2 Technical implementation

| Criterion | Where to show it |
|---|---|
| Front-end library | Streamlit: tabs, `st.status`, chat messages, pills, ECharts radar charts (`ui/match_view.py`), data frames with progress and link columns |
| Works as intended; chat answers | Run `uv run streamlit run main.py`; `tests/test_main.py` drives the real app headlessly (chat with a tool call, assessment, errors, reset) |
| Relevant knowledge base | WEF Future of Jobs Report 2025 (984 chunks) + live postings |
| Security considerations | Section 2.3 and [Architecture → Security measures](architecture.md#security-measures) |

### 4.3 Reflection and improvement

| Criterion | Where to show it |
|---|---|
| Potential problems | [Known limitations](#known-limitations) below |
| Suggestions for improvement | [Improvements](#improvements) below |

### 4.4 Bonus points

| Criterion | Status |
|---|---|
| At least 2 medium and 1 hard optional task | ✅ Medium: multi-model, real-time knowledge-base updates, prompt-injection protection, token usage and costs. Hard: hybrid search, multi-language support, A/B testing of RAG strategies, RAG evaluation |

## Known limitations

- LinkedIn and StepStone are scraped HTML: fragile and subject to their terms of use. LinkedIn results have no
  description, so their match scores rely mostly on the title.
- One report, text-only extraction: charts and tables in the WEF PDF are lost.
- Query translation adds an LLM call to every search (latency and cost).
- `compute_skill_gap` matches skills by exact name, not by meaning.
- Guardrails are prompt-based; there is no moderation model.
- No login; the job-postings collection is shared; sessions with CV data are stored unencrypted.
- The chat keeps the last 10 messages, without previous tool outputs.
- Evaluation labels are weak: retrieval relevance comes from the posting's position, and the reference answers are
  one expert view; the LLM judge needs calibration against human ratings.
- The job-description corpus is a snapshot of one German job board; lead roles are scarce (14 of 100).

## Improvements

- Human relevance labels for retrieved passages; pairwise answer comparisons; RAGAs or DeepEval on the same cases.
- Scheduled corpus refresh and more job boards for the job-description corpus.
- Table-aware PDF parsing; more sources (other WEF reports, OECD, labour statistics APIs).
- Embedding-based skill matching; streaming answers; cached query translations.
- A moderation model, per-session rate limits, per-user collections and encrypted sessions.
