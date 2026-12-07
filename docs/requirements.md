# Requirements map

Where each project requirement, evaluation criterion and optional task is implemented. Paths are relative to
`src/career_bot/` unless they start with another folder.

## Core requirements

| Requirement | Implementation |
|---|---|
| Knowledge base for the domain | WEF Future of Jobs Report 2025 (`config.WEF_REPORT_URLS`, `knowledge_base.ingest_wef_reports`) and collected job postings (`knowledge_base.index_postings`) |
| Document retrieval with embeddings | `knowledge_base.OpenRouterEmbeddings`, Chroma via `knowledge_base.get_store` |
| Chunking strategy | `knowledge_base.split_text`: 1200 chars, 150 overlap, paragraph / sentence boundaries |
| Similarity search | `rag.retrieve` → `similarity_search_by_vector`, plus BM25 keyword search when hybrid search is on |
| Query translation | `rag.translate_query` (multi-query + step-back), `prompts/query_translation.md` |
| Structured retrieval | Metadata filter in `rag.retrieve(where=...)`, used by `tools.search_collected_jobs(source=...)` |
| ≥ 3 tool calls | `tools.py`: `search_wef_reports`, `search_collected_jobs`, `live_job_search`, `skill_gap_analysis` |
| Domain prompts | `prompts/*.md` |
| Domain security measures | [Architecture → Security measures](architecture.md#security-measures) |
| LangChain + OpenRouter | `llm.get_llm` (`ChatOpenAI`, `base_url=https://openrouter.ai/api/v1`) |
| Error handling | [Architecture → Error handling](architecture.md#error-handling) |
| Input validation | `chatbot.validate_question`, `ui/chat.py` (`max_chars`), `cv_parser.extract_text` (type, size, empty), `tools.MAX_TOOL_INPUT` |
| Streamlit UI | `main.py`, `ui/` |
| Context and sources | "WEF passages used" expander and posting links (`ui/tabs.py`), `[n]` citations (`rag.format_docs`) |
| Tool call results | "Tools used" expander per answer (`ui/chat.py`) |
| Progress indicators | `st.status` per step (`ui/assessment.py`), spinners for CV, chat, knowledge base, matching |

## Evaluation criteria

| Criterion | Evidence |
|---|---|
| RAG principles | [Architecture → RAG pipeline](architecture.md#rag-pipeline) |
| Tool calling explained | [Architecture → Tool calling](architecture.md#tool-calling) |
| Code organisation | One responsibility per module, UI separate (`ui/`), prompts as files, settings in one dataclass, 80+ tests |
| Error scenarios and edge cases | [Architecture → Error handling](architecture.md#error-handling), tests in `tests/` |
| Front-end library | Streamlit: tabs, status, chat, pills, ECharts radar charts, data editor columns |
| Works as intended | `tests/test_main.py` drives the real app headlessly (chat with a tool call, assessment, reset) |
| Relevant knowledge base | WEF report + live postings from three German / international job boards |
| Security | See above |
| Problems and improvements | [Known limitations](#known-limitations) and [Improvements](#improvements) below |

## Optional tasks

Status: ✅ done · ◐ partly done · ✗ not done.

| Level | Task | Status | Implementation |
|---|---|---|---|
| Easy | Conversation history and export | ✅ | `st.session_state.chat_history`; export as JSON + PDF (`session_io.snapshot`, `to_pdf`) |
| Easy | Visualisation of the RAG process | ◐ | Step-by-step status, retrieved passages with page numbers; query variants and fusion scores are not shown |
| Easy | Source citations in responses | ✅ | `rag.format_docs` numbering, citation rules in prompts |
| Easy | Interactive help / guide | ◐ | Example question, tooltips, clickable follow-up questions (`chatbot.split_follow_ups`) |
| Medium | Multi-model support | ✅ | `config.MODEL_OPTIONS` (OpenAI, Anthropic) via OpenRouter, chosen in Settings |
| Medium | Real-time data updates to the knowledge base | ✅ | Postings indexed after each assessment and every `live_job_search` call |
| Medium | Prompt-injection protection | ✅ | Safety rules in `prompts/chat_system.md` and `cv_extraction.md`; bounded inputs |
| Medium | Authentication and personalisation | ◐ | Personalised by the CV profile; no login |
| Medium | Token usage and costs | ✅ | `usage.py`, sidebar, Settings → Usage and cost, CSV export |
| Medium | Visualisation of tool call results | ◐ | Tool outputs shown per answer; radar charts and bar chart for assessment data, not for chat tools |
| Medium | Conversation export (PDF, CSV, JSON) | ◐ | PDF and JSON; CSV for the usage log only |
| Medium | Remote MCP server tools | ✗ | |
| Medium | Rate limiting and API key management | ◐ | Key in `.env`, never saved; no rate limiting |
| Medium | Logging and monitoring | ◐ | Per-call usage log with tokens and cost; Python `logging` for source failures |
| Hard | Hybrid search | ✅ | `rag.BM25` keyword ranking + vector search per query variant, fused by `rag.reciprocal_rank_fusion`; `rag.keyword_index` caches the index per collection; Settings → Retrieval toggle (`Settings.rag_hybrid`) |
| Hard | A/B testing of RAG strategies | ✗ | Query translation can be toggled, but results are not compared |
| Hard | Automated knowledge base updates | ◐ | WEF store auto-built when empty; no scheduled refresh |
| Hard | Multi-language support | ✅ | `Settings.language` (`config.LANGUAGES`, or type any) → `{language}` in the assessment and chat prompts; the chat follows the user's language; search queries are always written in English (`prompts/query_translation.md`), so questions in any language find English report passages. UI labels stay English |
| Hard | Advanced analytics dashboard | ◐ | Usage per feature and per call; no trends over time |
| Hard | Tools as MCP servers | ✗ | |
| Hard | RAG evaluation (RAGAs or other) | ✗ | |

## Known limitations

- LinkedIn and StepStone are scraped HTML: fragile and subject to their terms of use. LinkedIn results have no
  description, so their match scores rely mostly on the title.
- One report, text-only extraction: charts and tables in the WEF PDF are lost.
- Query translation adds an LLM call to every search (latency and cost).
- `compute_skill_gap` matches skills by exact name, not by meaning.
- Guardrails are prompt-based; there is no moderation model.
- No login; the job-postings collection is shared; sessions with CV data are stored unencrypted.
- The chat keeps the last 10 messages, without previous tool outputs.
- Retrieval and answer quality are not measured.

## Improvements

- A cross-encoder re-ranker on top of hybrid search.
- RAG evaluation with RAGAs or DeepEval on a fixed question set.
- Table-aware PDF parsing; more sources (other WEF reports, OECD, labour statistics APIs).
- Embedding-based skill matching; streaming answers; cached query translations.
- A moderation model, per-session rate limits, per-user collections and encrypted sessions.
