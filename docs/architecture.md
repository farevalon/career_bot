# Architecture

## Overview

```mermaid
flowchart LR
    CV[CV upload] --> P[cv_parser<br/>structured profile]
    P --> A[analysis.run_job_market_step]
    subgraph Sources
        J[market_data<br/>LinkedIn · StepStone · Arbeitsagentur]
        W[(Chroma<br/>WEF chunks)]
    end
    A --> J
    A --> R[rag.retrieve]
    R --> W
    J --> I[(Chroma<br/>job postings)]
    A --> S[strategic projection] --> D[development plan]
    U[Career chat] --> C[chatbot.chat<br/>tool-calling loop]
    C --> T[tools: search_wef_reports · search_collected_jobs<br/>search_job_descriptions · live_job_search · skill_gap_analysis]
    T --> R
    R --> X[rerank<br/>cross-encoder]
    R --> JD[(Chroma<br/>~100 job descriptions)]
    T --> J
    R --> I
```

All LLM and embedding calls go through OpenRouter (`llm.get_llm`, `knowledge_base.get_embeddings`), so every call
is recorded by `core/usage.py`.

## RAG pipeline

1. **Ingest** (`knowledge_base.ingest_wef_reports`): download the PDF, extract text per page (page number and URL
   kept as metadata), split with `split_text` into 1200-character chunks with 150 overlap, preferring paragraph
   and sentence boundaries, and upsert into Chroma with stable ids (`<report>-<n>`).
2. **Query translation** (`rag.translate_query`): the LLM writes 3 alternative queries, one of them a broader
   *step-back* question; the original question is kept first.
3. **Structured retrieval** (`rag.retrieve`): all variants are embedded in one request; each runs a similarity
   search, optionally restricted by a metadata filter (`where={"source": "StepStone"}`).
4. **Hybrid search** (`rag.BM25`, `rag.keyword_index`, on by default): each variant also runs a BM25 keyword
   search over all chunks of the collection (same metadata filter). BM25 scores term frequency, term rarity (IDF)
   and chunk length, so exact terms such as "MLOps" or "SAP" are found even when embeddings rank them low. The
   index is built once per collection size (984 WEF chunks: under 1 s; queries take milliseconds).
5. **Fusion** (`rag.reciprocal_rank_fusion`): all vector and keyword result lists are merged by RRF (k = 60),
   rewarding passages found by several variants or by both search types.
6. **Reranking** (`rerank.rerank`, on by default): the fused pool of `rag_candidates` (20) passages goes to a
   cross-encoder through OpenRouter's `/rerank` endpoint (default `cohere/rerank-5-fast`), which reads question and
   passage together. If the call fails, the fused order is kept.
7. **Diversity cap** (`rag.limit_per_doc`): at most `max_chunks_per_doc` (2) chunks of one job description, then
   the top `rag_top_n` passages.
8. **Generation**: `rag.format_docs` numbers passages as `[n] (source, p. X)` for reports and
   `[n] (title, employer, source)` for postings; prompts require citations.

A third collection holds about 100 full job descriptions for Senior Data Scientist, Lead Data Scientist and Senior
Research Scientist (`data/job_descriptions.py`, `knowledge_base.index_job_descriptions`): 900-character chunks with
a contextual header line and position metadata, searched by the `search_job_descriptions` tool. Details and the
evaluation set: [Job-description RAG and evaluation](evaluation.md).

## Languages

`Settings.language` sets the language of the assessments and chat answers (`{language}` in the prompts). If the
user writes in another language, the chat answers in theirs. The knowledge base is English, so
`prompts/query_translation.md` always writes search queries in English: a question in German or Spanish is
translated into English search queries before retrieval (cross-lingual retrieval). UI labels are English.

## Tool calling

`chatbot.chat` binds the tools from `tools.build_tools` with `llm.bind_tools`, then loops (max 5 steps):

1. invoke the model with the system prompt, the last 10 messages and the question;
2. no `tool_calls` → that text is the answer;
3. otherwise run every requested tool (in parallel when enabled), append a `ToolMessage` per call and repeat.

Unknown tools and tool exceptions become text the model can react to (`chatbot._run_tool`). Tools are built per
request so they can read the current profile and settings. Their docstrings and type hints form the JSON schema
the model sees.

## Assessment pipeline

The three steps are sequential because each prompt uses the previous output. Inside the job market step,
`parallel.TaskGroup` starts each task as soon as its inputs exist:

```text
job postings ──┬─> profile match (embeddings) ──────────┐
               ├─> index postings for the chat ─────────┤
WEF passages ──┴─> LLM job market assessment ───────────┴─> result
```

Side-task failures come back as messages, not exceptions. With parallelism off, the same tasks run in order.

## Security measures

| Risk | Measure | Where |
|---|---|---|
| Prompt injection via CV, postings or report text | Prompts treat them as data and ignore instructions in them | `prompts/chat_system.md`, `prompts/cv_extraction.md` |
| Off-topic use, leaking the system prompt | Scope and non-disclosure rules | `prompts/chat_system.md` |
| Personal data | Name and contact details not repeated unless asked; sessions saved to gitignored `sessions/`; API key never saved | `chat_system.md`, `session_io.SAVED_SETTINGS`, `.gitignore` |
| Discriminatory or misleading advice | No advice based on protected characteristics or misrepresentation; legal / visa questions referred to professionals | `prompts/chat_system.md` |
| Oversized or malicious input | Question ≤ 1000 chars, CV ≤ 5 MB and 15k chars, tool arguments ≤ 200 chars, supported file types only | `chatbot.validate_question`, `cv_parser`, `tools.MAX_TOOL_INPUT` |
| Runaway tool loops | At most 5 model steps per question | `chatbot.chat` |
| Secrets in git | `.env` ignored; pre-commit `detect-private-key` | `.gitignore`, `.pre-commit-config.yaml` |

## Error handling

Every external call can fail without crashing the app: each job source fails into an `errors` dict, WEF retrieval
returns an error message, the assessment reports the step that stopped, chat errors are shown as the answer, and
cost tracking never breaks a request.
