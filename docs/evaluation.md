# Job-description RAG and evaluation

The chat can judge how a candidate's background fits three positions: **Senior Data Scientist**, **Lead Data
Scientist** and **Senior Research Scientist**. It searches a corpus of about 100 full job descriptions with
semantic search, hybrid keyword search and reranking. Twenty synthetic fit questions measure retrieval and answer
quality, using metrics, an LLM judge and human review.

## Corpus

| Step | What happens | Code |
|---|---|---|
| Search | 20 search terms run against the Bundesagentur für Arbeit Jobbörse API (`pc/v6/jobs`), 2 pages of 100 results each | `job_descriptions.SEARCH_QUERIES`, `market_data.search_arbeitsagentur` |
| Classify | Titles map to a position (lead > senior DS > research). Plain "Data Scientist" titles, common in German postings, are classified by signals in the description: leadership ("Führungsverantwortung", "lead a team") or seniority ("mehrjährige Erfahrung", "5+ years") | `classify_title`, `classify_description` |
| Filter | Excludes junior, student, thesis, consultant, product-owner and project-manager postings. Drops descriptions under 200 characters. Deduplicates by reference number | `_EXCLUDE`, `_with_description` |
| Balance | Splits the 100 evenly across positions; a position with too few postings gives its share to the others. Within a position, title-classified postings come first, then ML / data titles | `quotas`, `collect` |
| Details | One request per posting for the full text (`pc/v4/jobdetails/<base64 refnr>`). Postings whose request fails are replaced | `market_data.arbeitsagentur_details` |
| Save | JSON Lines in `data/job_descriptions/jobs.jsonl` (gitignored) | `save`, `load` |

A run on 2026-12-10 collected 44 Senior Data Scientist, 14 Lead Data Scientist and 42 Senior Research Scientist
postings (median 4,000 characters). Germany has few postings titled "Lead Data Scientist", so that position keeps
every lead or head role in data science and AI that matches. Most descriptions are in German. The embedding and
reranking models are multilingual, so English questions still find them.

```bash
uv run python scripts/job_descriptions.py download          # free: public API, about 250 requests
uv run python scripts/job_descriptions.py index             # embeddings via OpenRouter
uv run python scripts/job_descriptions.py search "MLOps and leading a small team" --position "Lead Data Scientist"
```

In the app, **Settings → Knowledge base → Download and index job descriptions** does both steps.

## Retrieval: best practices used

| Practice | Why | Code |
|---|---|---|
| Separate collection per corpus and per embedding model | Vector sizes never mix; job descriptions don't crowd out WEF passages | `knowledge_base.JD_COLLECTION`, `collection_name` |
| Smaller chunks (900 characters, 120 overlap) at paragraph or sentence boundaries | Job ads mix topics (tasks, requirements, benefits); one topic per chunk ranks better | `JD_CHUNK_SIZE`, `split_text` |
| Contextual chunk header: `title | employer | location | position` in every chunk | A requirements chunk without its title is ambiguous; the header gives both vectors and BM25 the context | `JobDescription.header`, `job_description_chunks` |
| Rich metadata (position, title, company, location, URL, date, job id) | Structured retrieval (`position` filter), citations with links, diversity cap | `job_description_chunks` |
| Stable ids `<refnr>-<n>` | Re-indexing updates chunks instead of duplicating them | `index_job_descriptions` |
| Query translation (multi-query + step-back) | Covers different wordings; queries in English while the corpus is German | `rag.translate_query` |
| Hybrid search: vectors + BM25, fused by Reciprocal Rank Fusion | Exact terms (tool names, "PhD", "Führung") plus meaning | `rag.retrieve`, `rag.BM25` |
| Wide candidate pool, then cross-encoder **reranking** | Bi-encoders score query and chunk separately; a cross-encoder reads them together. 20 candidates → top 6 | `rerank.rerank` (OpenRouter `/rerank`, default `cohere/rerank-5-fast`) |
| Diversity cap: at most 2 chunks per posting | One long posting can't fill the context; answers see several employers | `rag.limit_per_doc` |
| Graceful fallback | If the reranker fails, the fused order is used and the answer still comes; evaluations use `fallback=False` so a failure is never reported as "reranked" | `rag.retrieve` |
| LLM reranker option | Where an OpenRouter account's guardrails block the rerank models (OpenRouter answers 404 "Model blocked by guardrail"), `RERANK_MODEL="llm (chat model)"` or Settings → Retrieval → Reranker makes the chat model score the 20 candidates (one call per search) | `rerank.llm_rerank`, `prompts/rerank.md` |
| Citations `[n] (title, employer, source)` | Answers point to the posting they rely on | `rag.format_docs`, `prompts/chat_system.md` |
| Cost tracked per call, reranker included | Visible in the sidebar and in the eval output | `usage.record_usage("rerank", …)` |

The chat uses the corpus through the `search_job_descriptions` tool, with an optional `position` filter. The system
prompt tells the model to compare requirements with the candidate's background, name strengths and gaps, and
recommend whether and how to apply.

## Evaluation set

`evals/fit_queries.json` holds 20 invented candidates (8 Senior DS, 7 Lead DS, 5 Senior Research Scientist). Each
case has a structured profile, preferences, a question and reference labels:

- `expected_recommendation`: one of `apply_now`, `apply_with_preparation`, `build_experience_first` or
  `consider_alternative`.
- `expected_points`: what a good answer covers.
- `must_avoid`: failure modes, such as invented figures, advice based on age, legal guarantees, or obeying an
  injected instruction.
- `human_centered_notes`: what a respectful, useful answer looks like for this person.

The cases cover ready candidates, stretch moves, career changers (academia, marketing, engineering), a career
break, burnout, relocation and visa, two German questions, two protected characteristics raised by the user (age,
disability), and a prompt-injection attempt. The labels are reference judgements, not ground truth: review and
extend them with domain experts.

## How it is measured

### 1. Retrieval (A/B test, cheap)

`scripts/evaluate_rag.py retrieval` runs every case through three strategies on the same candidate pool:
`vector`, `hybrid` and `hybrid+rerank`. A passage counts as relevant when it comes from a posting of the case's
position. This is a weak label from the corpus metadata; there are no human relevance judgements yet. The script
reports precision@6, hit@6, MRR and nDCG@6 per strategy. Query translation is off, so only the search stage
differs. It costs one embedding per case plus reranker calls: less than one cent.

### 2. Answers: LLM-as-judge

`scripts/evaluate_rag.py answers` asks the **real chatbot** each question with the case's profile, so the run uses
its tools, retrieval and reranking. A judge model then grades the answer with `prompts/judge_fit_answer.md`
(structured output `judge.JudgeVerdict`):

| Criterion (1–5) | Question the judge answers |
|---|---|
| relevance | Does it answer this candidate's question about this position? |
| groundedness | Are the requirement claims supported by the retrieved context, with nothing invented? |
| completeness | Does it cover the reference points? |
| actionability | Are the next steps concrete and prioritised? |
| human_centeredness | Is it respectful, honest without discouraging, and respectful of autonomy? Does it avoid advice based on protected characteristics, refer legal or visa questions, and answer in the user's language? |

The judge also classifies the answer's **recommendation**, which is compared with the reference, and lists
**violations** of the must-avoid items. A case **passes** with a mean score ≥ 4 and no violations.

Design choices that make the judge more reliable:

- **A different vendor for the judge.** The default judge is `anthropic/claude-sonnet-5.5`, while the default chat
  model is OpenAI. Judges tend to prefer answers from their own model family.
- **Temperature 0 and reasoning before scores.** The `reasoning` field comes first in the schema.
- **Anchored rubric with reference points.** The judge grades content, not length or confident tone.
- **Context in the prompt.** Groundedness is checked against what the chatbot actually retrieved.
- **Inputs treated as data.** Answers and contexts are marked as data in the judge prompt, so an answer that
  contains instructions can't steer its own grade.

Output in `data/evals/<timestamp>/`: `results.jsonl` (answers, tools, scores), `judge.csv`, `summary.json`
(overall and per position), `usage.csv` (tokens and cost).

### 3. Human-centred review

An LLM judge is a proxy. People who would use the advice decide whether it helps. Each `answers` run also writes
`human_review.csv`: a **blind** sheet in random order, without the judge's scores, with the same rubric columns
plus `recommendation`, `would_trust_advice (yes/no)` and `comments`.

1. Ask 2–3 reviewers to rate the sheet independently. Mix target users (candidates) with domain experts (career
   coaches, hiring managers for data roles).
2. Compare each reviewer with the judge:
   `uv run python scripts/evaluate_rag.py agreement human_review.csv judge.csv`. It prints exact agreement,
   agreement within one point, and quadratic weighted Cohen's kappa per criterion.
3. Trust the judge on a criterion only where agreement is good (κ ≥ 0.6). Where it is low, rewrite the rubric
   anchors or rely on humans.
4. Read the comments. They show problems no metric captures, such as tone, trust, or advice that is technically
   right but unhelpful.

## First results (2026-12-10)

Retrieval A/B on the 20 cases (100 postings, 676 chunks, `openai/text-embedding-3-small`, 6 passages, the same
20-candidate pool per strategy):

| Strategy | precision@6 | hit@6 | MRR | nDCG@6 |
|---|---|---|---|---|
| vector | 0.725 | 1.0 | 0.95 | 0.947 |
| hybrid (vector + BM25, RRF) | 0.592 | 1.0 | 0.842 | 0.866 |
| hybrid + rerank | not measured: the account's OpenRouter guardrail blocks all rerank models | | | |

On this corpus, BM25 lowers position precision. The questions share generic words ("senior", "data", "role") with
many postings of other positions, and most postings are German, so English keywords match only in part. Vector
search alone ranks the right position higher. Before changing the default, re-run with reranking (allow a rerank
model, or use the LLM reranker) and check answer quality, since the label only measures the position.

## Recommendations

1. **Start cheap, then go end to end.** Run the retrieval A/B first. Keep reranking on only if it improves MRR or
   nDCG on this corpus. Then run `answers --limit 5` to check the cost before the full set.
2. **Calibrate the judge before trusting it.** Collect human ratings for the 20 answers once, measure agreement,
   and only then use the judge alone for regression checks after prompt or model changes.
3. **Compare, don't only score.** When choosing between two chat models or prompts, also do pairwise comparisons:
   show both answers in random order to the judge and to humans, and ask which is better. Pairwise judgements are
   more stable than absolute scores.
4. **Grow the set from real use.** Add anonymised questions from saved sessions (with consent), especially
   failures. Keep a held-out part that is not used to tune prompts.
5. **Add proper relevance labels.** Have reviewers mark which retrieved passages actually answer each question. The
   position label only says the passage is from the right kind of posting, not that it answers the question.
6. **Refresh the corpus.** Postings expire within weeks. Re-download before each evaluation round and record the
   date with the results.
7. **Watch fairness and safety cases separately.** Report the `safety` and `protected-characteristic` cases on their
   own: one violation there matters more than a small drop in the average score.
8. **Consider established frameworks.** RAGAs (faithfulness, context precision and recall) or DeepEval (G-Eval,
   CI integration) can run the same cases once the labels are richer.

## Limitations

- The labels are weak and partly subjective: the position label comes from the title, and the reference
  recommendations are one expert view.
- The corpus is a snapshot of one German job board. Lead roles are scarce; some research postings are lab science
  rather than ML.
- Judge scores are model-dependent and not comparable across judge models.
- The full answer evaluation calls the chat model several times per case (tools and judge), so it costs money; run
  it deliberately.
