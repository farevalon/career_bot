# Using the app

## Workflow

A strip of badges above the tabs shows your progress (Profile → Assessment → Chat); finished steps turn
green. A warning under the title appears when `OPENROUTER_API_KEY` is missing.

1. **User information**: upload a CV (PDF, DOCX, TXT or MD, up to 5 MB) and click **Extract profile from CV**.
   Experience, skills and industries come from the CV; set the target role, location and goal yourself.
2. **Generate assessment** (above the tabs) runs three steps in order, at the chosen *Concise* / *Detailed* level.
   A status box shows each step and its progress.
3. Read the results in the tabs (each has a Markdown download button), then ask questions in **Career chat**.
   An empty chat offers three starter questions to click.

| Tab | What it shows |
|---|---|
| Job market analysis | Posting metrics and top titles, the LLM assessment with WEF citations, the WEF passages used, a profile match (radar charts + score table) and the postings with links |
| Strategic development | 2–5 year demand outlook, emerging roles, development areas, strategic paths |
| Personal development | Plan for 3 months, 6 months and 1–2 years, tailored to seniority |
| Career chat | Chatbot with advanced RAG and tool calling. Each answer lists the tools used and their output; suggested follow-up questions are clickable |
| Settings | Models, answer language, temperature, max tokens, reasoning effort, parallelism, sources, retrieval (query translation, hybrid search, reranking), knowledge base (WEF report, job descriptions), usage and cost, session restore / reset, each in a collapsible section |

## Chat examples

- *Which skills will matter most for my role by 2030?* → `search_wef_reports`
- *Show me current openings for data engineers in Munich.* → `live_job_search`
- *Which StepStone postings mention MLOps?* → `search_collected_jobs` with `source="StepStone"`
- *What am I missing for a Head of Data Science role?* → `skill_gap_analysis`
- *Do I fit Lead Data Scientist roles with my background?* → `search_job_descriptions` with
  `position="Lead Data Scientist"` (build the corpus first: **Settings → Knowledge base → Download and index job
  descriptions**)

Questions can be in any language (answers follow **Settings → Answer language**, or the language you write in).
Questions are limited to 1000 characters. The bot stays on career topics and declines unrelated requests.

## Costs and sessions

- The sidebar shows running cost, calls and tokens; **Settings → Usage and cost** has per-feature totals, the full
  call log and a CSV export. Costs are the ones OpenRouter reports (estimated from its price list if missing).
- **Save session** (sidebar) writes `sessions/session_<timestamp>.json` (restorable in Settings → Session) and a PDF
  report with profile, analyses, match scores, chat and costs.
