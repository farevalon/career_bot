"""Central configuration. Secrets come from .env; everything else can be changed in the Settings tab."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROMPT_MARKER = "cv_extraction.md"


def find_project_root() -> Path:
    """Locate the folder that contains prompts/ (walks up from this file, then checks the working directory).
    Set CAREER_BOT_ROOT to override."""
    if os.getenv("CAREER_BOT_ROOT"):
        return Path(os.environ["CAREER_BOT_ROOT"]).resolve()
    candidates = [*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents]
    for folder in candidates:
        if (folder / "prompts" / PROMPT_MARKER).is_file():
            return folder
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = find_project_root()
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DATA_DIR = PROJECT_ROOT / "data"

MODEL_OPTIONS = ["openai/gpt-6-luna", "anthropic/claude-sonnet-5.5", "openai/gpt-6.1-sol"]
# Rerankers served by OpenRouter's /rerank endpoint (multilingual: most job descriptions are German).
# LLM_RERANKER scores passages with the chat model instead, for accounts whose guardrails block the rerank models.
LLM_RERANKER = "llm (chat model)"
RERANK_OPTIONS = [
    "cohere/rerank-5-fast", "cohere/rerank-5-pro", "qwen/qwen3-reranker-8b", "mongodb/rerank-3-lite", LLM_RERANKER,
]
# Judge for the LLM-as-judge evaluation: a different vendor than the default chat model limits self-preference bias.
JUDGE_MODEL = "anthropic/claude-sonnet-5.5"
EMBEDDING_OPTIONS = ["qwen/qwen3-embedding-8b", "openai/text-embedding-3-small", "openai/text-embedding-3-large"]
TARGET_ROLES = ["Head of Data Science", "Lead Data Scientist", "Senior Researcher"]
DEFAULT_CAREER_GOAL = (
    "Move into a data science leadership role within the next 2 years, leading a team that builds "
    "production machine-learning and GenAI products, while keeping hands-on expertise in modelling."
)

WEF_REPORT_URLS = [
    "https://www3.weforum.org/docs/WEF_Future_of_Jobs_Report_2025.pdf",
]

# Language of the generated assessments and chat answers. The WEF report stays English: search queries are always
# written in English (prompts/query_translation.md), so questions in any language still find the right passages.
LANGUAGES = ["English", "Deutsch", "Español", "Français", "Italiano", "Português"]

# Reasoning effort sent to OpenRouter as {"reasoning": {"effort": ...}}; "default" sends nothing.
REASONING_OPTIONS = ["default", "none", "minimal", "low", "medium", "high"]

# Length/depth instructions injected into the assessment prompts.
DETAIL_LEVELS = {
    "Concise": (
        "Be concise: keep every section to 2-4 short bullet points or sentences, about 300-450 words in total. "
        "Keep all section headings and tables, but trim them to the essentials."
    ),
    "Detailed": (
        "Be detailed: explain your reasoning, give concrete examples and evidence from the data in every section, "
        "about 900-1500 words in total."
    ),
}

DEFAULT_SOURCES = {"wef": True, "linkedin": True, "stepstone": True, "arbeitsagentur": True}


@dataclass
class Settings:
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    model: str = field(default_factory=lambda: os.getenv("CAREER_BOT_MODEL", MODEL_OPTIONS[0]))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small"))
    base_url: str = "https://openrouter.ai/api/v1"
    temperature: float = 0.3
    max_tokens: int = 4000
    reasoning_effort: str = "default"
    language: str = "English"
    parallel: bool = True  # run independent API calls, scraping and downloads concurrently
    max_workers: int = 4
    max_jobs_per_source: int = 15
    rag_query_translation: bool = True
    rag_hybrid: bool = True  # BM25 keyword search fused with vector search
    rag_top_n: int = 6
    rag_rerank: bool = True  # re-score the fused candidates with a cross-encoder reranker
    rerank_model: str = field(default_factory=lambda: os.getenv("RERANK_MODEL", RERANK_OPTIONS[0]))
    rag_candidates: int = 20  # fused candidates passed to the reranker
    max_chunks_per_doc: int = 2  # diversity: at most this many chunks of one job description in the context
    sources: dict[str, bool] = field(default_factory=lambda: dict(DEFAULT_SOURCES))
    wef_report_urls: list[str] = field(default_factory=lambda: list(WEF_REPORT_URLS))
    data_dir: Path = DATA_DIR

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def job_descriptions_path(self) -> Path:
        return self.data_dir / "job_descriptions" / "jobs.jsonl"

    @property
    def workers(self) -> int:
        """Thread count for concurrent operations; 1 means sequential."""
        return max(1, self.max_workers) if self.parallel else 1

    @property
    def job_sources(self) -> list[str]:
        return [name for name, on in self.sources.items() if on and name != "wef"]
