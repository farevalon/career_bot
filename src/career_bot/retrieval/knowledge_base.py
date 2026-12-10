"""Vector database (Chroma) holding WEF report chunks, collected job postings and the job-description corpus.
Embeddings are created through OpenRouter's OpenAI-compatible /embeddings endpoint."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache, partial
from pathlib import Path

import requests
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from career_bot.core import usage
from career_bot.core.config import Settings
from career_bot.core.parallel import run_parallel
from career_bot.data.job_descriptions import JobDescription
from career_bot.data.market_data import JobPosting

WEF_COLLECTION = "wef_reports"
JOBS_COLLECTION = "job_postings"
JD_COLLECTION = "job_descriptions"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
# Job descriptions are short and mix several topics (tasks, requirements, benefits): smaller chunks keep each one
# about a single topic, and the header line repeats the title, employer and position in every chunk.
JD_CHUNK_SIZE = 900
JD_CHUNK_OVERLAP = 120


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph or sentence boundaries."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


class OpenRouterEmbeddings(Embeddings):
    """Embeddings via OpenRouter's /embeddings endpoint that record token usage and cost for every call."""

    def __init__(self, model: str, api_key: str, base_url: str, batch_size: int = 64, max_workers: int = 1):
        from openai import OpenAI

        self.model = model
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.client = OpenAI(api_key=api_key, base_url=base_url, default_headers={"X-Title": "Career Consultant Bot"})

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.model, input=batch, encoding_format="float")
        usage.record_usage("embedding", self.model, resp.usage.model_dump() if resp.usage else None)
        return [item.embedding for item in sorted(resp.data, key=lambda item: item.index)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed in batches; batches are sent concurrently when max_workers > 1."""
        batches = [texts[i:i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        results = run_parallel([partial(self._embed_batch, b) for b in batches], self.max_workers)
        return [vector for batch in results for vector in batch]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=8)
def _embeddings(model: str, api_key: str, base_url: str, max_workers: int) -> OpenRouterEmbeddings:
    return OpenRouterEmbeddings(model=model, api_key=api_key, base_url=base_url, max_workers=max_workers)


def get_embeddings(settings: Settings) -> OpenRouterEmbeddings:
    if not settings.openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY is missing in .env; it is needed to create embeddings.")
    return _embeddings(settings.embedding_model, settings.openrouter_api_key, settings.base_url, settings.workers)


def collection_name(base: str, embedding_model: str) -> str:
    """One collection per embedding model, so switching models never mixes vector dimensions."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", embedding_model).strip("-").lower()
    return f"{base}-{slug}"[:63].rstrip("-")


def get_store(collection: str, settings: Settings):
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=collection_name(collection, settings.embedding_model),
        embedding_function=get_embeddings(settings),
        persist_directory=str(settings.vector_dir),
    )


def collection_size(collection: str, settings: Settings) -> int:
    try:
        return get_store(collection, settings)._collection.count()
    except Exception:
        return 0


def download(url: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / url.rstrip("/").split("/")[-1]
    if not path.exists():
        resp = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        path.write_bytes(resp.content)
    return path


def load_pdf_documents(path: Path, url: str = "") -> list[Document]:
    from pypdf import PdfReader

    docs = []
    for i, page in enumerate(PdfReader(str(path)).pages):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(page_content=text, metadata={"source": path.stem, "page": i + 1, "url": url}))
    return docs


def ingest_wef_reports(settings: Settings, urls: list[str] | None = None) -> int:
    """Download WEF report PDFs, chunk them and upsert into the vector store. Returns the number of chunks."""
    store = get_store(WEF_COLLECTION, settings)
    urls = urls or settings.wef_report_urls
    raw_dir = settings.data_dir / "raw"
    paths = run_parallel([partial(download, url, raw_dir) for url in urls], settings.workers)
    total = 0
    for url, path in zip(urls, paths, strict=True):
        chunks = [
            Document(page_content=chunk, metadata=dict(doc.metadata))
            for doc in load_pdf_documents(path, url)
            for chunk in split_text(doc.page_content)
        ]
        ids = [f"{path.stem}-{i}" for i in range(len(chunks))]
        # Large groups so the embeddings client can send its 64-text batches concurrently.
        for start in range(0, len(chunks), 512):
            store.add_documents(chunks[start:start + 512], ids=ids[start:start + 512])
        total += len(chunks)
    return total


def index_postings(postings: list[JobPosting], settings: Settings) -> int:
    """Upsert postings so the chatbot can search them later (deduplicated by content hash)."""
    unique = {
        hashlib.md5(f"{p.source}|{p.title}|{p.company}|{p.url}".encode()).hexdigest(): p for p in postings
    }
    if not unique:
        return 0
    store = get_store(JOBS_COLLECTION, settings)
    store.add_texts(
        texts=[p.to_text() for p in unique.values()],
        metadatas=[{"source": p.source, "url": p.url, "title": p.title, "company": p.company} for p in unique.values()],
        ids=list(unique.keys()),
    )
    return len(unique)


def job_description_chunks(jobs: list[JobDescription]) -> tuple[list[Document], list[str]]:
    """Chunks with a contextual header (title | employer | location | position) and stable ids `<refnr>-<n>`."""
    docs, ids = [], []
    for job in jobs:
        for i, chunk in enumerate(split_text(job.description, JD_CHUNK_SIZE, JD_CHUNK_OVERLAP)):
            docs.append(Document(page_content=f"{job.header()}\n{chunk}", metadata={
                "job_id": job.id, "position": job.position, "title": job.title, "company": job.company,
                "location": job.location, "url": job.url, "published": job.published, "source": job.source,
                "chunk": i,
            }))
            ids.append(f"{job.id}-{i}")
    return docs, ids


def index_job_descriptions(jobs: list[JobDescription], settings: Settings) -> int:
    """Upsert the job-description corpus into its own collection. Returns the number of chunks."""
    docs, ids = job_description_chunks(jobs)
    if not docs:
        return 0
    store = get_store(JD_COLLECTION, settings)
    for start in range(0, len(docs), 512):
        store.add_documents(docs[start:start + 512], ids=ids[start:start + 512])
    return len(docs)
