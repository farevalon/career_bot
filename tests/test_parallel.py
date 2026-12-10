import threading
import time
from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from career_bot.chat.chatbot import BotContext, chat
from career_bot.core import usage
from career_bot.core.config import Settings
from career_bot.core.parallel import run_parallel
from career_bot.data.models import CandidateProfile, CareerPreferences
from career_bot.retrieval.knowledge_base import OpenRouterEmbeddings
from career_bot.retrieval.rag import retrieve


def test_settings_workers():
    assert Settings(openrouter_api_key="", max_workers=6).workers == 6
    assert Settings(openrouter_api_key="", parallel=False, max_workers=6).workers == 1


def test_run_parallel_keeps_order_and_overlaps():
    def slow(i):
        time.sleep(0.2)
        return i

    start = time.perf_counter()
    assert run_parallel([lambda i=i: slow(i) for i in range(4)], 4) == [0, 1, 2, 3]
    assert time.perf_counter() - start < 0.6  # sequential would take 0.8 s


def test_run_parallel_sequential_stays_on_caller_thread():
    main = threading.get_ident()
    assert run_parallel([threading.get_ident, threading.get_ident], 1) == [main, main]


def test_usage_context_reaches_worker_threads():
    tracker = usage.UsageTracker()
    usage.activate(tracker)
    try:
        with usage.feature("Parallel"):
            run_parallel([lambda: usage.record_usage("chat", "m", {"prompt_tokens": 1, "cost": 0.5})] * 3, 3)
    finally:
        usage.activate(None)
    assert tracker.calls == 3 and {r.feature for r in tracker.records} == {"Parallel"}


class _FakeClient:
    """Stands in for openai.OpenAI().embeddings: one vector [len(text)] per input."""

    def __init__(self):
        self.calls = 0
        self.embeddings = self

    def create(self, model, input, encoding_format):
        self.calls += 1
        data = [SimpleNamespace(index=i, embedding=[float(len(t))]) for i, t in enumerate(input)]
        return SimpleNamespace(data=data[::-1], usage=None)  # shuffled order must be restored


def test_embedding_batches_in_parallel_keep_order():
    emb = OpenRouterEmbeddings("m", "key", "http://localhost", batch_size=2, max_workers=3)
    emb.client = _FakeClient()
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    assert emb.embed_documents(texts) == [[1.0], [2.0], [3.0], [4.0], [5.0]]
    assert emb.client.calls == 3


def test_retrieve_embeds_all_queries_in_one_call():
    class Store:
        def __init__(self):
            self.embeddings = SimpleNamespace(embed_documents=lambda qs: self.batches.append(qs) or [[1.0]] * len(qs))
            self.batches = []

        def similarity_search_by_vector(self, vector, k, filter=None):
            return [Document(page_content="hit")]

    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    store = Store()
    docs = retrieve("skills?", store, FakeListChatModel(responses=["q1\nq2"]), translate=True)
    assert len(store.batches) == 1 and len(store.batches[0]) == 3 and docs[0].page_content == "hit"


class _ToolFake(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_chat_runs_multiple_tool_calls_and_keeps_order():
    llm = _ToolFake(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "skill_gap_analysis", "args": {"target_skills": ["Python"]}, "id": "a"},
            {"name": "skill_gap_analysis", "args": {"target_skills": ["Spark"]}, "id": "b"},
            {"name": "no_such_tool", "args": {}, "id": "c"},
        ]),
        AIMessage(content="done"),
    ])
    ctx = BotContext(Settings(openrouter_api_key=""), llm, CandidateProfile(skills=["Python"]), CareerPreferences())
    answer, tools = chat("q", [], ctx)
    assert answer == "done"
    assert '"missing": []' in tools[0]["output"] and '"missing": ["Spark"]' in tools[1]["output"]
    assert tools[2]["output"].startswith("Unknown tool")
