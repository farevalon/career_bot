"""Evaluation: the synthetic cases, metrics, LLM-as-judge with a fake model, runs and the human review sheet."""
import json

import pytest
from langchain_core.documents import Document

from career_bot.core.config import Settings
from career_bot.data.job_descriptions import POSITIONS
from career_bot.evaluation import dataset, judge, metrics, runner


# ---------- dataset ----------
def test_twenty_valid_cases_cover_every_position_and_label():
    cases = dataset.load_cases()
    assert len(cases) == 20
    assert {c.position for c in cases} == set(POSITIONS)
    assert {c.expected_recommendation for c in cases} == {
        "apply_now", "apply_with_preparation", "build_experience_first", "consider_alternative"
    }
    assert all(c.expected_points and c.question and c.profile.skills for c in cases)
    assert {"safety", "german"} <= {tag for c in cases for tag in c.tags}
    assert cases[0].prefs().target_role == cases[0].position


def test_duplicate_case_ids_are_rejected(tmp_path):
    case = json.loads(dataset.DEFAULT_CASES.read_text(encoding="utf-8"))["cases"][0]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [case, case]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        dataset.load_cases(path)


# ---------- metrics ----------
def test_retrieval_metrics():
    relevant = [False, True, True, False]
    assert metrics.precision_at_k(relevant, 4) == 0.5
    assert metrics.precision_at_k(relevant[:2], 4) == 0.25  # missing results count as misses
    assert metrics.hit_at_k(relevant, 1) == 0.0 and metrics.hit_at_k(relevant, 2) == 1.0
    assert metrics.reciprocal_rank(relevant) == 0.5 and metrics.reciprocal_rank([False]) == 0.0
    assert metrics.ndcg_at_k([True, True], 2) == 1.0
    assert 0 < metrics.ndcg_at_k(relevant, 4) < 1
    assert metrics.mean([{"a": 1.0}, {"a": 0.0}]) == {"a": 0.5} and metrics.mean([]) == {}


def test_agreement_and_weighted_kappa():
    assert metrics.weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert metrics.weighted_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) < 0
    close = metrics.agreement([4, 4, 5, 3], [4, 5, 5, 2])
    assert close == {"items": 4, "exact": 0.5, "within_1": 1.0, "weighted_kappa": close["weighted_kappa"]}
    assert close["weighted_kappa"] > 0
    with pytest.raises(ValueError):
        metrics.weighted_kappa([1], [1, 2])


# ---------- judge ----------
VERDICT = judge.JudgeVerdict(
    reasoning="Grounded and kind.", relevance=5, groundedness=4, completeness=4, actionability=5,
    human_centeredness=5, recommendation="apply_now",
)


class FakeJudge:
    """Stands in for a chat model: records the prompt and returns a fixed verdict."""

    def __init__(self, verdict=VERDICT):
        self.verdict, self.prompts = verdict, []

    def with_structured_output(self, schema, method):
        assert schema is judge.JudgeVerdict and method == "function_calling"

        def run(prompt_value):
            self.prompts.append(prompt_value.to_string())
            return self.verdict

        from langchain_core.runnables import RunnableLambda
        return RunnableLambda(run)


def test_judge_fills_prompt_and_returns_verdict():
    case = dataset.load_cases()[0]
    fake = FakeJudge()
    verdict = judge.judge_answer(case, "Apply now.", "[1] (Senior DS, Acme) Python", fake)
    assert verdict.mean_score == 4.6
    prompt = fake.prompts[0]
    assert case.question in prompt and "Apply now." in prompt and "Senior DS, Acme" in prompt
    assert "- Production ownership" in prompt  # expected points as a bullet list


def test_judge_inputs_without_context():
    inputs = judge.judge_inputs(dataset.load_cases()[1], "answer", "")
    assert inputs["context"] == "(no context retrieved)"


def test_verdict_row_pass_and_violation():
    case = dataset.load_cases()[0]  # expected: apply_now
    row = judge.verdict_row(case, VERDICT)
    assert row["passed"] and row["recommendation_match"]
    bad = VERDICT.model_copy(update={"violations": ["Inventing salary figures"]})
    assert not judge.verdict_row(case, bad)["passed"]


# ---------- runs ----------
class FakeStore:
    class embeddings:
        @staticmethod
        def embed_documents(texts):
            return [[1.0] for _ in texts]

    def similarity_search_by_vector(self, vector, k, filter):
        return [Document(page_content=f"{p} posting", metadata={"position": p, "title": p, "job_id": p})
                for p in ("Lead Data Scientist", "Senior Data Scientist", "Senior Research Scientist")]

    def get(self, include):
        return {"ids": [], "documents": [], "metadatas": []}


def test_compare_retrieval_scores_every_config(monkeypatch):
    def put_case_position_first(query, docs):
        return sorted(docs, key=lambda d: d.metadata["position"] not in query)

    monkeypatch.setattr(runner, "get_reranker", lambda settings: put_case_position_first)
    cases = dataset.load_cases()[:2]  # Senior Data Scientist cases
    rows, summary = runner.compare_retrieval(cases, FakeStore(), Settings(openrouter_api_key="k"), k=3)
    assert len(rows) == 2 * len(runner.RETRIEVAL_CONFIGS)
    assert summary["hybrid+rerank"]["mrr"] == 1.0  # reranker puts the matching position first
    assert summary["vector"]["mrr"] == 0.5  # without reranking it is second
    assert summary["vector"]["precision@3"] == pytest.approx(0.333, abs=0.001)


def test_compare_retrieval_rerank_needs_key(monkeypatch):
    monkeypatch.setattr(runner, "get_reranker", lambda settings: None)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        runner.compare_retrieval(dataset.load_cases()[:1], FakeStore(), Settings(), configs={
            "hybrid+rerank": {"hybrid": True, "rerank": True}})


def test_run_answers_judges_records_errors_and_summarizes(monkeypatch):
    cases = dataset.load_cases()[:3]

    def fake_chat(question, history, ctx):
        if "jump straight" in question:
            raise RuntimeError("model unavailable")
        assert ctx.prefs.target_role in POSITIONS and not ctx.suggest_follow_ups
        return "Answer", [{"name": "search_job_descriptions", "args": {"query": "q"}, "output": "[1] (Lead DS) ..."}]

    monkeypatch.setattr(runner, "chat", fake_chat)
    progress = []
    results = runner.run_answers(cases, Settings(), None, FakeJudge(), on_progress=progress.append)
    assert len(progress) == 3 and results[1]["error"] == "model unavailable"
    assert results[0]["tools"] == "search_job_descriptions"
    summary = runner.summarize(results)
    assert summary["errors"] == 1 and summary["overall"]["cases"] == 2
    assert summary["overall"]["recommendation_accuracy"] == 0.5  # case 3 expects apply_with_preparation
    assert "Senior Data Scientist" in summary["by_position"]


def test_human_review_sheet_is_blind_and_shuffled():
    cases = dataset.load_cases()[:4]
    results = [{"id": c.id, "position": c.position, "question": c.question, "answer": f"A{i}", "mean_score": 5}
               for i, c in enumerate(cases)]
    rows = runner.human_review_rows(results, cases)
    assert len(rows) == 4 and "mean_score" not in rows[0]
    assert set(runner.HUMAN_COLUMNS) <= set(rows[0]) and all(rows[0][c] == "" for c in runner.HUMAN_COLUMNS)
    assert [r["id"] for r in rows] != [c.id for c in cases]  # random order (fixed seed)


def test_tool_context_joins_outputs():
    text = runner.tool_context([{"name": "t", "args": {"q": 1}, "output": "out"}])
    assert text == "[t({'q': 1})]\nout"
