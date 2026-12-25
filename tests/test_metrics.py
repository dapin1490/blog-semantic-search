"""지표: 손으로 계산한 예제로 확인한다 (AGENTS.md 4.2 강제)."""
import pytest

from blogsearch.metrics import recall_at_k, reciprocal_rank, related_hit, summarize


def test_recall_single_answer():
    assert recall_at_k(["a", "b", "c"], ["b"], k=5) == 1.0
    assert recall_at_k(["a", "b", "c"], ["z"], k=5) == 0.0


def test_recall_counts_only_top_k():
    ranked = ["x1", "x2", "x3", "x4", "x5", "ans"]
    assert recall_at_k(ranked, ["ans"], k=5) == 0.0


def test_recall_multiple_answers():
    # 정답 2개 중 1개만 상위 5개 안
    assert recall_at_k(["a", "p", "b", "c", "d", "q"], ["p", "q"], k=5) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["p", "a"], ["p"]) == 1.0
    assert reciprocal_rank(["a", "b", "p"], ["p"]) == pytest.approx(1 / 3)
    # 정답이 여러 개면 가장 먼저 나온 것
    assert reciprocal_rank(["a", "q", "p"], ["p", "q"]) == 0.5


def test_reciprocal_rank_outside_k_is_zero():
    ranked = [f"x{i}" for i in range(10)] + ["p"]
    assert reciprocal_rank(ranked, ["p"], k=10) == 0.0
    assert reciprocal_rank([], ["p"]) == 0.0


def test_related_hit_uses_top5_and_related():
    allowed = ["r"]
    assert related_hit(["a", "r"], [], allowed)
    assert related_hit(["a"], ["r"], allowed)
    assert not related_hit(["a", "b", "c", "d", "e", "r"], [], allowed)


def test_related_hit_without_allowed_is_none():
    assert related_hit(["a"], ["b"], []) is None


def test_summarize_by_group():
    rows = [
        {"group": "HAE", "recall": 1.0, "rr": 1.0, "related": True},
        {"group": "HAE", "recall": 0.0, "rr": 0.0, "related": None},
        {"group": "other", "recall": 0.5, "rr": 0.5, "related": False},
    ]
    s = summarize(rows)
    assert s["HAE"] == {"n": 2, "recall": 0.5, "mrr": 0.5, "related_n": 1, "related": 1.0}
    assert s["other"] == {"n": 1, "recall": 0.5, "mrr": 0.5, "related_n": 1, "related": 0.0}
    # 전체 = 질문 3개 평균 (분류 평균의 평균이 아님)
    assert s["all"]["recall"] == pytest.approx(0.5)
    assert s["all"]["mrr"] == pytest.approx(0.5)
    assert s["all"]["related_n"] == 2
    assert s["all"]["related"] == 0.5
