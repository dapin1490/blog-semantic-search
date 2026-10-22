"""검색 결과 화면 규칙 (ADR 6): 글 단위 묶기, 기준값으로 나누기, 이것도 읽어보세요."""
import numpy as np
import pytest

from blogsearch.results import group_by_post, pick_related, post_vectors, related_posts, split_by_threshold

CHUNKS = {
    "a#0": {"post_id": "a", "anchor": "소개", "heading_path": ["소개"]},
    "a#1": {"post_id": "a", "anchor": "설치", "heading_path": ["설치"]},
    "b#0": {"post_id": "b", "anchor": None, "heading_path": []},
    "c#0": {"post_id": "c", "anchor": "끝", "heading_path": ["끝"]},
}


# --- 글 단위 묶기 ------------------------------------------------------------------

def test_group_keeps_best_chunk_per_post_in_order():
    hits = [("a#1", 0.9), ("b#0", 0.8), ("a#0", 0.7), ("c#0", 0.6)]
    results = group_by_post(hits, CHUNKS)
    assert [r["post_id"] for r in results] == ["a", "b", "c"]
    assert results[0]["score"] == 0.9
    assert results[0]["anchor"] == "설치"  # 가장 높은 청크의 소제목으로 연결
    assert results[0]["matched_chunks"] == 2


def test_group_attaches_similarity_of_best_chunk():
    hits = [("a#0", 0.03), ("a#1", 0.02)]  # 하이브리드 점수(RRF) 순서
    results = group_by_post(hits, CHUNKS, similarity={"a#0": 0.55, "a#1": 0.71})
    assert results[0]["similarity"] == 0.55  # 순서를 정한 청크의 유사도


def test_group_without_similarity():
    assert group_by_post([("b#0", 3.2)], CHUNKS)[0]["similarity"] is None


# --- 기준값으로 나누기 ---------------------------------------------------------------

def test_split_by_similarity_threshold_keeps_order():
    results = [{"post_id": p, "similarity": s} for p, s in [("a", 0.7), ("b", 0.4), ("c", 0.6)]]
    main, more = split_by_threshold(results, 0.5)
    assert [r["post_id"] for r in main] == ["a", "c"]
    assert [r["post_id"] for r in more] == ["b"]


def test_split_everything_below_threshold_goes_to_more():
    main, more = split_by_threshold([{"post_id": "a", "similarity": 0.1}], 0.5)
    assert main == [] and len(more) == 1


def test_split_without_threshold_or_similarity_keeps_all():
    results = [{"post_id": "a", "similarity": None}]
    assert split_by_threshold(results, None) == (results, [])
    assert split_by_threshold(results, 0.5) == (results, [])  # BM25 단독: 유사도 없음


# --- 이것도 읽어보세요 ---------------------------------------------------------------

def test_post_vectors_are_normalized_means():
    vecs = post_vectors(["a#0", "a#1", "b#0"], np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]]))
    np.testing.assert_allclose(vecs["a"], [2 ** -0.5, 2 ** -0.5])
    np.testing.assert_allclose(vecs["b"], [0.0, 1.0])


def test_related_posts_excludes_self_and_sorts():
    vecs = {"a": np.array([1.0, 0.0]), "b": np.array([0.8, 0.6]), "c": np.array([0.0, 1.0])}
    related = related_posts(vecs, top_n=2)
    assert [p for p, _ in related["a"]] == ["b", "c"]
    assert related["a"][0][1] == pytest.approx(0.8)
    assert all(p != "a" for p, _ in related["a"])


def test_pick_related_skips_shown_posts_and_low_scores():
    related = {"a": [("b", 0.9), ("c", 0.8), ("d", 0.7), ("e", 0.3)]}
    shown = [{"post_id": "a"}, {"post_id": "b"}]
    assert [p for p, _ in pick_related(related, shown, top_k=3, threshold=0.5)] == ["c", "d"]


def test_pick_related_empty_when_no_results():
    assert pick_related({"a": [("b", 0.9)]}, [], top_k=3, threshold=0.5) == []
