"""블로그용 색인 내보내기: 브라우저가 Python과 같은 점수를 내도록 필요한 값을 담는다."""
import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from blogsearch.webexport import bm25_scores, build_web_index

POSTS = {
    "2026-01-01-a": {"post_id": "2026-01-01-a", "title": "글 A", "url": "/b/posts/a/"},
    "2026-01-02-b": {"post_id": "2026-01-02-b", "title": "글 B", "url": "/b/posts/b/"},
}
CHUNKS = [
    {"chunk_id": "2026-01-01-a#0", "post_id": "2026-01-01-a", "anchor": None, "heading_path": []},
    {"chunk_id": "2026-01-01-a#1", "post_id": "2026-01-01-a", "anchor": "설치", "heading_path": ["설치"]},
    {"chunk_id": "2026-01-02-b#0", "post_id": "2026-01-02-b", "anchor": "개요", "heading_path": ["개요", "배경"]},
]
TOKENS = [["mes", "도입"], ["mes", "설치", "설치"], ["머신", "비전"]]
RELATED = {"2026-01-01-a": [["2026-01-02-b", 0.91]], "2026-01-02-b": [["2026-01-01-a", 0.91]]}
SETTINGS = {"threshold": 0.87, "related_threshold": 0.93, "related_count": 3, "more_count": 10}


def build():
    vectors = np.arange(9, dtype=np.float32).reshape(3, 3)
    return build_web_index(CHUNKS, POSTS, vectors, TOKENS, RELATED, settings=SETTINGS,
                           model={"repo": "r", "file": "f", "query_prefix": "query: "})


def test_posts_and_chunks_by_index():
    index, _ = build()
    assert index["posts"] == [["글 A", "/b/posts/a/"], ["글 B", "/b/posts/b/"]]
    assert index["chunks"] == [[0, "", ""], [0, "설치", "설치"], [1, "개요", "개요 > 배경"]]


def test_vectors_float32_in_chunk_order():
    index, blob = build()
    assert index["dims"] == 3
    assert np.array_equal(np.frombuffer(blob, dtype="<f4").reshape(3, 3), np.arange(9, dtype=np.float32).reshape(3, 3))


def test_related_by_post_index():
    index, _ = build()
    assert index["related"] == [[[1, 0.91]], [[0, 0.91]]]


def test_settings_and_model_copied():
    index, _ = build()
    assert index["settings"]["threshold"] == 0.87
    assert index["settings"]["rrf_k"] == 60 and index["settings"]["candidates"] == 50
    assert index["model"]["query_prefix"] == "query: "


def test_postings_hold_term_frequency():
    index, _ = build()
    assert index["bm25"]["terms"]["설치"][1] == [1, 2]  # 청크 1에 2번
    assert index["bm25"]["terms"]["mes"][1] == [0, 1, 1, 1]


@pytest.mark.parametrize("query", [["mes"], ["설치", "mes"], ["mes", "mes"], ["없는말"], []])
def test_scores_match_rank_bm25(query):
    # 브라우저(search-core.js)는 bm25_scores와 같은 계산을 한다
    index, _ = build()
    expected = BM25Okapi(TOKENS).get_scores(query)
    assert bm25_scores(index["bm25"], query, n_chunks=3) == pytest.approx(list(expected))
