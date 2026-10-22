import numpy as np

from blogsearch.e5 import mean_pool
from blogsearch.index import chunk_metadata


def test_mean_pool_ignores_padding_and_normalizes():
    hidden = np.array([
        [[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]],  # 마지막은 채움 토큰
        [[0.0, 2.0], [0.0, 4.0], [0.0, 6.0]],
    ])
    mask = np.array([[1, 1, 0], [1, 1, 1]])
    pooled = mean_pool(hidden, mask)
    np.testing.assert_allclose(pooled, [[1.0, 0.0], [0.0, 1.0]])


def test_mean_pool_unit_length():
    rng = np.random.default_rng(0)
    pooled = mean_pool(rng.normal(size=(4, 5, 8)), np.ones((4, 5), dtype=int))
    np.testing.assert_allclose(np.linalg.norm(pooled, axis=1), 1.0)


def test_chunk_metadata_flattened_for_chroma():
    chunk = {"chunk_id": "p#1", "post_id": "p", "heading_path": ["가", "나"], "anchor": None, "token_count": 120}
    post = {"title": "제목", "date": "2026-03-30", "categories": ["HAE", "스프링부트"], "tags": ["a", "b"],
            "url": "/satinbower/posts/p/"}
    meta = chunk_metadata(chunk, post)
    assert meta == {
        "post_id": "p", "title": "제목", "date": "2026-03-30",
        "categories": "HAE,스프링부트", "tags": "a,b", "url": "/satinbower/posts/p/",
        "heading": "가 > 나", "anchor": "", "token_count": 120,
    }
