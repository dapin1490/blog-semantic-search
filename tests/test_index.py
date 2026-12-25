"""Chroma 컬렉션 설정: 검색 결과가 정확 검색과 같도록 탐색 폭을 넓힌다 (ADR 10)."""
import chromadb
import numpy as np

from blogsearch.index import EF_SEARCH, write_collection


def test_collection_uses_wide_hnsw_search():
    client = chromadb.EphemeralClient()
    chunk = {"chunk_id": "p#0", "post_id": "p", "heading_path": [], "anchor": None, "token_count": 3, "text": "t"}
    post = {"title": "t", "date": "2026-01-01", "categories": [], "tags": [], "url": "/p/"}
    write_collection(client, "chunks_test", [chunk], {"p": post}, np.ones((1, 4), dtype=np.float32), "m")
    hnsw = client.get_collection("chunks_test").configuration_json["hnsw"]
    assert hnsw["ef_search"] == EF_SEARCH >= 500
    assert hnsw["space"] == "cosine"
