"""블로그(브라우저) 검색용 색인 내보내기 (ADR 10).

- index.json: 글, 청크, BM25(단어별 idf와 출현 목록), 이것도 읽어보세요, 기준값
- vectors.bin: e5-small 청크 벡터 (float32 리틀 엔디언, 청크 순서). 값을 줄이지 않아 평가 때와 점수가 같다
BM25 idf는 rank_bm25가 계산한 값을 그대로 넣는다. 브라우저는 bm25_scores와 같은 식으로 점수를 낸다.
"""
from datetime import datetime

import numpy as np
from rank_bm25 import BM25Okapi

from .search import CANDIDATES, RRF_K


def build_web_index(chunks: list[dict], posts: dict[str, dict], vectors: np.ndarray, tokens: list[list[str]],
                    related: dict[str, list], *, settings: dict, model: dict) -> tuple[dict, bytes]:
    post_ids = sorted({c["post_id"] for c in chunks})
    post_index = {p: i for i, p in enumerate(post_ids)}

    bm25 = BM25Okapi(tokens)
    terms: dict[str, list] = {}
    for i, freqs in enumerate(bm25.doc_freqs):
        for term, tf in freqs.items():
            terms.setdefault(term, [bm25.idf[term], []])[1].extend([i, tf])

    index = {
        "version": 1,
        "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": model,
        "dims": int(vectors.shape[1]),
        "settings": {**settings, "candidates": CANDIDATES, "rrf_k": RRF_K},
        "posts": [[posts[p]["title"], posts[p]["url"]] for p in post_ids],
        "chunks": [[post_index[c["post_id"]], c["anchor"] or "", " > ".join(c["heading_path"])] for c in chunks],
        "bm25": {"k1": bm25.k1, "b": bm25.b, "avgdl": bm25.avgdl, "doc_len": bm25.doc_len, "terms": terms},
        "related": [[[post_index[q], round(s, 4)] for q, s in related.get(p, []) if q in post_index] for p in post_ids],
    }
    return index, np.ascontiguousarray(vectors, dtype="<f4").tobytes()


def bm25_scores(bm25: dict, query: list[str], n_chunks: int) -> list[float]:
    """rank_bm25 BM25Okapi.get_scores와 같은 계산 (질문의 같은 단어가 두 번이면 두 번 더한다)."""
    k1, b, avgdl, doc_len = bm25["k1"], bm25["b"], bm25["avgdl"], bm25["doc_len"]
    scores = [0.0] * n_chunks
    for term in query:
        if term not in bm25["terms"]:
            continue
        idf, postings = bm25["terms"][term]
        for i, tf in zip(postings[::2], postings[1::2]):
            scores[i] += idf * (tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len[i] / avgdl)))
    return scores
