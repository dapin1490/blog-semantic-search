"""검색: 벡터(모델별), BM25, 하이브리드(RRF). 결과는 청크 단위 (chunk_id, 점수) 목록."""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from kiwipiepy import Kiwi
from rank_bm25 import BM25Okapi

from . import ollama
from .e5 import QUERY_PREFIX, E5Embedder
from .index import COLLECTIONS, open_client
from .results import group_by_post, pick_related, split_by_threshold

# 명사, 동사와 형용사 어간, 어근, 영어, 숫자, 한자만 남긴다. 조사, 어미, 접미사, 기호는 버린다
KEEP_TAGS = {"NNG", "NNP", "VV", "VA", "XR", "SL", "SN", "SH"}
RRF_K = 60  # RRF 논문(Cormack 외, 2009)의 기본값
CANDIDATES = 50  # 하이브리드에서 방식마다 가져올 후보 수


@lru_cache
def _kiwi() -> Kiwi:
    return Kiwi()


def tokenize(text: str) -> list[str]:
    return [t.form.lower() for t in _kiwi().tokenize(text) if t.tag in KEEP_TAGS]


WORD = re.compile(r"[0-9a-zA-Z가-힣]+")


def vocab_tokenize(text: str, vocab: set[str]) -> list[str]:
    """브라우저용 질문 토큰화 (ADR 10). Kiwi 없이 색인 어휘에서 가장 긴 단어부터 맞춘다.

    "BOM이" -> bom, "코딩테스트" -> 코딩, 테스트. 어휘에 없는 글자(조사, 어미)는 건너뛴다.
    블로그 JS(search-core.js)와 같은 규칙이어야 한다.
    """
    longest = max(map(len, vocab), default=0)
    out = []
    for piece in WORD.findall(text.lower()):
        i = 0
        while i < len(piece):
            for j in range(min(len(piece), i + longest), i, -1):
                if piece[i:j] in vocab:
                    out.append(piece[i:j])
                    i = j
                    break
            else:
                i += 1
    return out


class BM25Index:
    def __init__(self, ids: list[str], tokens: list[list[str]]):
        self.ids = ids
        self.bm25 = BM25Okapi(tokens)

    def search(self, query: str, k: int, tokens: list[str] | None = None) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query) if tokens is None else tokens)
        ranked = sorted(zip(self.ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, float(s)) for cid, s in ranked[:k] if s > 0]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """순위 융합: 각 방식에서 r위(1부터)인 항목에 1/(k + r)점을 주고 더한다."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def write_bm25_tokens(path: Path, chunks: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"chunk_id": c["chunk_id"], "tokens": tokenize(c["text"])}, ensure_ascii=False) + "\n")


class Searcher:
    """색인을 읽어 검색한다. 모델과 색인은 처음 쓸 때 불러온다."""

    def __init__(self, config: dict):
        self.config = config
        self.data = Path(config["data_dir"])
        self.client = open_client(self.data)
        self._bm25 = None
        self._vocab: set[str] = set()
        self._e5 = None
        self._query_cache: dict[tuple[str, str], np.ndarray] = {}
        self._chunks = None

    def embed_query(self, query: str, model: str):
        models = self.config["models"]
        if model == "large":
            return ollama.embed([query], model=models["large"]["name"], base_url=self.config["ollama_url"],
                                cpu=models["large"].get("query_on_cpu", False))
        if self._e5 is None:
            self._e5 = E5Embedder(models["small"]["repo"], models["small"]["onnx_file"])
        return self._e5.embed([query], QUERY_PREFIX)

    def vector(self, query: str, model: str, k: int) -> list[tuple[str, float]]:
        res = self.client.get_collection(COLLECTIONS[model]).query(
            query_embeddings=self._query_vector(query, model), n_results=k, include=["distances"])
        # 코사인 거리 = 1 - 코사인 유사도
        return [(cid, 1 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def _query_vector(self, query: str, model: str) -> np.ndarray:
        # 하이브리드에서 유사도를 다시 계산할 때도 쓰므로, 같은 질문은 한 번만 임베딩한다
        key = (query, model)
        if key not in self._query_cache:
            self._query_cache[key] = self.embed_query(query, model)
        return self._query_cache[key]

    def similarities(self, query: str, model: str, chunk_ids: list[str]) -> dict[str, float]:
        """청크들과 질문의 코사인 유사도. 하이브리드에서 BM25만 찾은 청크에도 유사도를 붙이기 위함."""
        res = self.client.get_collection(COLLECTIONS[model]).get(ids=chunk_ids, include=["embeddings"])
        q = self._query_vector(query, model)[0]
        q = q / np.linalg.norm(q)
        vecs = np.asarray(res["embeddings"])
        sims = vecs @ q / np.linalg.norm(vecs, axis=1)
        return {cid: float(s) for cid, s in zip(res["ids"], sims)}

    @property
    def bm25_index(self) -> BM25Index:
        if self._bm25 is None:
            with open(self.data / "index" / "bm25_tokens.jsonl", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            self._bm25 = BM25Index([r["chunk_id"] for r in rows], [r["tokens"] for r in rows])
            self._vocab = {t for r in rows for t in r["tokens"]}
        return self._bm25

    def bm25(self, query: str, k: int, web: bool = False) -> list[tuple[str, float]]:
        index = self.bm25_index
        return index.search(query, k, vocab_tokenize(query, self._vocab) if web else None)

    def hybrid(self, query: str, model: str, k: int, web: bool = False) -> list[tuple[str, float]]:
        vector = [cid for cid, _ in self.vector(query, model, CANDIDATES)]
        keyword = [cid for cid, _ in self.bm25(query, CANDIDATES, web)]
        return rrf([vector, keyword])[:k]

    def search(self, query: str, mode: str, model: str = "large", k: int = 10) -> list[tuple[str, float]]:
        """mode: bm25, vector, hybrid, web (블로그 배포 방식: 하이브리드 + 브라우저용 질문 토큰화)."""
        if mode == "bm25":
            return self.bm25(query, k)
        if mode == "vector":
            return self.vector(query, model, k)
        return self.hybrid(query, model, k, web=mode == "web")

    def search_posts(self, query: str, mode: str, model: str = "large") -> dict:
        """화면 구성대로 정리한 결과: 검색 결과, 더보기, 이것도 읽어보세요 (ADR 6)."""
        hits = self.search(query, mode, model, CANDIDATES)
        similarity = None
        if mode == "vector":
            similarity = dict(hits)
        elif mode in ("hybrid", "web"):
            similarity = self.similarities(query, model, [cid for cid, _ in hits])
        posts = group_by_post(hits, self.chunks, similarity)

        settings = self.config["results"]
        threshold = None if mode == "bm25" else settings["threshold"][model]
        main, more = split_by_threshold(posts, threshold)
        related = [] if mode == "bm25" else pick_related(
            self.related(model), main, top_k=settings["related_count"], threshold=settings["related_threshold"][model])
        return {"main": main, "more": more[:settings["more_count"]], "related": related}

    @property
    def chunks(self) -> dict[str, dict]:
        if self._chunks is None:
            with open(self.data / "processed" / "chunks.jsonl", encoding="utf-8") as f:
                self._chunks = {c["chunk_id"]: c for c in map(json.loads, f)}
        return self._chunks

    def related(self, model: str) -> dict[str, list[tuple[str, float]]]:
        with open(related_path(self.data, model), encoding="utf-8") as f:
            return json.load(f)


def related_path(data_dir: Path, model: str) -> Path:
    return data_dir / "index" / f"related_{COLLECTIONS[model].removeprefix('chunks_')}.json"
