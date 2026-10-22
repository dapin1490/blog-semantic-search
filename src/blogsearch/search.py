"""검색: 벡터(모델별), BM25, 하이브리드(RRF). 결과는 청크 단위 (chunk_id, 점수) 목록."""
import json
from functools import lru_cache
from pathlib import Path

from kiwipiepy import Kiwi
from rank_bm25 import BM25Okapi

from . import ollama
from .e5 import QUERY_PREFIX, E5Embedder
from .index import COLLECTIONS, open_client

# 명사, 동사와 형용사 어간, 어근, 영어, 숫자, 한자만 남긴다. 조사, 어미, 접미사, 기호는 버린다
KEEP_TAGS = {"NNG", "NNP", "VV", "VA", "XR", "SL", "SN", "SH"}
RRF_K = 60  # RRF 논문(Cormack 외, 2009)의 기본값
CANDIDATES = 50  # 하이브리드에서 방식마다 가져올 후보 수


@lru_cache
def _kiwi() -> Kiwi:
    return Kiwi()


def tokenize(text: str) -> list[str]:
    return [t.form.lower() for t in _kiwi().tokenize(text) if t.tag in KEEP_TAGS]


class BM25Index:
    def __init__(self, ids: list[str], tokens: list[list[str]]):
        self.ids = ids
        self.bm25 = BM25Okapi(tokens)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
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
        self._e5 = None

    def embed_query(self, query: str, model: str):
        models = self.config["models"]
        if model == "large":
            return ollama.embed([query], model=models["large"]["name"], base_url=self.config["ollama_url"])
        if self._e5 is None:
            self._e5 = E5Embedder(models["small"]["repo"], models["small"]["onnx_file"])
        return self._e5.embed([query], QUERY_PREFIX)

    def vector(self, query: str, model: str, k: int) -> list[tuple[str, float]]:
        res = self.client.get_collection(COLLECTIONS[model]).query(
            query_embeddings=self.embed_query(query, model), n_results=k, include=["distances"])
        # 코사인 거리 = 1 - 코사인 유사도
        return [(cid, 1 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def bm25(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            with open(self.data / "index" / "bm25_tokens.jsonl", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            self._bm25 = BM25Index([r["chunk_id"] for r in rows], [r["tokens"] for r in rows])
        return self._bm25.search(query, k)

    def hybrid(self, query: str, model: str, k: int) -> list[tuple[str, float]]:
        vector = [cid for cid, _ in self.vector(query, model, CANDIDATES)]
        keyword = [cid for cid, _ in self.bm25(query, CANDIDATES)]
        return rrf([vector, keyword])[:k]

    def search(self, query: str, mode: str, model: str = "large", k: int = 10) -> list[tuple[str, float]]:
        if mode == "bm25":
            return self.bm25(query, k)
        if mode == "vector":
            return self.vector(query, model, k)
        return self.hybrid(query, model, k)
