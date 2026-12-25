"""검색 방식 비교 평가 (ADR 7).

- 순위: 글로 묶은 순서 그대로 쓴다. 기준값(검색 결과, 더보기 나누기)은 순위를 바꾸지 않으므로 여기서는 보지 않는다.
- 관련 글 적중률: 상위 5개 + 이것도 읽어보세요(1위 글과 비슷한 글 3개, 상위 5개 제외).
  기준값을 정하기 전이므로 관련 글 기준값은 걸지 않는다. 기존 키워드 검색은 상위 5개만 본다.
"""
from .keyword import keyword_search
from .metrics import MRR_K, RECALL_K, recall_at_k, reciprocal_rank, related_hit, summarize
from .results import group_by_post, pick_related
from .search import CANDIDATES, Searcher

METHODS = {
    # 이름: (mode, model)
    "keyword": ("keyword", None),
    "bm25": ("bm25", None),
    "vector-large": ("vector", "large"),
    "vector-small": ("vector", "small"),
    "hybrid-large": ("hybrid", "large"),
    "hybrid-small": ("hybrid", "small"),
    "web": ("web", "small"),
}
LABELS = {
    "keyword": "기존 키워드 (최신순)",
    "bm25": "BM25",
    "vector-large": "벡터 bge-m3",
    "vector-small": "벡터 e5-small",
    "hybrid-large": "하이브리드 bge-m3",
    "hybrid-small": "하이브리드 e5-small",
    "web": "블로그 배포 (ADR 10)",
}


def ranked_posts(searcher: Searcher, query: str, mode: str, model: str | None) -> list[str]:
    hits = searcher.search(query, mode, model or "large", CANDIDATES)
    return [r["post_id"] for r in group_by_post(hits, searcher.chunks)]


def evaluate(searcher: Searcher, records: list[dict], questions: list[dict], method: str) -> list[dict]:
    mode, model = METHODS[method]
    related_map = searcher.related(model) if model else None
    count = searcher.config["results"]["related_count"]
    rows = []
    for q in questions:
        if q["group"] == "unanswerable":
            continue
        if mode == "keyword":
            ranked, related = keyword_search(records, q["question"]), []
        else:
            ranked = ranked_posts(searcher, q["question"], mode, model)
            shown = [{"post_id": p} for p in ranked[:RECALL_K]]
            related = [p for p, _ in pick_related(related_map, shown, top_k=count, threshold=-1.0)] if model else []
        first = next((i for i, p in enumerate(ranked, start=1) if p in q["core"]), None)
        rows.append({
            "id": q["id"],
            "group": q["group"],
            "type": q["type"],
            "recall": recall_at_k(ranked, q["core"]),
            "rr": reciprocal_rank(ranked, q["core"]),
            "first_rank": first,
            "related": related_hit(ranked, related, q["allowed"]),
            "top": ranked[:RECALL_K],
            "related_posts": related,
        })
    return rows


def by_type(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for t in ["K", "P", "N"]:
        part = [r for r in rows if r["type"] == t]
        out[t] = {"n": len(part), "recall": sum(r["recall"] for r in part) / len(part),
                  "mrr": sum(r["rr"] for r in part) / len(part)}
    return out


def run_all(searcher: Searcher, records: list[dict], questions: list[dict], methods: list[str]) -> dict:
    results = {}
    for m in methods:
        rows = evaluate(searcher, records, questions, m)
        results[m] = {"summary": summarize(rows), "by_type": by_type(rows), "questions": rows}
    return {"recall_k": RECALL_K, "mrr_k": MRR_K, "methods": results}
