"""검색 지표 (ADR 7). ranked는 글 순위 목록(post_id), 정답도 post_id 목록."""

RECALL_K = 5
MRR_K = 10  # 기존 블로그 검색이 10개까지 보여주므로 모든 방식을 10위까지 본다


def recall_at_k(ranked: list[str], relevant: list[str], k: int = RECALL_K) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: list[str], k: int = MRR_K) -> float:
    for rank, post_id in enumerate(ranked[:k], start=1):
        if post_id in relevant:
            return 1 / rank
    return 0.0


def related_hit(ranked: list[str], related: list[str], allowed: list[str], k: int = RECALL_K) -> bool | None:
    """허용 정답이 검색 결과 상위 k개나 이것도 읽어보세요에 하나라도 있는가. 허용 정답이 없으면 None."""
    if not allowed:
        return None
    return bool(set(ranked[:k] + related) & set(allowed))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict]) -> dict[str, dict]:
    """질문별 결과 -> 분류(HAE, other)와 전체의 평균."""
    out = {}
    for group in ["HAE", "other", "all"]:
        part = [r for r in rows if group == "all" or r["group"] == group]
        judged = [r["related"] for r in part if r["related"] is not None]
        out[group] = {
            "n": len(part),
            "recall": _mean([r["recall"] for r in part]),
            "mrr": _mean([r["rr"] for r in part]),
            "related_n": len(judged),
            "related": _mean([float(j) for j in judged]),
        }
    return out
