"""검색 결과 화면 규칙 (ADR 6).

- 같은 글의 청크는 하나로 묶고, 순서를 정한 가장 높은 청크의 점수와 소제목을 쓴다.
- 검색 결과와 더보기는 벡터 유사도(코사인)로 나눈다. 하이브리드 점수(RRF)는 순위만 나타내므로 기준값을 걸 수 없다.
- 이것도 읽어보세요: 1위 글과 비슷한 글. 글 벡터(청크 벡터 평균)끼리의 유사도를 미리 계산해 둔다.
"""
import numpy as np


def group_by_post(hits: list[tuple[str, float]], chunks: dict[str, dict],
                  similarity: dict[str, float] | None = None) -> list[dict]:
    results: dict[str, dict] = {}
    for cid, score in hits:  # hits는 점수 순으로 정렬되어 있다
        chunk = chunks[cid]
        post_id = chunk["post_id"]
        if post_id in results:
            results[post_id]["matched_chunks"] += 1
            continue
        results[post_id] = {
            "post_id": post_id,
            "score": score,
            "similarity": similarity.get(cid) if similarity else None,
            "chunk_id": cid,
            "anchor": chunk["anchor"],
            "heading": " > ".join(chunk["heading_path"]),
            "matched_chunks": 1,
        }
    return list(results.values())


def split_by_threshold(results: list[dict], threshold: float | None) -> tuple[list[dict], list[dict]]:
    if threshold is None or any(r["similarity"] is None for r in results):
        return results, []
    main = [r for r in results if r["similarity"] >= threshold]
    more = [r for r in results if r["similarity"] < threshold]
    return main, more


def post_vectors(chunk_ids: list[str], vectors: np.ndarray) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    for i, cid in enumerate(chunk_ids):
        groups.setdefault(cid.split("#")[0], []).append(i)
    out = {}
    for post_id, rows in groups.items():
        mean = vectors[rows].mean(axis=0)
        out[post_id] = mean / np.linalg.norm(mean)
    return out


def related_posts(vecs: dict[str, np.ndarray], top_n: int) -> dict[str, list[tuple[str, float]]]:
    ids = list(vecs)
    matrix = np.vstack([vecs[p] for p in ids])
    sims = matrix @ matrix.T
    np.fill_diagonal(sims, -np.inf)  # 자기 자신 제외
    related = {}
    for i, post_id in enumerate(ids):
        order = np.argsort(-sims[i])[:top_n]
        related[post_id] = [(ids[j], float(sims[i, j])) for j in order]
    return related


def pick_related(related: dict[str, list[tuple[str, float]]], shown: list[dict], *,
                 top_k: int, threshold: float) -> list[tuple[str, float]]:
    if not shown:
        return []
    shown_ids = {r["post_id"] for r in shown}
    candidates = related.get(shown[0]["post_id"], [])
    return [(p, s) for p, s in candidates if p not in shown_ids and s >= threshold][:top_k]
