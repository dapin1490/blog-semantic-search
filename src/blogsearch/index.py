"""청크 벡터를 Chroma에 저장한다. 모델마다 컬렉션 하나, 같은 chunk_id를 쓴다."""
import hashlib
from pathlib import Path

import chromadb
import numpy as np

COLLECTIONS = {"large": "chunks_bge_m3", "small": "chunks_e5_small"}
# HNSW 탐색 폭. 기본값(100)에서는 상위 50개가 정확 검색과 55문항 중 31~34문항에서 달랐고 실행마다 조금씩 바뀌었다.
# 500이면 청크 2,461개 규모에서 정확 검색과 같다 (ADR 10). 블로그(브라우저)는 정확 검색을 한다
EF_SEARCH = 500


def chunk_metadata(chunk: dict, post: dict) -> dict:
    # Chroma 메타데이터는 문자열, 숫자, 참거짓만 안전하게 받는다. 목록은 쉼표로, 빈 값은 ""로
    return {
        "post_id": chunk["post_id"],
        "title": post["title"],
        "date": post["date"],
        "categories": ",".join(post["categories"]),
        "tags": ",".join(post["tags"]),
        "url": post["url"],
        "heading": " > ".join(chunk["heading_path"]),
        "anchor": chunk["anchor"] or "",
        "token_count": chunk["token_count"],
    }


def open_client(data_dir: Path) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(data_dir / "index" / "chroma"))


def write_collection(client: chromadb.ClientAPI, name: str, chunks: list[dict], posts: dict[str, dict],
                     vectors: np.ndarray, model: str) -> None:
    # 다시 색인할 때 이전 결과가 섞이지 않도록 지우고 새로 만든다
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(
        name,
        configuration={"hnsw": {"space": "cosine", "ef_search": EF_SEARCH}},
        metadata={"model": model},
        embedding_function=None,  # 벡터는 직접 넣는다. Chroma 기본 모델을 내려받지 않게
    )
    batch = 1000
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            ids=[c["chunk_id"] for c in part],
            embeddings=vectors[i:i + batch],
            documents=[c["text"] for c in part],
            metadatas=[chunk_metadata(c, posts[c["post_id"]]) for c in part],
        )


def posts_hash(posts_dir: Path) -> str:
    """블로그 글 원본의 해시. 새 글이 올라와 색인이 오래됐는지 판단하는 데 쓴다."""
    h = hashlib.sha256()
    for path in sorted(posts_dir.rglob("*.md")):
        h.update(path.relative_to(posts_dir).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]
