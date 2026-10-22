"""PC에 직접 설치한 Ollama 호출 (임베딩 bge-m3, 답변 생성 qwen3:8b)."""
import json
import urllib.request

import numpy as np


def _post(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def embed(texts: list[str], *, model: str, base_url: str, batch_size: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch_size):
        res = _post(f"{base_url}/api/embed", {"model": model, "input": texts[i:i + batch_size]})
        out.extend(res["embeddings"])
    return np.array(out, dtype=np.float32)
