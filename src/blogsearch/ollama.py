"""PC에 직접 설치한 Ollama 호출 (임베딩 bge-m3, 답변 생성 qwen3:8b)."""
import json
import urllib.request

import numpy as np


def _post(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat_stream(messages: list[dict], *, model: str, base_url: str, num_ctx: int = 8192, think: bool = False):
    """답변을 생성되는 대로 조각씩 내준다. 사고 모드의 생각 내용은 내주지 않는다."""
    payload = {"model": model, "messages": messages, "stream": True, "think": think,
               "options": {"num_ctx": num_ctx, "temperature": 0.2}}
    req = urllib.request.Request(f"{base_url}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            part = json.loads(line)
            if part.get("message", {}).get("content"):
                yield part["message"]["content"]
            if part.get("done"):
                return


def embed(texts: list[str], *, model: str, base_url: str, batch_size: int = 32, cpu: bool = False) -> np.ndarray:
    payload = {"model": model}
    if cpu:
        payload["options"] = {"num_gpu": 0}
    out = []
    for i in range(0, len(texts), batch_size):
        res = _post(f"{base_url}/api/embed", {**payload, "input": texts[i:i + batch_size]})
        out.extend(res["embeddings"])
    return np.array(out, dtype=np.float32)
