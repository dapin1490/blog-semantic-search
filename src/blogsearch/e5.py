"""브라우저 배포용 소형 임베딩 모델(multilingual-e5-small) 관련 기능.

브라우저(transformers.js)가 받을 것과 같은 ONNX 파일로 실행해, 로컬 평가 결과가 배포에서도 성립하게 한다.
"""
from functools import lru_cache
from typing import Callable

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

# e5 계열은 문서 앞에 이 접두어를 붙여야 성능이 제대로 나온다 (docs/기획.md 4.3)
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


@lru_cache
def load_tokenizer(repo: str) -> Tokenizer:
    return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))


def passage_token_counter(repo: str) -> Callable[[str], int]:
    """모델이 실제로 받는 입력 기준의 토큰 수 (접두어와 시작, 끝 토큰 포함)."""
    tokenizer = load_tokenizer(repo)
    return lambda text: len(tokenizer.encode(PASSAGE_PREFIX + text).ids)


def mean_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """토큰 벡터의 평균을 문장 벡터로 쓰고 길이를 1로 맞춘다. 채움 토큰은 평균에서 뺀다."""
    mask = mask[..., None].astype(hidden.dtype)
    pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


class E5Embedder:
    def __init__(self, repo: str, onnx_file: str, max_tokens: int = 512):
        # 채움, 자르기 설정을 바꾸므로 토큰 세기용(load_tokenizer)과 따로 만든다
        self.tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        self.tokenizer.enable_truncation(max_tokens)
        self.session = ort.InferenceSession(hf_hub_download(repo, onnx_file), providers=["CPUExecutionProvider"])

    def embed(self, texts: list[str], prefix: str, batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch([prefix + t for t in texts[i:i + batch_size]])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            hidden = self.session.run(None, {
                "input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids),
            })[0]
            out.append(mean_pool(hidden, mask))
        return np.vstack(out)
