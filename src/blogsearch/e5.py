"""브라우저 배포용 소형 임베딩 모델(multilingual-e5-small) 관련 기능."""
from functools import lru_cache
from typing import Callable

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
