from blogsearch.search import BM25Index, rrf, tokenize, vocab_tokenize


# --- 형태소 분석 -------------------------------------------------------------------

def test_tokenize_drops_particles_and_endings():
    tokens = tokenize("컨테이너를 실행했습니다")
    assert "컨테이너" in tokens
    assert "를" not in tokens and "습니다" not in tokens


def test_tokenize_same_noun_with_different_particles():
    assert tokenize("컨테이너는")[0] == tokenize("컨테이너에서")[0] == "컨테이너"


def test_tokenize_lowercases_english_and_keeps_numbers():
    tokens = tokenize("Docker 설치와 RTX 5060")
    assert "docker" in tokens and "rtx" in tokens and "5060" in tokens


# --- 브라우저용 질문 토큰화 (ADR 10): 색인 어휘에서 가장 긴 단어부터 ---------------

VOCAB = {"bom", "컨테이너", "현대", "현대오토에버", "코딩", "테스트", "s", "prodis", "5060"}


def test_vocab_tokenize_longest_match_and_drops_unknown():
    assert vocab_tokenize("현대오토에버 코딩테스트 봐?", VOCAB) == ["현대오토에버", "코딩", "테스트"]


def test_vocab_tokenize_strips_particles_by_not_matching_them():
    assert vocab_tokenize("BOM이 뭐야", VOCAB) == ["bom"]
    assert vocab_tokenize("컨테이너에서", VOCAB) == ["컨테이너"]


def test_vocab_tokenize_splits_on_symbols_and_lowercases():
    assert vocab_tokenize("S-Prodis RTX5060", VOCAB) == ["s", "prodis", "5060"]


def test_vocab_tokenize_empty():
    assert vocab_tokenize("", VOCAB) == []


# --- BM25 ------------------------------------------------------------------------

def test_bm25_ranks_exact_term_first():
    index = BM25Index(
        ["a", "b", "c"],
        [tokenize("스프링 부트 컨트롤러"), tokenize("MES 시스템 구축"), tokenize("머신 비전 카메라")],
    )
    hits = index.search("MES 도입", k=3)
    assert hits[0][0] == "b"
    assert all(score > 0 for _, score in hits)  # 단어가 하나도 안 맞는 청크는 결과에 넣지 않는다


# --- RRF -------------------------------------------------------------------------

def test_rrf_rewards_agreement():
    vector = ["x", "y", "z"]
    bm25 = ["y", "w"]
    merged = rrf([vector, bm25], k=60)
    assert merged[0][0] == "y"  # 양쪽 모두 상위권
    assert {cid for cid, _ in merged} == {"x", "y", "z", "w"}


def test_rrf_score_formula():
    merged = dict(rrf([["a", "b"], ["b"]], k=60))
    assert merged["a"] == 1 / 61
    assert merged["b"] == 1 / 62 + 1 / 61
