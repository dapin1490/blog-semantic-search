"""청킹 규칙: 소제목 단위로 자르고, 한도를 넘으면 문단, 줄, 글자 순으로 다시 나눈다.

소제목 앵커는 전처리가 {#앵커} 표기로 붙여 넘긴다 (tests/test_anchors.py).
"""
from blogsearch.chunking import chunk_post, split_sections


def words(text: str) -> int:
    """테스트용 토큰 계산기: 단어 수."""
    return len(text.split())


def post(text: str, title: str = "글 제목") -> dict:
    return {"post_id": "2026-01-01-sample", "title": title, "text": text}


# --- 소제목으로 나누기 -------------------------------------------------------------

DOC = """\
머리말 문단

## 가 {#가}
가 본문

### 나 {#나}
나 본문

## 다 {#다}
다 본문"""


def test_sections_follow_heading_hierarchy():
    sections = split_sections(DOC)
    assert [s["heading_path"] for s in sections] == [[], ["가"], ["가", "나"], ["다"]]
    assert [s["anchor"] for s in sections] == [None, "가", "나", "다"]
    assert sections[2]["body"] == "나 본문"


def test_indented_hash_is_not_heading():
    # 4칸 들여쓰기는 소제목이 아니다 (리스트 안 본문)
    assert len(split_sections("본문\n\n    # 아님\n")) == 1


def test_empty_section_skipped():
    sections = split_sections("## 빈 절 {#빈-절}\n\n## 반복 {#반복-1}\n본문")
    assert len(sections) == 1
    assert sections[0]["anchor"] == "반복-1"


def test_heading_without_anchor_mark():
    # HTML로 쓴 소제목에는 블로그 페이지에도 id가 없다
    assert split_sections("## 제목\n본문")[0]["anchor"] is None


# --- 청크 ---------------------------------------------------------------------

def test_chunk_has_header_and_metadata():
    chunks = chunk_post(post(DOC), max_tokens=100, count_tokens=words)
    assert [c["chunk_id"] for c in chunks] == [f"2026-01-01-sample#{i}" for i in range(4)]
    assert chunks[2]["text"] == "글 제목 > 가 > 나\n나 본문"
    assert chunks[2]["anchor"] == "나"
    assert chunks[0]["text"] == "글 제목\n머리말 문단"
    assert chunks[2]["token_count"] == words(chunks[2]["text"])


def test_long_section_split_at_paragraphs():
    body = "\n\n".join(f"문단{i} " + "단어 " * 8 for i in range(5))  # 문단마다 9단어
    chunks = chunk_post(post("## 긴 절 {#긴-절}\n" + body), max_tokens=25, count_tokens=words)
    assert len(chunks) > 1
    assert all(c["token_count"] <= 25 for c in chunks)
    assert all(c["text"].startswith("글 제목 > 긴 절\n") for c in chunks)
    assert all(c["anchor"] == "긴-절" for c in chunks)
    # 문단 경계에서 잘렸으므로 각 청크는 문단 시작으로 시작한다
    assert all(c["text"].split("\n", 1)[1].startswith("문단") for c in chunks)
    joined = " ".join(c["text"].split("\n", 1)[1] for c in chunks)
    assert all(f"문단{i}" in joined for i in range(5))


def test_single_huge_paragraph_still_fits():
    chunks = chunk_post(post("## 절\n" + "가나다 " * 100), max_tokens=20, count_tokens=words)
    assert all(c["token_count"] <= 20 for c in chunks)
    assert sum(c["text"].count("가나다") for c in chunks) == 100
