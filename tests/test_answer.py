from blogsearch.answer import build_messages, cited_numbers, is_refusal, merge_sources

SOURCES = [
    {"title": "스프링부트 (2)", "heading": "컨트롤러", "text": "스프링부트 (2) > 컨트롤러\n요청을 받는다."},
    {"title": "Docker (1)", "heading": "", "text": "Docker (1)\n컨테이너를 실행한다."},
]


def test_messages_number_sources_and_put_question_last():
    system, user = build_messages("컨트롤러가 뭐야?", SOURCES)
    assert system["role"] == "system" and user["role"] == "user"
    assert "[1] 스프링부트 (2) > 컨트롤러" in user["content"]
    assert "[2] Docker (1)" in user["content"]
    assert "요청을 받는다." in user["content"]
    assert user["content"].rstrip().endswith("질문: 컨트롤러가 뭐야?")


def test_system_prompt_requires_grounding_and_refusal():
    system, _ = build_messages("q", SOURCES)
    assert "블로그에 해당 내용이 없습니다" in system["content"]
    assert "[번호]" in system["content"]


def test_source_text_without_duplicated_header():
    # 청크 텍스트 첫 줄은 머리말이라 번호 줄과 겹치므로 본문만 넣는다
    _, user = build_messages("q", SOURCES)
    assert user["content"].count("스프링부트 (2) > 컨트롤러") == 1


def test_cited_numbers():
    assert cited_numbers("A다 [1]. B다 [2][3]. 다시 [1], [7]", n_sources=5) == [1, 2, 3]
    assert cited_numbers("블로그에 해당 내용이 없습니다.", n_sources=5) == []


def _src(chunk_id, link, text):
    return {"chunk_id": chunk_id, "title": "글", "heading": "설치", "link": link, "text": text}


def test_merge_sources_same_heading_into_one_in_chunk_order():
    # 긴 소제목이 청크 둘로 나뉘어 둘 다 검색되면 출처 하나로 합친다 (검색 순위와 달리 본문 순서로)
    sources = [
        _src("p#4", "/p/#설치", "글 > 설치\n둘째 조각"),
        _src("q#1", "/q/", "다른 글\n다른 내용"),
        _src("p#3", "/p/#설치", "글 > 설치\n첫 조각"),
    ]
    merged = merge_sources(sources)
    assert [s["link"] for s in merged] == ["/p/#설치", "/q/"]
    assert merged[0]["text"] == "글 > 설치\n첫 조각\n둘째 조각"
    assert merged[1] == sources[1]


def test_merge_sources_keeps_distinct_headings():
    sources = [_src("p#1", "/p/#a", "h\nA"), _src("p#2", "/p/#b", "h\nB")]
    assert merge_sources(sources) == sources


def test_is_refusal():
    assert is_refusal("블로그에 해당 내용이 없습니다.")
    assert is_refusal("  블로그에 해당 내용이 없습니다")
    assert not is_refusal("BOM은 부품 목록입니다 [1].")
