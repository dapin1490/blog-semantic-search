from blogsearch.answer import build_messages, cited_numbers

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
