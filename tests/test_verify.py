from blogsearch.verify import heading_ids, missing_anchors


def test_heading_ids_decoded():
    page = (
        '<h2 id="%EC%A0%9C%EB%AA%A9"><span>제목</span></h2>\n'
        '<h3\nid="313-br"><span>3.1.3 &lt;br&gt;</span></h3>\n'
        '<p id="not-heading"></p>'
    )
    assert heading_ids(page) == {"제목", "313-br"}


def test_missing_anchors_ignores_chunks_without_anchor():
    chunks = [
        {"post_id": "a", "anchor": "있음"},
        {"post_id": "a", "anchor": "없음"},
        {"post_id": "a", "anchor": None},
        {"post_id": "a", "anchor": "있음"},
    ]
    assert missing_anchors(chunks, {"a": {"있음"}}) == [("a", "없음")]
