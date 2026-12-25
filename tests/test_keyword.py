"""기존 블로그 검색 재현: Simple-Jekyll-Search 1.10.0의 LiteralSearchStrategy와 search.json."""
from textwrap import dedent

from blogsearch.keyword import keyword_search, matches, search_records
from blogsearch.preprocess import clean_body


# --- 일치 규칙 ---------------------------------------------------------------

def test_all_words_must_appear():
    assert matches("공정능력지수 Cpk 계산 예시", "cpk 계산")
    assert not matches("공정능력지수 Cpk 예시", "cpk 계산")


def test_substring_and_case_insensitive():
    assert matches("SQLAlchemy", "alchemy")
    assert matches("APQP 단계", "apqp")


def test_empty_field_never_matches():
    assert not matches("", "a")


def test_double_space_word_is_empty_and_always_matches():
    # "a  b".split(' ') == ['a', '', 'b']이고 빈 단어는 항상 들어 있다고 본다 (원본 동작)
    assert matches("a b", "a  b")


RECORDS = [  # 최신 글부터
    {"post_id": "new", "title": "MES 3일차", "url": "/p/new/", "categories": "HAE", "tags": "", "date": "2026", "snippet": "", "content": "BOM 설명"},
    {"post_id": "mid", "title": "품질", "url": "/p/mid/", "categories": "HAE", "tags": "BOM", "date": "2025", "snippet": "", "content": "관리도"},
    {"post_id": "old", "title": "옛 글", "url": "/p/old/", "categories": "IT", "tags": "", "date": "2024", "snippet": "", "content": "BOM 관리"},
]


def test_newest_first_in_data_order():
    assert keyword_search(RECORDS, "bom") == ["new", "mid", "old"]


def test_words_must_be_in_one_field():
    # "BOM"은 tags, "관리도"는 content에 따로 있으므로 mid는 일치하지 않는다
    assert keyword_search(RECORDS, "bom 관리") == ["old"]


def test_limit():
    assert keyword_search(RECORDS, "bom", limit=2) == ["new", "mid"]


def test_empty_query():
    assert keyword_search(RECORDS, "") == []


# --- search.json 재현 --------------------------------------------------------

def test_site_search_keeps_code_blocks_and_summary():
    md = dedent("""\
        ## 설치
        <details><summary>코드 보기</summary>

        ```python
        # 주석은 소제목이 아니다
        print("hi")
        ```
        </details>
        """)
    text = clean_body(md, site_search=True)[0]
    assert 'print("hi")' in text
    assert "# 주석은 소제목이 아니다" in text
    assert "코드 보기" in text
    default = clean_body(md)[0]
    assert "print" not in default and "코드 보기" not in default


POST_A = dedent("""\
    ---
    title: "BOM 정리"
    date: 2026-01-02 10:00:00 +09:00
    categories: [HAE, MES]
    tags: [bom]
    ---

    ## 개요 {#custom}
    - 첫 줄
    - 둘째 줄
    """)

POST_B = dedent("""\
    ---
    title: "같은 시각 글"
    date: 2026-01-02 10:00:00 +09:00
    ---

    본문
    """)

POST_C = dedent("""\
    ---
    title: "옛 글"
    date: 2025-05-01 09:00:00 +09:00
    ---

    본문
    """)


def test_search_records_order_and_fields():
    sources = [
        ("2025-05-01-c.md", POST_C),
        ("sub/2026-01-02-a.md", POST_A),
        ("sub/2026-01-02-b.md", POST_B),
    ]
    records = search_records(sources, baseurl="/satinbower", permalink="/posts/:title/")
    # 날짜 내림차순, 같은 시각이면 경로 내림차순 (Jekyll site.posts)
    assert [r["post_id"] for r in records] == ["2026-01-02-b", "2026-01-02-a", "2025-05-01-c"]
    a = records[1]
    assert a["title"] == "BOM 정리"
    assert a["url"] == "/satinbower/posts/a/"
    assert a["categories"] == "HAE, MES"
    assert a["tags"] == "bom"
    assert a["date"] == "2026-01-02 10:00:00 +0900"
    # strip_html | strip_newlines: 줄바꿈이 사이 글자 없이 붙는다. 소제목 표시와 목록 기호는 화면에 없다
    assert a["content"] == "개요첫 줄둘째 줄"
    assert a["snippet"] == a["content"]


def test_date_without_offset_sign_uses_site_timezone():
    # 실제 글 하나가 "+09:00" 대신 "09:00"으로 적혀 있다. YAML은 문자열로 읽고, Jekyll은 사이트 시간대로 해석한다
    source = POST_C.replace("2025-05-01 09:00:00 +09:00", "2022-11-13 21:01:00 09:00")
    record = search_records([("2022-11-13-c.md", source)], baseurl="", permalink="/posts/:title/", utc_offset="+09:00")[0]
    assert record["date"] == "2022-11-13 21:01:00 +0900"


def test_snippet_truncated_like_liquid():
    long = POST_C.replace("본문", "가" * 250)
    record = search_records([("2025-05-01-c.md", long)], baseurl="", permalink="/posts/:title/")[0]
    assert record["snippet"] == "가" * 197 + "..."
