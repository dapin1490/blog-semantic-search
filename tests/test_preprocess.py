"""전처리 규칙: 화면에 보이는 글자만 남긴다 (코드 블록은 ADR 3에 따라 제외)."""
from textwrap import dedent

from blogsearch.preprocess import clean_body, parse_post, post_url


def clean(md: str, **flags) -> str:
    return clean_body(dedent(md), **flags)[0]


# --- front matter ---------------------------------------------------------

POST = dedent("""\
    ---
    title: "스프링 부트 2일차: 컨트롤러"
    author: someone
    date: 2026-03-30 21:00:00 +09:00
    categories: [HAE 모빌리티 SW 스쿨, Backend]
    tags: [spring, java]
    render_with_liquid: false
    use_math: true
    ---

    ## 컨트롤러
    요청을 받는다.
    """)


def test_parse_post_metadata():
    post = parse_post(POST, "2026-03-30-HAE-springboot-2.md", baseurl="/satinbower", permalink="/posts/:title/")
    assert post["post_id"] == "2026-03-30-HAE-springboot-2"
    assert post["title"] == "스프링 부트 2일차: 컨트롤러"
    assert post["date"] == "2026-03-30"
    assert post["categories"] == ["HAE 모빌리티 SW 스쿨", "Backend"]
    assert post["tags"] == ["spring", "java"]
    assert post["url"] == "/satinbower/posts/HAE-springboot-2/"
    assert "author" not in post
    assert post["text"].startswith("## 컨트롤러")


def test_post_url_keeps_filename_case():
    assert post_url("2026-08-17-it-ollama-mcp", "", "/posts/:title/") == "/posts/it-ollama-mcp/"
    assert post_url("2026-03-30-HAE-springboot-2", "/blog", "/posts/:title/") == "/blog/posts/HAE-springboot-2/"


def test_single_string_category_becomes_list():
    md = POST.replace("categories: [HAE 모빌리티 SW 스쿨, Backend]", "categories: IT")
    assert parse_post(md, "2026-03-30-x.md", baseurl="", permalink="/posts/:title/")["categories"] == ["IT"]


# --- 코드 블록 ------------------------------------------------------------

def test_fenced_code_removed_and_counted():
    text, removed = clean_body(dedent("""\
        앞 문단

        ```python
        print("코드")
        ```

        뒤 문단
        """))
    assert "print" not in text
    assert "앞 문단" in text and "뒤 문단" in text
    assert removed["code_blocks"] == 1


def test_fenced_code_inside_list_removed():
    text = clean("""\
        - 설명
            ```java
            class A {}
            ```
        - 다음 항목
        """)
    assert "class A" not in text
    assert "다음 항목" in text


def test_fence_right_after_list_marker():
    # "- ```cpp"로 연 블록을 알아보지 못하면 닫는 ```가 새 블록을 열어 뒤 본문이 사라진다
    text = clean("""\
        - ```cpp
          for i=n/2 downto 1
          ```
        - 시작하는 이유

        ### 힙 정렬
        본문
        """)
    assert "downto" not in text
    assert "시작하는 이유" in text and "### 힙 정렬" in text and "본문" in text


def test_heading_inside_code_is_not_a_heading():
    assert "주석" not in clean("""\
        ```bash
        # 주석
        ```
        """)


def test_indented_paragraph_is_kept():
    # 리스트 안에서 4칸 들여 쓴 본문. 들여쓴 코드 블록으로 보고 지우면 안 된다
    assert "MES도 달라요" in clean("""\
        1. 경영 진단

            회사에 대해 이해하기. 그럼 MES도 달라요.
        """)


# --- HTML -----------------------------------------------------------------

def test_html_tags_removed_text_kept():
    text, removed = clean_body("<figure><img src='a.png'><figcaption>그림 설명</figcaption></figure> H<sub>2</sub>O")
    assert "그림 설명" in text
    assert "H2O" in text
    assert "<" not in text and "src" not in text
    assert removed["html_tags"] >= 6


def test_iframe_attributes_removed():
    text = clean("""\
        <iframe width="560" src="https://www.youtube.com/embed/x"
          allowfullscreen referrerpolicy="strict-origin"></iframe>
        영상 설명
        """)
    assert "allowfullscreen" not in text and "referrerpolicy" not in text
    assert "영상 설명" in text


def test_details_keeps_body_drops_summary():
    text = clean("""\
        <details>
        <summary>자세히 보기</summary>
        펼친 내용
        </details>
        """)
    assert "펼친 내용" in text
    assert "자세히 보기" not in text


def test_style_and_script_removed_with_contents():
    text = clean("<style>\n  figure { text-align: center; }\n</style>\n본문\n<script>alert(1)</script>")
    assert "text-align" not in text and "alert" not in text
    assert "본문" in text


def test_html_heading_becomes_markdown_heading():
    # Chirpy는 HTML 소제목에 id를 붙이지 않으므로 앵커 표기도 없다. id 속성이 있으면 그것을 쓴다
    text = clean("<h2>인공지능, 머신러닝</h2>\n<p>내용</p>\n<h3 id='x'>세부</h3>")
    assert "## 인공지능, 머신러닝\n" in text
    assert "### 세부 {#x}" in text


# --- 소제목 앵커 표기 (규칙 자체는 tests/test_anchors.py) -------------------------------

def test_heading_gets_anchor_mark_in_document_order():
    text = clean("""\
        ## 왜 필요한가
        a
        ## 왜 필요한가
        b
        """)
    assert "## 왜 필요한가 {#왜-필요한가}" in text
    assert "## 왜 필요한가 {#왜-필요한가-1}" in text


def test_anchor_from_raw_heading_before_inline_cleanup():
    assert "## 2. application.properties 수정 {#2-applicationproperties-수정}" in clean(
        "## 2. `application.properties` 수정")


def test_anchor_ignores_html_tags_in_heading():
    assert "{#on2}" in clean("### O(n<sup>2</sup>)")


def test_anchor_keeps_tag_text_inside_inline_code():
    # 인라인 코드 안의 태그는 화면에 글자로 보이므로 앵커에도 들어간다
    assert "{#313-br}" in clean("### 3.1.3 `<br>`")
    assert "{#312-pp}" in clean("### 3.1.2 `<p></p>`")


def test_heading_inside_markdown_details_uses_basic_rule():
    text = clean("""\
        ## 바깥 소제목
        <details markdown="1"><summary>자세히 보기</summary>

        ## 안쪽 소제목
        내용
        </details>

        ## 다시 바깥
        """)
    assert "## 바깥 소제목 {#바깥-소제목}" in text
    assert "## 안쪽 소제목 {#section}" in text
    assert "## 다시 바깥 {#다시-바깥}" in text


def test_non_html_angle_brackets_kept():
    # 본문에 쓴 제네릭 표기는 HTML 태그가 아니다
    assert "List<int>" in clean("C#에서는 List<int>로 쓴다.")


def test_html_entities_unescaped():
    assert "a < b & c" in clean("a &lt; b &amp; c")


# --- 링크, 이미지, kramdown --------------------------------------------------

def test_link_keeps_visible_text_only():
    text = clean("[공식 문서](https://docs.example.com/guide)를 보라")
    assert "공식 문서를 보라" in text
    assert "docs.example.com" not in text


def test_link_text_with_brackets():
    text = clean("[[회귀분석] 단순선형회귀(Simple) 개념](https://example.com/48)")
    assert "[회귀분석] 단순선형회귀(Simple) 개념" in text
    assert "example.com" not in text


def test_autolink_url_is_visible_so_kept():
    assert "https://example.com" in clean("출처: <https://example.com>")


def test_image_removed():
    text = clean("앞 ![구조도](/assets/img/a.png) 뒤")
    assert "구조도" not in text and "assets" not in text
    assert "앞" in text and "뒤" in text


def test_kramdown_attribute_removed():
    text = clean("> 팁 문장\n{: .prompt-tip }")
    assert "prompt-tip" not in text
    assert "팁 문장" in text


# --- 인라인 서식, 표 --------------------------------------------------------

def test_inline_code_text_kept():
    assert "bge-m3 모델" in clean("`bge-m3` 모델")


def test_inline_code_protected_from_other_rules():
    # 인라인 코드 안의 태그, 링크 모양은 화면에 글자 그대로 보인다
    text = clean("`<br>` 태그와 `[a](b)` 문법")
    assert "<br> 태그와 [a](b) 문법" in text


def test_bold_markers_removed():
    assert "중요한 말" in clean("**중요한** 말")


def test_markdown_escape_backslash_removed():
    # 기호를 글자로 쓰려고 붙인 역슬래시는 화면에 보이지 않는다
    assert clean(r"\[예제 1.3] snake\_case 1\. 2\*3") == "[예제 1.3] snake_case 1. 2*3"


def test_escaped_heading_keeps_anchor_and_loses_backslash():
    text = clean(r"## \[예제 1.3] 가속도 변환")
    assert text.startswith("## [예제 1.3] 가속도 변환 {#")
    assert "\\" not in text


def test_escaped_asterisks_are_not_bold_markers():
    assert clean(r"\*\*별표 두 개\*\*") == "**별표 두 개**"


def test_backslash_in_inline_code_kept():
    assert clean(r"`C:\[dir]` 경로") == r"C:\[dir] 경로"


def test_backslash_before_letter_kept():
    # 이스케이프 대상이 아닌 글자 앞의 역슬래시는 그대로 보인다 (예: 수식 명령, 정규식 설명)
    assert r"\d" in clean(r"숫자는 \d 로 찾는다")


def test_table_keeps_cell_text():
    text = clean("""\
        | 구분 | 설명 |
        | ---- | ---- |
        | 셀 생산 | 셀 하나씩 |
        """)
    assert "셀 생산" in text and "셀 하나씩" in text
    assert "|" not in text and "---" not in text


# --- 수식, Liquid: 화면에 보이는지에 따라 -----------------------------------------

def test_math_delimiters_removed_when_use_math():
    text = clean(r"$$V = 2 \pi f D$$ 그리고 $G_{pk}$", use_math=True)
    assert "$" not in text
    assert r"V = 2 \pi f D" in text and "G_{pk}" in text


def test_dollar_kept_without_use_math():
    assert "$5" in clean("가격은 $5", use_math=False)


def test_liquid_removed_only_when_rendered():
    md = "앞 {% include x.html %} {{ site.title }} 뒤"
    assert "include" not in clean(md, render_liquid=True)
    assert "{{ site.title }}" in clean(md, render_liquid=False)


# --- 공백 ---------------------------------------------------------------------

def test_blank_lines_collapsed():
    assert "\n\n\n" not in clean("a\n\n\n\n\nb")
