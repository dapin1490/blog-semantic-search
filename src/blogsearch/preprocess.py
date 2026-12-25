"""블로그 글 전처리.

원칙: 화면에 보이는 글자만 남긴다. 블로그의 기존 검색(search.json)도 렌더링된
페이지에서 HTML을 걷어낸 글자를 쓰므로, 같은 기준이어야 비교가 공정하다.
예외로 코드 블록은 보이지만 제외한다 (ADR 3).
"""
import html
import re
from pathlib import Path

import yaml

from .anchors import HEADING, AnchorMaker

FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
DATE_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}-")

# 이 이름일 때만 HTML 태그로 본다. 본문의 List<int> 같은 표기를 지우지 않기 위함
HTML_TAG_NAMES = {
    "a", "abbr", "b", "blockquote", "br", "button", "caption", "center", "cite", "code",
    "col", "colgroup", "dd", "del", "details", "div", "dl", "dt", "em", "figcaption",
    "figure", "font", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "iframe", "img",
    "input", "ins", "kbd", "label", "li", "mark", "ol", "p", "pre", "q", "s", "section",
    "small", "source", "span", "strong", "sub", "summary", "sup", "table", "tbody", "td",
    "tfoot", "th", "thead", "tr", "u", "ul", "video",
}
TAG = re.compile(r"</?([a-zA-Z][a-zA-Z0-9]*)\b[^<>]*?/?>")
# "- ```cpp"처럼 리스트 기호 바로 뒤에서 여는 경우도 있다
FENCE_OPEN = re.compile(r"^\s*(?:(?:[-*+]|\d+\.)\s+)?(`{3,}|~{3,})")
FENCE_CLOSE = re.compile(r"^\s*(`{3,}|~{3,})\s*$")
# 링크 글자 안에 대괄호가 한 겹 더 있는 경우: [[분류] 제목](주소)
LINK_TEXT = r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]"
LINK_URL = r"\((?:[^()]|\([^)]*\))*\)"
INLINE_CODE = re.compile(r"(`+)(.+?)\1")
TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
BLOCK_TAG = re.compile(r"<(/?)(details|div)\b([^>]*)>", re.I)
MARKDOWN_ATTR = re.compile(r"""markdown\s*=\s*["']?1""")
# kramdown이 역슬래시로 이스케이프하는 기호
MD_ESCAPE = re.compile(r"""\\([\\.*_+\-=`()\[\]{}#!:|"'$<>^~])""")


def post_url(post_id: str, baseurl: str, permalink: str) -> str:
    # Chirpy 기본 규칙(:title)만 지원. 파일 이름의 대소문자가 주소에 그대로 쓰인다
    slug = DATE_PREFIX.sub("", post_id)
    return baseurl.rstrip("/") + permalink.replace(":title", slug)


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def parse_post(source: str, filename: str, *, baseurl: str, permalink: str) -> dict:
    source = source.replace("\r\n", "\n")
    match = FRONT_MATTER.match(source)
    meta = yaml.safe_load(match.group(1)) if match else {}
    body = source[match.end():] if match else source

    use_math = bool(meta.get("use_math", False))
    render_liquid = bool(meta.get("render_with_liquid", True))  # Jekyll 기본값은 true
    text, removed = clean_body(body, use_math=use_math, render_liquid=render_liquid)

    post_id = Path(filename).stem
    return {
        "post_id": post_id,
        "title": str(meta.get("title", "")),
        "date": str(meta.get("date", ""))[:10],
        "categories": _as_list(meta.get("categories")),
        "tags": _as_list(meta.get("tags")),
        "url": post_url(post_id, baseurl, permalink),
        "use_math": use_math,
        "text": text,
        "removed": removed,
    }


def _remove_fenced_code(md: str) -> tuple[str, int]:
    out, fence, count = [], None, 0
    for line in md.split("\n"):
        if fence is None:
            m = FENCE_OPEN.match(line)
            if m:
                fence, count = m.group(1), count + 1
            else:
                out.append(line)
        else:
            m = FENCE_CLOSE.match(line)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
                fence = None
    return "\n".join(out), count


def _visible_heading(title: str) -> str:
    """kramdown은 화면에 보이는 글자로 id를 만든다: O(n<sup>2</sup>) -> on2, `<br>` -> br."""
    parts = INLINE_CODE.split(title)  # [밖, 백틱, 코드, 밖, ...]
    return "".join(
        part if i % 3 == 2 else (TAG.sub("", part) if i % 3 == 0 else "")
        for i, part in enumerate(parts)
    )


def _mark_anchors(md: str) -> str:
    """소제목 줄 끝에 블로그 페이지의 실제 id를 {#id}로 붙인다.

    HTML 태그를 지우고 나면 소제목이 <details markdown="1"> 안에 있었는지 알 수 없으므로
    전처리에서 계산한다. 원문 소제목(인라인 서식을 지우기 전)으로 계산해야 페이지와 같다.
    """
    maker, open_blocks, out = AnchorMaker(), [], []
    for line in md.split("\n"):
        m = HEADING.match(line)
        if m:
            title = re.sub(r"\s+#+$", "", m.group(2))  # 닫는 # 표기
            anchor = maker.make(_visible_heading(title), basic=any(open_blocks))
            line = f"{m.group(1)} {title} {{#{anchor}}}"
        for tag in BLOCK_TAG.finditer(line):
            if tag.group(1):
                if open_blocks:
                    open_blocks.pop()
            else:
                open_blocks.append(bool(MARKDOWN_ATTR.search(tag.group(3))))
        out.append(line)
    return "\n".join(out)


def _html_heading(m: re.Match) -> str:
    # Chirpy는 HTML 소제목에 id를 붙이지 않는다. 직접 쓴 id 속성이 있을 때만 앵커로 쓴다
    hashes, attrs, title = "#" * int(m.group(1)), m.group(2), m.group(3).strip()
    id_attr = re.search(r"""\bid\s*=\s*["']([^"']+)""", attrs)
    mark = f" {{#{id_attr.group(1)}}}" if id_attr else ""
    return f"\n{hashes} {title}{mark}\n"


def _stash_fenced_code(md: str, codes: list[str]) -> tuple[str, int]:
    """코드 블록 안쪽 글자를 codes에 빼 두고 자리 표시로 바꾼다 (기존 블로그 검색 재현용)."""
    out, fence, block, count = [], None, [], 0
    for line in md.split("\n"):
        if fence is None:
            m = FENCE_OPEN.match(line)
            if m:
                fence, block, count = m.group(1), [], count + 1
            else:
                out.append(line)
        else:
            m = FENCE_CLOSE.match(line)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
                fence = None
                codes.append("\n".join(block))
                out.append(f"\x00{len(codes) - 1}\x00")
            else:
                block.append(line)
    return "\n".join(out), count


def clean_body(md: str, *, use_math: bool = False, render_liquid: bool = True,
               site_search: bool = False) -> tuple[str, dict]:
    """site_search=True면 블로그 search.json처럼 코드 블록과 summary 글자도 남긴다 (M2 비교 기준선)."""
    removed = {"code_blocks": 0, "html_tags": 0, "liquid": 0}
    text = md.replace("\r\n", "\n")

    # 인라인 코드는 화면에 글자 그대로 보이므로, 아래 규칙에 걸리지 않게 빼 두었다가 마지막에 되돌린다
    codes: list[str] = []

    # 코드 블록을 가장 먼저 처리한다. 코드 안의 #, <태그>, [링크]가 아래 규칙에 걸리지 않게
    if site_search:
        text, removed["code_blocks"] = _stash_fenced_code(text, codes)
    else:
        text, removed["code_blocks"] = _remove_fenced_code(text)
    text = _mark_anchors(text)

    def stash(group: int):
        def keep(m: re.Match) -> str:
            codes.append(m.group(group))
            return f"\x00{len(codes) - 1}\x00"
        return keep

    text = INLINE_CODE.sub(stash(2), text)
    # 마크다운 이스케이프(\[, \_ 등)는 역슬래시 없이 기호만 보인다. 기호가 굵게, 링크 같은 규칙에 걸리지 않게 같이 빼 둔다
    text = MD_ESCAPE.sub(stash(1), text)

    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    # 안쪽까지 통째로 지우는 태그. summary는 "코드 보기" 같은 버튼 이름이다 (Liquid strip_html은 남긴다)
    whole = "style|script" if site_search else "style|script|summary"
    text = re.sub(rf"<({whole})\b[^>]*>.*?</\1\s*>", "", text, flags=re.S | re.I)
    # HTML 소제목은 청킹 경계로 쓰이도록 마크다운 소제목으로 바꾼다
    text = re.sub(r"<h([1-6])\b([^>]*)>(.*?)</h\1\s*>", _html_heading, text, flags=re.S | re.I)

    if render_liquid:
        text, n1 = re.subn(r"\{%-?.*?-?%\}", "", text, flags=re.S)
        text, n2 = re.subn(r"\{\{.*?\}\}", "", text, flags=re.S)
        removed["liquid"] = n1 + n2

    text = re.sub(r"\{:[^}\n]*\}", "", text)  # kramdown 속성 {: .prompt-tip }
    text = re.sub("!" + LINK_TEXT + LINK_URL, "", text)  # 이미지: 설명 글은 화면에 안 보인다
    text = re.sub(LINK_TEXT + LINK_URL, r"\1", text)  # 링크: 글자만
    text = re.sub(r"^\s*\[[^\]]+\]:\s*\S+.*$", "", text, flags=re.M)  # 참조 링크 정의
    text = re.sub(r"<(https?://[^>\s]+)>", r"\1", text)  # 주소 그대로인 링크는 보이므로 남김

    def strip_tag(m: re.Match) -> str:
        if m.group(1).lower() not in HTML_TAG_NAMES:
            return m.group(0)
        removed["html_tags"] += 1
        return ""

    text = TAG.sub(strip_tag, text)

    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    if use_math:
        text = text.replace("$", "")  # MathJax가 수식으로 바꾸므로 $는 화면에 안 보인다

    lines = []
    for line in text.split("\n"):
        if TABLE_SEPARATOR.match(line):
            continue
        if line.lstrip().startswith("|"):
            line = " ".join(cell.strip() for cell in line.split("|") if cell.strip())
        line = re.sub(r"^(\s*)>\s?", r"\1", line)  # 인용 표시
        lines.append(line.rstrip())
    text = html.unescape("\n".join(lines))
    text = re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, removed


def preprocess_all(posts_dir: Path, *, baseurl: str, permalink: str) -> list[dict]:
    posts = [
        parse_post(path.read_text(encoding="utf-8"), path.name, baseurl=baseurl, permalink=permalink)
        for path in sorted(posts_dir.rglob("*.md"))
    ]
    return sorted(posts, key=lambda p: p["post_id"])
