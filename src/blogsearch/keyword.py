"""기존 블로그 검색 재현 (M2 비교 기준선).

Chirpy는 Simple-Jekyll-Search 1.10.0으로 assets/js/data/search.json을 검색한다.
- 일치: 검색어를 공백으로 나눈 단어가 모두 한 필드 안에 들어 있으면 (대소문자 무시, 부분 문자열)
- 순서: search.json 순서 그대로 = site.posts (최신 글부터). 점수 정렬 없음
- 개수: 10개까지
search.json의 content는 렌더링된 본문에 strip_html | strip_newlines를 적용한 글자다.
여기서는 마크다운 원문에서 근사한다 (코드 블록과 summary 포함, 줄바꿈은 사이 글자 없이 붙임).
"""
import re
from datetime import datetime
from pathlib import Path

import yaml

from .preprocess import FRONT_MATTER, _as_list, clean_body, post_url

FIELDS = ("title", "url", "categories", "tags", "date", "snippet", "content")
LIMIT = 10
SNIPPET = 200

HEADING_MARK = re.compile(r"^#{1,6}\s+(.*?)(?:\s*\{#[^}]*\})*\s*$")
LIST_MARK = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")


def matches(value: str, query: str) -> bool:
    if not value:
        return False
    value, query = value.strip().lower(), query.strip().lower()
    return all(word in value for word in query.split(" "))


def keyword_search(records: list[dict], query: str, limit: int = LIMIT) -> list[str]:
    if not query:
        return []
    found = []
    for r in records:
        if any(matches(r[f], query) for f in FIELDS):
            found.append(r["post_id"])
            if len(found) >= limit:
                break
    return found


def _truncate(text: str, size: int = SNIPPET) -> str:
    # Liquid truncate: 말줄임표까지 포함해 size 글자
    return text if len(text) <= size else text[:size - 3] + "..."


def _visible_lines(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        m = HEADING_MARK.match(line)
        if m:
            line = m.group(1)
        lines.append(LIST_MARK.sub("", line))
    return "".join(lines)


def _post_datetime(value, utc_offset: str) -> datetime:
    if isinstance(value, datetime):
        return value
    # YAML이 날짜로 읽지 못한 값. 시각까지만 읽고 사이트 시간대를 붙인다
    return datetime.strptime(f"{str(value)[:19]} {utc_offset}", "%Y-%m-%d %H:%M:%S %z")


def search_records(sources: list[tuple[str, str]], *, baseurl: str, permalink: str,
                   utc_offset: str = "+00:00") -> list[dict]:
    """(posts 폴더 기준 경로, 원문) 목록 -> search.json과 같은 필드의 목록 (site.posts 순서)."""
    records = []
    for path, source in sources:
        source = source.replace("\r\n", "\n")
        match = FRONT_MATTER.match(source)
        meta = yaml.safe_load(match.group(1)) if match else {}
        body = source[match.end():] if match else source
        text, _ = clean_body(body, use_math=bool(meta.get("use_math", False)),
                             render_liquid=bool(meta.get("render_with_liquid", True)), site_search=True)
        content = _visible_lines(text)
        post_id = Path(path).stem
        date = _post_datetime(meta["date"], utc_offset)
        records.append({
            "post_id": post_id,
            "path": path,
            "sort_date": date,
            "title": str(meta.get("title", "")),
            "url": post_url(post_id, baseurl, permalink),
            "categories": ", ".join(_as_list(meta.get("categories"))),
            "tags": ", ".join(_as_list(meta.get("tags"))),
            "date": date.strftime("%Y-%m-%d %H:%M:%S %z"),
            "snippet": _truncate(content),
            "content": content,
        })
    # Jekyll은 날짜, 같으면 경로로 정렬하고 site.posts는 그 역순이다
    records.sort(key=lambda r: (r["sort_date"], r["path"]), reverse=True)
    for r in records:
        del r["sort_date"], r["path"]
    return records


def load_records(posts_dir: Path, *, baseurl: str, permalink: str, utc_offset: str) -> list[dict]:
    sources = [(str(p.relative_to(posts_dir)), p.read_text(encoding="utf-8")) for p in sorted(posts_dir.rglob("*.md"))]
    return search_records(sources, baseurl=baseurl, permalink=permalink, utc_offset=utc_offset)
