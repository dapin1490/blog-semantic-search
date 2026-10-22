"""청크의 소제목 앵커가 공개된 블로그 페이지의 실제 id와 같은지 확인한다.

새 글을 올렸거나 다른 블로그에 적용할 때, 앵커 규칙(anchors.py)이 맞는지 점검하는 용도.
"""
import html
import re
import time
import urllib.parse
import urllib.request

HEADING_ID = re.compile(r'<h[1-6]\s[^>]*?\bid="([^"]*)"')


def heading_ids(page: str) -> set[str]:
    return {urllib.parse.unquote(html.unescape(i)) for i in HEADING_ID.findall(page)}


def missing_anchors(chunks: list[dict], live_ids: dict[str, set[str]]) -> list[tuple[str, str]]:
    seen, missing = set(), []
    for c in chunks:
        key = (c["post_id"], c["anchor"])
        if c["anchor"] is None or key in seen:
            continue
        seen.add(key)
        if c["anchor"] not in live_ids.get(c["post_id"], set()):
            missing.append(key)
    return missing


def fetch_live_ids(posts: list[dict], site_url: str, delay: float = 0.1) -> dict[str, set[str]]:
    live = {}
    for post in posts:
        url = site_url.rstrip("/") + urllib.parse.quote(post["url"])
        with urllib.request.urlopen(url, timeout=10) as r:
            live[post["post_id"]] = heading_ids(r.read().decode("utf-8"))
        time.sleep(delay)  # 블로그 서버에 몰아서 요청하지 않는다
    return live
