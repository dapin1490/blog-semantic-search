"""청킹: 소제목 단위로 자르고, 토큰 한도를 넘으면 더 작은 경계에서 다시 나눈다.

청크 텍스트 맨 앞에는 "글 제목 > 소제목 경로"를 붙인다. "왜 필요한가" 같은 소제목은
본문만으로는 무엇에 대한 내용인지 알 수 없기 때문이다. 이 머리말도 토큰 한도에 포함한다.
"""
import re
from typing import Callable

# 전처리가 붙인 앵커 표기 {#앵커}를 함께 읽는다. 표기가 없으면 블로그 페이지에도 id가 없다
HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)(?:\s+\{#([^}]*)\})?\s*$")
# 문단, 줄, 단어 순으로 작은 경계를 쓴다
SEPARATORS = ["\n\n", "\n", " "]


def split_sections(text: str) -> list[dict]:
    sections, stack, body = [], [], []
    anchor = None

    def flush():
        content = "\n".join(body).strip()
        if content:
            sections.append({"heading_path": [title for _, title in stack], "anchor": anchor, "body": content})

    for line in text.split("\n"):
        m = HEADING.match(line)
        if not m:
            body.append(line)
            continue
        flush()
        level, title = len(m.group(1)), m.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        anchor, body = m.group(3), []
    flush()
    return sections


def _cut_chars(text: str, fits: Callable[[str], bool]) -> list[str]:
    pieces = []
    while text:
        lo, hi = 0, len(text)
        while lo < hi:  # fits를 만족하는 가장 긴 앞부분 길이
            mid = (lo + hi + 1) // 2
            if fits(text[:mid]):
                lo = mid
            else:
                hi = mid - 1
        if lo == 0:
            raise ValueError("머리말만으로 토큰 한도를 넘습니다")
        pieces.append(text[:lo])
        text = text[lo:]
    return pieces


def _pack(text: str, fits: Callable[[str], bool], level: int = 0) -> list[str]:
    if fits(text):
        return [text]
    if level == len(SEPARATORS):
        return _cut_chars(text, fits)
    sep = SEPARATORS[level]
    pieces: list[str] = []
    for part in text.split(sep):
        if not part.strip():
            continue
        for atom in _pack(part, fits, level + 1):
            # 한도 안이면 앞 조각에 이어 붙여 청크가 너무 잘게 쪼개지지 않게 한다
            if pieces and fits(pieces[-1] + sep + atom):
                pieces[-1] += sep + atom
            else:
                pieces.append(atom)
    return pieces


def chunk_post(post: dict, *, max_tokens: int, count_tokens: Callable[[str], int]) -> list[dict]:
    chunks = []
    for section in split_sections(post["text"]):
        header = " > ".join([post["title"], *section["heading_path"]])

        def fits(body: str) -> bool:
            return count_tokens(f"{header}\n{body}") <= max_tokens

        for piece in _pack(section["body"], fits):
            text = f"{header}\n{piece.strip()}"
            chunks.append({
                "chunk_id": f"{post['post_id']}#{len(chunks)}",
                "post_id": post["post_id"],
                "heading_path": section["heading_path"],
                "anchor": section["anchor"],
                "text": text,
                "token_count": count_tokens(text),
            })
    return chunks
