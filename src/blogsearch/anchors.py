"""소제목 앵커: Chirpy(kramdown)가 소제목에 붙이는 id를 재현한다.

공개된 블로그 페이지의 실제 id와 대조해 정했다. kramdown은 규칙을 두 가지 쓴다.
- 일반 본문: GFM 규칙. 소문자로 바꾸고 글자, 숫자, _, -, 공백만 남긴 뒤 공백 하나를 - 하나로.
- <details markdown="1"> 같은 HTML 블록 안: kramdown 기본 규칙. 첫 영문자 앞을 모두 지우고
  영문, 숫자, 공백, -만 남긴다. 한글 소제목은 남는 게 없어 section이 된다.
같은 id가 다시 나오면 -1, -2를 붙이므로, 한 글 안에서는 같은 객체로 순서대로 만들어야 한다.
"""
import re

HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*$")


class AnchorMaker:
    def __init__(self):
        self.seen: dict[str, int] = {}

    def make(self, heading: str, *, basic: bool = False) -> str:
        text = heading.strip()
        if basic:
            anchor = re.sub(r"^[^a-zA-Z]+", "", text)
            anchor = re.sub(r"[^a-zA-Z0-9 -]", "", anchor).replace(" ", "-").lower() or "section"
        else:
            anchor = re.sub(r"[^\w\- \t]", "", text.lower()).replace(" ", "-").replace("\t", "-")
        if anchor in self.seen:
            self.seen[anchor] += 1
            return f"{anchor}-{self.seen[anchor]}"
        self.seen[anchor] = 0
        return anchor
