"""검색한 청크를 근거로 로컬 LLM이 답한다 (로컬 전용. 블로그에는 배포하지 않음, ADR 6)."""
import re

SYSTEM_PROMPT = """너는 개인 기술 블로그의 글을 근거로 답하는 도우미다.
규칙:
1. 아래 [자료]에 있는 내용만 근거로 한국어 존댓말(~습니다)로 답한다. 자료에 없는 내용을 지어내지 않는다.
2. 근거로 쓴 문장 끝에 해당 자료의 [번호]를 붙인다.
3. 자료에 질문의 답이 없으면 "블로그에 해당 내용이 없습니다."라고만 답한다.
4. 자료가 질문과 범위가 다르면(예: 질문은 A인데 자료는 비슷한 B) 그 차이를 밝힌다.
5. 먼저 질문에 직접 답하고, 자료에 있는 조건, 순서, 예외 같은 관련 내용을 2~5문장으로 덧붙인다."""


def build_messages(question: str, sources: list[dict]) -> list[dict]:
    blocks = []
    for i, s in enumerate(sources, start=1):
        label = f"{s['title']} > {s['heading']}" if s["heading"] else s["title"]
        body = s["text"].split("\n", 1)[1] if "\n" in s["text"] else s["text"]  # 첫 줄 머리말은 번호 줄과 겹친다
        blocks.append(f"[{i}] {label}\n{body}")
    user = "[자료]\n\n" + "\n\n".join(blocks) + f"\n\n질문: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    """답변이 실제로 인용한 자료 번호 (처음 나온 순서, 범위 밖 번호는 버림)."""
    seen = []
    for n in map(int, re.findall(r"\[(\d+)\]", answer)):
        if 1 <= n <= n_sources and n not in seen:
            seen.append(n)
    return seen
