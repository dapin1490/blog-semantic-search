"""평가셋 변환: eval/평가셋.md의 표를 질문 목록으로 읽는다."""
import json
from pathlib import Path
from textwrap import dedent

from blogsearch.evalset import parse_evalset

ROOT = Path(__file__).resolve().parent.parent

SAMPLE = dedent("""\
    # 평가셋

    | 항목 | 설명 |
    |---|---|
    | 무관한 표 | 질문 표가 아님 |

    ## 2. HAE 질문 (2개)

    | ID  | 질문 | 유형 | 형식 | 핵심 정답 | 허용 정답 | 메모 |
    | --- | --- | --- | --- | --- | --- | --- |
    | H01 | 모빌리티 스쿨 전형 과정 | K | 검색어 | 2025-12-18-HAE-a | | 지원 예정자 |
    | H07 | 공정능력지수 Cpk 계산 | K | 검색어 | 2026-01-06-HAE-b, 2026-02-19-HAE-c | 2026-01-07-HAE-d | |

    ## 3. 그 외 질문 (1개)

    | ID  | 질문 | 유형 | 형식 | 핵심 정답 | 허용 정답 | 분류 | 메모 |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | O01 | AVL 트리 회전 | K | 검색어 | 2022-10-02-it-avl-tree | | IT/Data Structure | |

    ## 4. 답 없는 질문 (1개)

    | ID | 질문 | 함정 | 기대 동작 |
    |---|---|---|---|
    | X01 | 카프카로 실시간 데이터 스트리밍 하는 법 | 없음 | 블로그에 없다고 답함 |
    """)


def test_parse_question_rows_only():
    rows = parse_evalset(SAMPLE)
    assert [r["id"] for r in rows] == ["H01", "H07", "O01", "X01"]


def test_parse_fields():
    h01, h07, o01, x01 = parse_evalset(SAMPLE)
    assert h01 == {
        "id": "H01", "group": "HAE", "question": "모빌리티 스쿨 전형 과정", "type": "K", "form": "검색어",
        "core": ["2025-12-18-HAE-a"], "allowed": [], "note": "지원 예정자",
    }
    assert h07["core"] == ["2026-01-06-HAE-b", "2026-02-19-HAE-c"]
    assert h07["allowed"] == ["2026-01-07-HAE-d"]
    assert o01["group"] == "other"
    assert o01["category"] == "IT/Data Structure"
    assert x01["group"] == "unanswerable"
    assert x01["core"] == [] and x01["allowed"] == []
    assert x01["trap"] == "없음"
    assert x01["expected"] == "블로그에 없다고 답함"


def test_committed_file_matches_markdown():
    """eval/questions.jsonl은 평가셋.md에서 만든다. 손으로 고치면 여기서 걸린다."""
    expected = parse_evalset((ROOT / "eval" / "평가셋.md").read_text(encoding="utf-8"))
    with open(ROOT / "eval" / "questions.jsonl", encoding="utf-8") as f:
        actual = [json.loads(line) for line in f]
    assert actual == expected


def test_real_evalset_counts():
    rows = parse_evalset((ROOT / "eval" / "평가셋.md").read_text(encoding="utf-8"))
    groups = [r["group"] for r in rows]
    assert (groups.count("HAE"), groups.count("other"), groups.count("unanswerable")) == (35, 15, 5)
    assert all(r["core"] for r in rows if r["group"] != "unanswerable")
