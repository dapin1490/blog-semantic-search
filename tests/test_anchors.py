"""소제목 앵커: 공개된 블로그 페이지의 실제 id와 대조해 정한 규칙."""
from blogsearch.anchors import AnchorMaker


# --- 일반 본문: GFM 규칙 ------------------------------------------------------------

def test_lowercase_and_spaces():
    assert AnchorMaker().make("SQL 연동 백엔드 데모") == "sql-연동-백엔드-데모"


def test_drops_symbols_but_keeps_underscore():
    make = AnchorMaker().make
    assert make("2.5. 시작부터 첫 설정까지의 흐름") == "25-시작부터-첫-설정까지의-흐름"
    assert make("C++를 이용한 방법") == "c를-이용한-방법"
    assert make("1단계. 환경변수 설정 (OLLAMA_HOST)") == "1단계-환경변수-설정-ollama_host"
    assert make("2. `application.properties` 수정하기") == "2-applicationproperties-수정하기"


def test_each_space_becomes_dash():
    # 기호를 지운 뒤 양옆 공백이 각각 - 가 된다
    assert AnchorMaker().make("실행 방법 - 사용자(전역) 설정") == "실행-방법---사용자전역-설정"
    assert AnchorMaker().make("스타터 + application.properties") == "스타터--applicationproperties"


def test_duplicates_numbered_in_order():
    maker = AnchorMaker()
    assert [maker.make("왜 필요한가") for _ in range(3)] == ["왜-필요한가", "왜-필요한가-1", "왜-필요한가-2"]


# --- <details markdown="1"> 안: kramdown 기본 규칙 -------------------------------------

def test_basic_rule_keeps_ascii_only():
    make = AnchorMaker().make
    assert make("Super Resolution", basic=True) == "super-resolution"
    assert make("Step 1. 한글 제목", basic=True) == "step-1--"


def test_basic_rule_drops_everything_before_first_ascii_letter():
    assert AnchorMaker().make("1. 전처리 1: Image", basic=True) == "image"


def test_basic_rule_falls_back_to_section():
    maker = AnchorMaker()
    assert [maker.make("한글 제목", basic=True) for _ in range(3)] == ["section", "section-1", "section-2"]
