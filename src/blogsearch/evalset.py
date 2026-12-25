"""평가셋: eval/평가셋.md의 표를 질문 목록으로 바꾼다. 정답의 원본은 마크다운 표다."""

GROUPS = {"H": "HAE", "O": "other", "X": "unanswerable"}
# 표 머리글 -> 필드 이름
COLUMNS = {
    "ID": "id", "질문": "question", "유형": "type", "형식": "form", "핵심 정답": "core",
    "허용 정답": "allowed", "분류": "category", "메모": "note", "함정": "trap", "기대 동작": "expected",
}


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _post_ids(cell: str) -> list[str]:
    return [p.strip() for p in cell.split(",") if p.strip()]


def parse_evalset(md: str) -> list[dict]:
    rows, header = [], None
    for line in md.splitlines():
        if not line.lstrip().startswith("|"):
            header = None
            continue
        cells = _cells(line)
        if header is None:
            header = cells if cells[0] == "ID" else []
            continue
        if not header or set(line) <= set("|-: "):
            continue
        row = {COLUMNS[h]: v for h, v in zip(header, cells) if h in COLUMNS}
        row["group"] = GROUPS[row["id"][0]]
        row["core"] = _post_ids(row.get("core", ""))
        row["allowed"] = _post_ids(row.get("allowed", ""))
        order = ["id", "group", "question", "type", "form", "core", "allowed", "category", "note", "trap", "expected"]
        rows.append({k: row[k] for k in order if k in row})
    return rows
