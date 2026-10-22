import argparse
import json
import sys
import urllib.request
from pathlib import Path

from .config import load_config
from .preprocess import preprocess_all


def check(config: dict) -> int:
    """실행 환경 점검: 블로그 글 경로, Ollama 접속, 임베딩 모델."""
    ok = True

    posts_dir = Path(config["blog"]["posts_dir"])
    posts = list(posts_dir.rglob("*.md")) if posts_dir.is_dir() else []
    print(f"[{'OK' if posts else '실패'}] 블로그 글: {posts_dir} 에서 {len(posts)}개")
    ok &= bool(posts)

    url = config["ollama_url"]
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=5) as r:
            names = [m["name"] for m in json.load(r)["models"]]
        print(f"[OK] Ollama 접속: {url}")
    except OSError as e:
        print(f"[실패] Ollama 접속: {url} ({e})")
        return 1

    model = config["models"]["large"]["name"]
    found = any(n.split(":")[0] == model for n in names)
    print(f"[{'OK' if found else '실패'}] 임베딩 모델 {model}: {'있음' if found else '없음. ollama pull ' + model}")
    ok &= found
    return 0 if ok else 1


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def preprocess(config: dict) -> int:
    blog = config["blog"]
    posts = preprocess_all(Path(blog["posts_dir"]), baseurl=blog["baseurl"], permalink=blog["permalink"])
    out = Path(config["data_dir"]) / "processed" / "posts.jsonl"
    write_jsonl(out, posts)

    total = {k: sum(p["removed"][k] for p in posts) for k in posts[0]["removed"]}
    chars = sorted(len(p["text"]) for p in posts)
    print(f"글 {len(posts)}개 -> {out}")
    print(f"제거: 코드 블록 {total['code_blocks']}, HTML 태그 {total['html_tags']}, Liquid {total['liquid']}")
    print(f"본문 길이(글자): 최소 {chars[0]}, 중간 {chars[len(chars) // 2]}, 최대 {chars[-1]}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="blogsearch")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="실행 환경 점검")
    sub.add_parser("preprocess", help="블로그 글 전처리 -> data/processed/posts.jsonl")
    args = parser.parse_args()

    config = load_config()
    if args.command == "check":
        return check(config)
    if args.command == "preprocess":
        return preprocess(config)
    return 1


if __name__ == "__main__":
    sys.exit(main())
