import argparse
import json
import sys
import urllib.request
from pathlib import Path

from .config import load_config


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


def main() -> int:
    parser = argparse.ArgumentParser(prog="blogsearch")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="실행 환경 점검")
    args = parser.parse_args()

    config = load_config()
    if args.command == "check":
        return check(config)
    return 1


if __name__ == "__main__":
    sys.exit(main())
