import argparse
import gzip
import json
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

from . import ollama
from .answer import build_messages, cited_numbers, is_refusal, merge_sources
from .chunking import chunk_post
from .config import load_config
from .e5 import PASSAGE_PREFIX, QUERY_PREFIX, E5Embedder, passage_token_counter
from .evalset import parse_evalset
from .evaluate import LABELS, METHODS, run_all
from .keyword import load_records
from .index import COLLECTIONS, open_client, posts_hash, write_collection
from .preprocess import preprocess_all
from .results import post_vectors, related_posts
from .search import KEEP_TAGS, Searcher, related_path, write_bm25_tokens
from .verify import fetch_live_ids, missing_anchors
from .webexport import build_web_index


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
    if not posts:
        print(f"[실패] {blog['posts_dir']}에 블로그 글(.md)이 없습니다. .env의 POSTS_DIR 경로를 확인하세요.")
        return 1
    out = Path(config["data_dir"]) / "processed" / "posts.jsonl"
    write_jsonl(out, posts)

    total = {k: sum(p["removed"][k] for p in posts) for k in posts[0]["removed"]}
    chars = sorted(len(p["text"]) for p in posts)
    print(f"글 {len(posts)}개 -> {out}")
    print(f"제거: 코드 블록 {total['code_blocks']}, HTML 태그 {total['html_tags']}, Liquid {total['liquid']}")
    print(f"본문 길이(글자): 최소 {chars[0]}, 중간 {chars[len(chars) // 2]}, 최대 {chars[-1]}")
    return 0


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def chunk(config: dict) -> int:
    data = Path(config["data_dir"])
    posts = read_jsonl(data / "processed" / "posts.jsonl")
    count = passage_token_counter(config["models"]["small"]["repo"])
    max_tokens = config["chunking"]["max_tokens"]
    chunks = [c for p in posts for c in chunk_post(p, max_tokens=max_tokens, count_tokens=count)]
    out = data / "processed" / "chunks.jsonl"
    write_jsonl(out, chunks)

    tokens = sorted(c["token_count"] for c in chunks)
    pct = lambda q: tokens[int(q * (len(tokens) - 1))]
    print(f"글 {len(posts)}개 -> 청크 {len(chunks)}개 -> {out}")
    print(f"토큰 수: 최소 {tokens[0]}, 10% {pct(0.1)}, 중간 {pct(0.5)}, 90% {pct(0.9)}, 최대 {tokens[-1]} (한도 {max_tokens})")
    print(f"50토큰 미만 청크: {sum(t < 50 for t in tokens)}개")
    return 0


def write_related(data: Path, model: str, chunks: list[dict], vectors) -> None:
    """이것도 읽어보세요용: 글마다 가장 비슷한 글 10개를 미리 계산해 둔다."""
    related = related_posts(post_vectors([c["chunk_id"] for c in chunks], vectors), top_n=10)
    out = related_path(data, model)
    out.write_text(json.dumps(related, ensure_ascii=False), encoding="utf-8")
    top1 = sorted(r[0][1] for r in related.values())
    print(f"  글끼리 유사도 -> {out.name} (글마다 1위 유사도: 최소 {top1[0]:.3f}, 중간 {top1[len(top1) // 2]:.3f}, 최대 {top1[-1]:.3f})")


def index(config: dict, parts: list[str]) -> int:
    data = Path(config["data_dir"])
    posts = {p["post_id"]: p for p in read_jsonl(data / "processed" / "posts.jsonl")}
    chunks = read_jsonl(data / "processed" / "chunks.jsonl")
    texts = [c["text"] for c in chunks]
    models = config["models"]

    if "large" in parts:
        started = time.time()
        vectors = ollama.embed(texts, model=models["large"]["name"], base_url=config["ollama_url"])
        print(f"{models['large']['name']}: {vectors.shape[0]}개 x {vectors.shape[1]}차원, {time.time() - started:.0f}초")
        write_collection(open_client(data), COLLECTIONS["large"], chunks, posts, vectors, models["large"]["name"])
        write_related(data, "large", chunks, vectors)

    if "small" in parts:
        started = time.time()
        e5 = E5Embedder(models["small"]["repo"], models["small"]["onnx_file"], config["chunking"]["max_tokens"])
        vectors = e5.embed(texts, PASSAGE_PREFIX)
        print(f"{models['small']['repo']}: {vectors.shape[0]}개 x {vectors.shape[1]}차원, {time.time() - started:.0f}초")
        write_collection(open_client(data), COLLECTIONS["small"], chunks, posts, vectors, models["small"]["repo"])
        write_related(data, "small", chunks, vectors)

    if "bm25" in parts:
        started = time.time()
        write_bm25_tokens(data / "index" / "bm25_tokens.jsonl", chunks)
        print(f"BM25 형태소 분석: {len(chunks)}개, {time.time() - started:.0f}초")

    # 일부만 다시 만들 때도 나머지 기록은 유지한다
    out = data / "index" / "manifest.json"
    manifest = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    manifest.update({
        "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "rebuilt": parts,
        "posts": len(posts),
        "chunks": len(chunks),
        "models": {"large": models["large"]["name"], "small": f"{models['small']['repo']} ({models['small']['onnx_file']})"},
        "chunk_max_tokens": config["chunking"]["max_tokens"],
        "math_handling": "수식은 그대로 두고 use_math 글에서 $만 제거",
        "bm25_tags": sorted(KEEP_TAGS),
        "posts_hash": posts_hash(Path(config["blog"]["posts_dir"])),
    })
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"조건 기록: {out}")
    return 0


def search(config: dict, query: str, mode: str, model: str, k: int, show_chunks: bool) -> int:
    data = Path(config["data_dir"])
    posts = {p["post_id"]: p for p in read_jsonl(data / "processed" / "posts.jsonl")}
    searcher = Searcher(config)
    label = mode if mode == "bm25" else f"{mode}, {COLLECTIONS[model]}"
    print(f"[{label}] {query}")

    if show_chunks:
        for rank, (cid, score) in enumerate(searcher.search(query, mode, model, k), start=1):
            heading = " > ".join(searcher.chunks[cid]["heading_path"]) or "(첫머리)"
            print(f"{rank:2}. {score:.4f}  {cid}  {heading}")
        return 0

    site = config["blog"]["site_url"].rstrip("/")

    def line(rank, r):
        post = posts[r["post_id"]]
        link = site + post["url"] + (f"#{r['anchor']}" if r["anchor"] else "")
        sim = "" if r["similarity"] is None else f" (유사도 {r['similarity']:.3f})"
        heading = f" > {r['heading']}" if r["heading"] else ""
        return f"{rank:2}. {post['title']}{heading}{sim}\n    {link}"

    result = searcher.search_posts(query, mode, model)
    threshold = None if mode == "bm25" else config["results"]["threshold"][model]
    print(f"\n검색 결과" + (f" (유사도 {threshold} 이상)" if threshold is not None else ""))
    for rank, r in enumerate(result["main"][:k], start=1):
        print(line(rank, r))
    if not result["main"]:
        print("    (기준값을 넘는 글이 없습니다)")
    if result["more"]:
        print("\n검색 결과 더보기 (검색어와 관련도가 낮아 정확하지 않을 수 있습니다)")
        for rank, r in enumerate(result["more"], start=1):
            print(line(rank, r))
    if result["related"]:
        print(f"\n이것도 읽어보세요 ({posts[result['main'][0]['post_id']]['title']}와 비슷한 글)")
        for post_id, score in result["related"]:
            print(f"  - {posts[post_id]['title']} (유사도 {score:.3f})\n    {site + posts[post_id]['url']}")
    return 0


def answer_sources(config: dict, searcher: Searcher, posts: dict, question: str, model: str) -> list[dict]:
    """하이브리드 검색 상위 청크 -> 답변 근거 자료. 같은 소제목의 청크는 하나로 합친다."""
    sources = []
    for cid, _ in searcher.search(question, "hybrid", model, config["answer"]["sources"]):
        c = searcher.chunks[cid]
        post = posts[c["post_id"]]
        link = config["blog"]["site_url"].rstrip("/") + post["url"] + (f"#{c['anchor']}" if c["anchor"] else "")
        sources.append({"chunk_id": cid, "post_id": c["post_id"], "title": post["title"],
                        "heading": " > ".join(c["heading_path"]), "text": c["text"], "link": link})
    return merge_sources(sources)


def ask(config: dict, question: str, model: str, think: bool | None) -> int:
    data = Path(config["data_dir"])
    posts = {p["post_id"]: p for p in read_jsonl(data / "processed" / "posts.jsonl")}
    sources = answer_sources(config, Searcher(config), posts, question, model)

    generator = config["models"]["generator"]["name"]
    think = config["models"]["generator"].get("think", False) if think is None else think
    mode = ", 사고 모드" if think else ""
    print(f"[{generator}{mode}, 근거: 하이브리드 {COLLECTIONS[model]} 상위 {len(sources)}개] {question}\n")
    started, first, answer = time.time(), None, ""
    for piece in ollama.chat_stream(build_messages(question, sources), model=generator, base_url=config["ollama_url"],
                                    think=think):
        first = first or time.time()
        answer += piece
        print(piece, end="", flush=True)
    print(f"\n\n(첫 글자까지 {first - started:.1f}초, 전체 {time.time() - started:.1f}초)" if first else "")

    cited = cited_numbers(answer, len(sources))
    print("\n출처" + ("" if cited else " (답변이 인용한 자료 없음. 검색된 자료)"))
    for i, s in enumerate(sources, start=1):
        mark = "*" if i in cited else " "
        label = f"{s['title']} > {s['heading']}" if s["heading"] else s["title"]
        print(f" {mark}[{i}] {label}\n     {s['link']}")
    return 0


def verify_anchors(config: dict) -> int:
    data = Path(config["data_dir"]) / "processed"
    posts = read_jsonl(data / "posts.jsonl")
    chunks = read_jsonl(data / "chunks.jsonl")
    print(f"공개 페이지 {len(posts)}개에서 소제목 id를 받아 대조합니다 ({config['blog']['site_url']})")
    missing = missing_anchors(chunks, fetch_live_ids(posts, config["blog"]["site_url"]))
    checked = len({(c["post_id"], c["anchor"]) for c in chunks if c["anchor"] is not None})
    print(f"앵커 {checked}개 중 불일치 {len(missing)}개")
    for post_id, anchor in missing:
        print(f"  {post_id} #{anchor}")
    return 1 if missing else 0


EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"


def eval_convert(config: dict) -> int:
    rows = parse_evalset((EVAL_DIR / "평가셋.md").read_text(encoding="utf-8"))
    out = EVAL_DIR / "questions.jsonl"
    write_jsonl(out, rows)
    groups = [r["group"] for r in rows]
    print(f"질문 {len(rows)}개 -> {out} (HAE {groups.count('HAE')}, 그 외 {groups.count('other')}, 답 없음 {groups.count('unanswerable')})")

    # 정답 글 이름이 실제 글과 맞는지 확인한다 (파일명 오타, 글 삭제)
    known = {p["post_id"] for p in read_jsonl(Path(config["data_dir"]) / "processed" / "posts.jsonl")}
    unknown = [(r["id"], p) for r in rows for p in r["core"] + r["allowed"] if p not in known]
    for qid, post_id in unknown:
        print(f"  [없는 글] {qid}: {post_id}")
    print(f"정답 글 이름 확인: {'모두 있음' if not unknown else f'{len(unknown)}개 없음'}")
    return 1 if unknown else 0


def evaluate_cmd(config: dict, methods: list[str]) -> int:
    questions = read_jsonl(EVAL_DIR / "questions.jsonl")
    blog = config["blog"]
    records = load_records(Path(blog["posts_dir"]), baseurl=blog["baseurl"], permalink=blog["permalink"],
                           utc_offset=blog["utc_offset"])
    started = time.time()
    result = run_all(Searcher(config), records, questions, methods)
    manifest = json.loads((Path(config["data_dir"]) / "index" / "manifest.json").read_text(encoding="utf-8"))
    result["conditions"] = {
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        **{k: manifest[k] for k in ["posts", "chunks", "models", "chunk_max_tokens", "math_handling", "posts_hash"]},
    }
    out = EVAL_DIR / "results" / "retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"질문 {sum(q['group'] != 'unanswerable' for q in questions)}개, {time.time() - started:.0f}초 -> {out}")
    print(f"\n{'방식':<22}{'Recall@5 (HAE/그 외/전체)':<28}{'MRR@10 (HAE/그 외/전체)':<28}관련 글 적중률 (전체)")
    for m in methods:
        s = result["methods"][m]["summary"]
        three = lambda key: " / ".join(f"{s[g][key]:.3f}" for g in ["HAE", "other", "all"])
        print(f"{LABELS[m]:<20}{three('recall'):<28}{three('mrr'):<28}{s['all']['related']:.3f} ({s['all']['related_n']}문항)")
    print(f"\n{'방식':<22}질문 유형별 MRR@10 (K / P / N)")
    for m in methods:
        t = result["methods"][m]["by_type"]
        print(f"{LABELS[m]:<20}" + " / ".join(f"{t[k]['mrr']:.3f} ({t[k]['n']})" for k in ["K", "P", "N"]))
    return 0


def generate(config: dict, sources: list[dict], question: str) -> str:
    generator = config["models"]["generator"]
    pieces = ollama.chat_stream(build_messages(question, sources), model=generator["name"],
                                base_url=config["ollama_url"], think=generator.get("think", False))
    return "".join(pieces)


def eval_answers(config: dict, model: str, every: int, think: bool | None) -> int:
    """답 없는 질문 전부와 답 있는 질문 표본(every번째마다)에 답하게 해 채점표를 만든다."""
    if think is not None:
        config["models"]["generator"]["think"] = think
    think = config["models"]["generator"].get("think", False)
    questions = read_jsonl(EVAL_DIR / "questions.jsonl")
    answerable = [q for q in questions if q["group"] != "unanswerable"]
    sample = [q for q in questions if q["group"] == "unanswerable"] + answerable[::every]
    data = Path(config["data_dir"])
    posts = {p["post_id"]: p for p in read_jsonl(data / "processed" / "posts.jsonl")}
    searcher = Searcher(config)

    rows = []
    for q in sample:
        started = time.time()
        sources = answer_sources(config, searcher, posts, q["question"], model)
        answer = generate(config, sources, q["question"])
        rows.append({
            "id": q["id"], "group": q["group"], "question": q["question"], "answer": answer,
            "refused": is_refusal(answer), "cited": cited_numbers(answer, len(sources)),
            "core_in_sources": bool({s["post_id"] for s in sources} & set(q["core"])),
            "sources": [{k: s[k] for k in ["post_id", "title", "heading", "link"]} for s in sources],
            "seconds": round(time.time() - started, 1),
        })
        print(f"{q['id']} {'거절' if rows[-1]['refused'] else '답변'} ({rows[-1]['seconds']}초)")

    # 답변에는 블로그 글 내용이 들어가므로 data/(git 제외)에 둔다
    suffix = "_think" if think else ""
    out = data / "eval" / f"answers{suffix}.jsonl"
    write_jsonl(out, rows)
    sheet = data / "eval" / f"답변_채점표{suffix}.md"
    lines = ["# 답변 채점표", "",
             f"모델: {config['models']['generator']['name']}, 근거: 하이브리드 {COLLECTIONS[model]} 상위 "
             f"{config['answer']['sources']}개 (같은 소제목은 합침), 사고 모드 {'켬' if think else '끔'}", "",
             "채점 기준 (각 1~3점)", "- 근거 충실도: 3 출처에 있는 내용만, 2 사소한 덧붙임, 1 출처에 없는 내용을 지어냄",
             "- 답변 적합도: 3 질문에 직접 답함, 2 일부만, 1 엉뚱한 답이거나 답해야 하는데 거절", ""]
    for r in rows:
        lines += [f"## {r['id']} {r['question']}", "", r["answer"], "", "출처:"]
        lines += [f"- [{i}] {s['title']}" + (f" > {s['heading']}" if s["heading"] else "") + f" ({s['link']})"
                  for i, s in enumerate(r["sources"], start=1)]
        lines += ["", "- 근거 충실도: ", "- 답변 적합도: ", "- 메모: ", ""]
    sheet.write_text("\n".join(lines), encoding="utf-8")

    x = [r for r in rows if r["group"] == "unanswerable"]
    a = [r for r in rows if r["group"] != "unanswerable"]
    print(f"\n답 없는 질문 거절: {sum(r['refused'] for r in x)}/{len(x)}")
    print(f"답 있는 질문 잘못 거절: {sum(r['refused'] for r in a)}/{len(a)}, "
          f"핵심 정답 글이 근거에 포함: {sum(r['core_in_sources'] for r in a)}/{len(a)}")
    seconds = sorted(r["seconds"] for r in rows[1:])  # 첫 질문은 모델을 올리는 시간이 섞인다
    print(f"답변 시간(첫 질문 제외): 중간 {seconds[len(seconds) // 2]}초, 최대 {seconds[-1]}초")
    print(f"채점표 -> {sheet}")
    return 0


def export_web(config: dict) -> int:
    """블로그 검색 페이지가 받을 색인 -> data/web/ (블로그 저장소의 assets/data/semantic-search/로 복사)."""
    data = Path(config["data_dir"])
    posts = {p["post_id"]: p for p in read_jsonl(data / "processed" / "posts.jsonl")}
    chunks = read_jsonl(data / "processed" / "chunks.jsonl")
    tokens = {r["chunk_id"]: r["tokens"] for r in read_jsonl(data / "index" / "bm25_tokens.jsonl")}
    ids = [c["chunk_id"] for c in chunks]
    got = open_client(data).get_collection(COLLECTIONS["small"]).get(ids=ids, include=["embeddings"])
    order = {cid: i for i, cid in enumerate(got["ids"])}
    vectors = np.asarray(got["embeddings"], dtype=np.float32)[[order[c] for c in ids]]
    related = json.loads(related_path(data, "small").read_text(encoding="utf-8"))

    small, results = config["models"]["small"], config["results"]
    index, blob = build_web_index(
        chunks, posts, vectors, [tokens[c] for c in ids], related,
        settings={"threshold": results["threshold"]["small"], "related_threshold": results["related_threshold"]["small"],
                  "related_count": results["related_count"], "more_count": results["more_count"]},
        model={"repo": small["repo"], "file": small["onnx_file"], "query_prefix": QUERY_PREFIX},
    )
    out = data / "web"
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    (out / "index.json").write_text(text, encoding="utf-8")
    (out / "vectors.bin").write_bytes(blob)
    for name, raw in [("index.json", text.encode("utf-8")), ("vectors.bin", blob)]:
        print(f"{name}: {len(raw) / 1e6:.2f}MB (gzip {len(gzip.compress(raw)) / 1e6:.2f}MB)")
    print(f"글 {len(index['posts'])}개, 청크 {len(index['chunks'])}개, BM25 단어 {len(index['bm25']['terms'])}개 -> {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="blogsearch")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="실행 환경 점검")
    sub.add_parser("preprocess", help="블로그 글 전처리 -> data/processed/posts.jsonl")
    sub.add_parser("chunk", help="청킹 -> data/processed/chunks.jsonl")
    sub.add_parser("verify-anchors", help="청크의 소제목 앵커를 공개 블로그 페이지와 대조")
    p = sub.add_parser("index", help="청크 색인 (두 모델 임베딩 -> Chroma, BM25 형태소 분석)")
    p.add_argument("parts", nargs="*", choices=["large", "small", "bm25"], help="생략하면 전부")
    p = sub.add_parser("search", help="검색 (글 단위: 검색 결과, 더보기, 이것도 읽어보세요)")
    p.add_argument("query")
    p.add_argument("--mode", choices=["hybrid", "vector", "bm25", "web"], default="hybrid",
                   help="web: 블로그 검색 페이지와 같은 방식 (--model small과 함께)")
    p.add_argument("--model", choices=["large", "small"], default="large", help="large: bge-m3, small: e5-small")
    p.add_argument("-k", type=int, default=10, help="검색 결과에 보여줄 글 수")
    p.add_argument("--chunks", action="store_true", help="글로 묶기 전 청크 단위 결과 보기")
    p = sub.add_parser("ask", help="검색한 글을 근거로 로컬 LLM이 답변 (출처 링크 포함)")
    p.add_argument("question")
    p.add_argument("--model", choices=["large", "small"], default="large", help="근거 검색에 쓸 임베딩 모델")
    p.add_argument("--think", action=argparse.BooleanOptionalAction, default=None,
                   help="사고 모드 (느리지만 거절 판단이 나음. 생략하면 config.yaml 값)")
    sub.add_parser("eval-convert", help="평가셋 표(eval/평가셋.md) -> eval/questions.jsonl, 정답 글 이름 확인")
    p = sub.add_parser("evaluate", help="검색 방식 비교 (Recall@5, MRR@10, 관련 글 적중률) -> eval/results/retrieval.json")
    p.add_argument("methods", nargs="*", choices=list(METHODS), help="생략하면 전부")
    p = sub.add_parser("eval-answers", help="답변 표본 생성과 거절률 -> data/eval/답변_채점표.md")
    p.add_argument("--model", choices=["large", "small"], default="large", help="근거 검색에 쓸 임베딩 모델")
    p.add_argument("--every", type=int, default=5, help="답 있는 질문에서 몇 번째마다 뽑을지")
    p.add_argument("--think", action=argparse.BooleanOptionalAction, default=None, help="사고 모드 (생략하면 config.yaml 값)")
    sub.add_parser("export-web", help="블로그 검색 페이지용 색인 -> data/web/ (index.json, vectors.bin)")
    args = parser.parse_args()

    config = load_config()
    if args.command == "check":
        return check(config)
    if args.command == "preprocess":
        return preprocess(config)
    if args.command == "chunk":
        return chunk(config)
    if args.command == "index":
        return index(config, args.parts or ["large", "small", "bm25"])
    if args.command == "search":
        return search(config, args.query, args.mode, args.model, args.k, args.chunks)
    if args.command == "ask":
        return ask(config, args.question, args.model, args.think)
    if args.command == "verify-anchors":
        return verify_anchors(config)
    if args.command == "eval-convert":
        return eval_convert(config)
    if args.command == "eval-answers":
        return eval_answers(config, args.model, args.every, args.think)
    if args.command == "export-web":
        return export_web(config)
    if args.command == "evaluate":
        return evaluate_cmd(config, args.methods or list(METHODS))
    return 1


if __name__ == "__main__":
    sys.exit(main())
