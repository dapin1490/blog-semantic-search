# blog-semantic-search

Jekyll Chirpy 테마 블로그([새틴바우어](https://dapin1490.github.io/satinbower))에 의미 검색과 RAG 질의응답을 붙이는 프로젝트입니다.

현재 블로그 검색은 글자가 일치하는 글을 최신순으로 보여줍니다. 이 프로젝트는 임베딩 기반 의미 검색을 만들고, 기존 검색과의 차이를 평가셋과 지표(Recall@5, MRR)로 비교합니다.

> 상태: 2단계(평가) 완료, 3단계(블로그 배포) 준비 중. 정식 릴리스 전까지 비공개 저장소입니다.

---

## 범위

| 단계 | 내용 |
|---|---|
| 1. 로컬 RAG | 전처리, 청킹, 임베딩, 벡터 DB, 하이브리드 검색, 로컬 LLM 답변(출처 링크 포함) |
| 2. 평가 | 키워드, BM25, 벡터, 하이브리드 검색을 같은 평가셋으로 비교 |
| 3. 블로그 배포 | 기존 검색창과 별도로 의미 검색 페이지를 추가해 두 방식을 나란히 비교 |
| 4. 지식그래프 | 보류. 3단계 완료 후 재검토 |

진행 상태는 [docs/TODO.md](docs/TODO.md)를 봅니다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/기획.md](docs/기획.md) | 기획과 설계안 (계속 갱신하는 문서) |
| [docs/ADR/](docs/ADR/) | 주요 결정과 그 경위 |
| [docs/TODO.md](docs/TODO.md) | 마일스톤 |
| [docs/collaborate_convention.md](docs/collaborate_convention.md) | 커밋, 브랜치, ADR 규칙 |
| [docs/notes/RAG_개념_정리.md](docs/notes/RAG_개념_정리.md) | RAG, 벡터 DB, 지식그래프 개념과 평가 지표 |
| [docs/notes/M1_학습_가이드.md](docs/notes/M1_학습_가이드.md) | 코드 구조를 데이터 흐름 순서로 따라가는 학습 순서와 실습 |
| [docs/notes/필기/](docs/notes/필기/) | 학습하며 직접 쓴 필기 (복습 날짜별 파일) |
| [eval/평가셋.md](eval/평가셋.md) | 검색 평가셋 (HAE 35, 그 외 15, 답 없는 질문 5) |
| [eval/results/검색_비교.md](eval/results/검색_비교.md) | 2단계 평가 결과 (기존 검색, BM25, 벡터, 하이브리드 비교) |
| [AGENTS.md](AGENTS.md) | 코딩 에이전트 작업 규칙 |

## 실행 방법

Ollama는 PC에 직접 설치해 GPU를 쓰고, Python 파이프라인은 Docker 컨테이너에서 돌립니다([ADR 4](docs/ADR/20261013-0004-runtime-docker-native-ollama.md)).

### 준비물

- Docker와 Docker Compose (v2 이상)
- [Ollama](https://ollama.com) (PC에 직접 설치)
- 색인할 Chirpy 블로그 저장소 (이 저장소와 같은 폴더에 있다고 가정)

### 1. Ollama를 컨테이너에서 접속할 수 있게 설정

Ollama는 기본적으로 같은 PC(`127.0.0.1`)에서 오는 요청만 받습니다. 컨테이너는 네트워크상 다른 컴퓨터로 취급되므로 다음 설정이 필요합니다. 자세한 절차는 블로그 글 [도커로 ollama MCP 연결하기](https://dapin1490.github.io/satinbower/posts/it-ollama-mcp/)의 1~3단계에 있습니다.

1. 시스템 환경 변수 `OLLAMA_HOST=0.0.0.0:11434`를 설정하고 Ollama를 다시 시작합니다.
2. Windows 방화벽에서 11434 포트의 인바운드를 **Docker/WSL 대역에만** 허용합니다. 이 규칙이 없으면 같은 네트워크(LAN)의 다른 기기도 Ollama에 접속할 수 있습니다.
3. Docker/WSL 대역이 바뀌어 접속이 안 되면 같은 글의 6단계대로 규칙을 갱신합니다.

### 2. 모델 받기

```
ollama pull bge-m3      # 임베딩 (약 1.2GB)
ollama pull qwen3:8b    # 답변 생성 (약 5.2GB)
```

브라우저 배포용 `multilingual-e5-small`은 처음 실행할 때 컨테이너가 Hugging Face에서 받아 Docker 볼륨(`model-cache`)에 저장합니다.

### 3. 빌드와 환경 점검

```
docker compose build
docker compose run --rm app check
```

정상이면 다음처럼 나옵니다.

```
[OK] 블로그 글: /data/posts 에서 207개
[OK] Ollama 접속: http://host.docker.internal:11434
[OK] 임베딩 모델 bge-m3: 있음
```

- 블로그 저장소가 `../satinbower`가 아니면 `.env` 파일에 `POSTS_DIR=<블로그 저장소>/_posts`를 적습니다.
- 블로그 글 폴더는 읽기 전용으로 연결되므로 이 저장소의 어떤 명령도 블로그 글을 바꾸지 않습니다.
- Ollama 주소가 다르면 `.env`에 `OLLAMA_URL`을 적습니다.

### 4. 색인 만들기

블로그 글을 가공해 `data/`에 저장합니다. `data/`에는 블로그 원문이 들어가므로 git에서 제외됩니다.

```
docker compose run --rm app preprocess       # 전처리 -> data/processed/posts.jsonl
docker compose run --rm app chunk            # 청킹 -> data/processed/chunks.jsonl
docker compose run --rm app index            # 임베딩(bge-m3, e5-small), BM25 -> data/index/
docker compose run --rm app verify-anchors   # (선택) 소제목 링크를 공개 블로그 페이지와 대조
```

- `index`는 두 모델 임베딩에 몇 분 걸립니다. 일부만 다시 만들 때는 `index bm25`, `index large`, `index small`처럼 고릅니다.
- 블로그에 새 글을 올린 뒤에는 네 명령을 다시 실행합니다. 색인 조건과 원본 해시는 `data/index/manifest.json`에 남습니다.

### 5. 검색과 질문

```
docker compose run --rm app search "설비 예측정비 도입 순서"
docker compose run --rm app search "코딩테스트 준비" --mode bm25
docker compose run --rm app search "코딩테스트 준비" --mode vector --model small
docker compose run --rm app ask "현대오토에버 모빌리티 스쿨 들어가려면 코딩테스트 봐?"
docker compose run --rm app ask "g peak peak-to-peak 변환" --think
```

- `search`는 블로그 화면 구성대로 검색 결과, 검색 결과 더보기, 이것도 읽어보세요를 보여줍니다([ADR 6](docs/ADR/20261019-0006-blog-integration-and-result-ui.md)). 결과마다 일치한 소제목으로 가는 링크가 붙습니다.
    - `--mode`: `hybrid`(기본), `vector`, `bm25`
    - `--model`: `large`(bge-m3, 기본), `small`(e5-small, 블로그 배포용)
    - `--chunks`: 글로 묶기 전 청크 단위 결과
- `ask`는 하이브리드 검색 상위 5개 청크를 근거로 `qwen3:8b`가 답하고 출처 링크를 붙입니다. 로컬 전용이며 블로그에는 배포하지 않습니다.
    - `--think`: 사고 모드. 답변이 약 12초로 느려지지만 블로그에 없는 내용을 지어내거나 짧은 검색어를 거절하는 일이 줄었습니다 ([ADR 9](docs/ADR/20261225-1552-m2-evaluation-decisions.md)).
- 기준값과 개수는 `config.yaml`의 `results`에서 바꿉니다. 기준값은 2단계 평가로 정했습니다.

### 6. 평가

```
docker compose run --rm app eval-convert     # 평가셋 표 -> eval/questions.jsonl
docker compose run --rm app evaluate         # 검색 방식 비교 -> eval/results/retrieval.json
docker compose run --rm app eval-answers     # 답변 표본과 거절률 -> data/eval/답변_채점표.md
```

- `evaluate`는 기존 블로그 검색(재현), BM25, 벡터와 하이브리드(두 모델)의 Recall@5, MRR@10, 관련 글 적중률을 계산합니다. 결과 해석은 [검색 비교 결과](eval/results/검색_비교.md)에 있습니다.
- `eval-answers`의 답변에는 블로그 글 내용이 들어가므로 git에서 제외된 `data/eval/`에 저장합니다. `--think`로 사고 모드를 켜고 비교합니다.

### 7. 블로그 검색 페이지

블로그에는 e5-small 하이브리드 검색을 브라우저에서 돌리는 페이지를 새 파일로만 추가합니다 ([ADR 10](docs/ADR/20261225-1613-m3-browser-search.md)). 코드는 `web/`에 있습니다.

```
docker compose run --rm app export-web          # 브라우저용 색인 -> data/web/ (index.json, vectors.bin)
docker compose run --rm node npm install        # 처음 한 번 (PC에 Node를 설치하지 않음)
docker compose run --rm node npm test           # JS 단위 테스트
docker compose run --rm node node test/parity.mjs   # 평가셋 50문항으로 Python 결과와 대조
```

- `parity.mjs`는 `evaluate`를 먼저 돌려 둔 `eval/results/retrieval.json`의 `web` 방식과 비교합니다. 검색 규칙을 바꾸면 다시 돌립니다.
- 저장소 안에서 화면을 확인하려면 저장소 폴더에서 `python -m http.server 8765`를 띄우고 `http://localhost:8765/web/dev/index.html`을 엽니다 (`data/search.json`에 블로그의 search.json을 받아 두어야 왼쪽 키워드 검색이 됩니다).
- 블로그에 반영할 때는 아래 파일을 블로그 저장소에 복사하고, 블로그의 로컬 Jekyll로 확인한 뒤 블로그 저장소에서 커밋합니다. 블로그에 새 글을 올린 뒤에는 색인을 다시 만들고(4절) `export-web`부터 다시 합니다.

| 이 저장소 | 블로그 저장소 |
|---|---|
| `web/_tabs/semantic-search.md` | `_tabs/semantic-search.md` |
| `web/assets/js/semantic-search/*.js` | `assets/js/semantic-search/` |
| `data/web/index.json`, `data/web/vectors.bin` | `assets/data/semantic-search/` |

### 8. 테스트

```
docker compose run --rm test
```

## 라이선스

[MIT License](LICENSE). 색인 대상인 블로그 글은 이 저장소에 포함하지 않습니다.
