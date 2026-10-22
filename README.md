# blog-semantic-search

Jekyll Chirpy 테마 블로그([새틴바우어](https://dapin1490.github.io/satinbower))에 의미 검색과 RAG 질의응답을 붙이는 프로젝트입니다.

현재 블로그 검색은 글자가 일치하는 글을 최신순으로 보여줍니다. 이 프로젝트는 임베딩 기반 의미 검색을 만들고, 기존 검색과의 차이를 평가셋과 지표(Recall@5, MRR)로 비교합니다.

> 상태: 1단계(로컬 RAG) 구현 중. 정식 릴리스 전까지 비공개 저장소입니다.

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
| [eval/평가셋.md](eval/평가셋.md) | 검색 평가셋 (HAE 35, 그 외 15, 답 없는 질문 5) |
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

### 4. 테스트

```
docker compose run --rm test
```

## 라이선스

[MIT License](LICENSE). 색인 대상인 블로그 글은 이 저장소에 포함하지 않습니다.
