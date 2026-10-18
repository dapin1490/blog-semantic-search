# blog-semantic-search

Jekyll Chirpy 테마 블로그([새틴바우어](https://dapin1490.github.io))에 의미 검색과 RAG 질의응답을 붙이는 프로젝트입니다.

현재 블로그 검색은 글자가 일치하는 글을 최신순으로 보여줍니다. 이 프로젝트는 임베딩 기반 의미 검색을 만들고, 기존 검색과의 차이를 평가셋과 지표(Recall@5, MRR)로 비교합니다.

> 상태: 기획 단계. 정식 릴리스 전까지 비공개 저장소입니다.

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

구현 전입니다. 실행 환경은 Ollama(네이티브)와 Docker 컨테이너(Python 파이프라인)로 구성할 예정입니다([ADR 4](docs/ADR/20261013-0004-runtime-docker-native-ollama.md)).

## 라이선스

[MIT License](LICENSE). 색인 대상인 블로그 글은 이 저장소에 포함하지 않습니다.
