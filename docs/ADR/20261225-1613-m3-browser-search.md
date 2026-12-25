---
adr_id: "20261225-1613-m3-browser-search"
status: "Accepted"
created_at: "2026-12-25"
author: "@dapin1490 (결정, 승인), Claude (구현, 작성)"
related_files:
  - "src/blogsearch/search.py"
  - "src/blogsearch/index.py"
  - "src/blogsearch/webexport.py"
  - "web/assets/js/semantic-search/search-core.js"
  - "web/assets/js/semantic-search/worker.js"
  - "web/assets/js/semantic-search/page.js"
  - "web/_tabs/semantic-search.md"
  - "web/test/parity.mjs"
  - "eval/results/검색_비교.md"
---

> M3(블로그 배포) 중 브라우저 검색을 만들며 정한 것을 모았습니다. 커밋 `d4beb47`부터 `824b6ce`까지의 작업에서 나왔습니다.

## 배경과 문제 (Context)
### 배경
- ADR 9에서 블로그에는 e5-small 하이브리드(벡터 + BM25)를 배포하기로 했다.
- 로컬 BM25는 질문과 문서를 Kiwi 형태소 분석기로 자른다. Kiwi 모델 파일은 약 105MB(`cong.mdl` 76MB 포함)다.
- 브라우저 검색은 로컬 평가와 같은 결과를 내야 평가 수치를 블로그 기능의 성능으로 말할 수 있다.

### 해결할 문제
- 브라우저에서 BM25 질문 토큰화를 어떻게 할 것인가?
- 로컬(Python)과 브라우저(JS)의 결과가 같다는 것을 어떻게 보장할 것인가?

## 최종 결정 (Decision)
- 영역: web, pipeline

| 항목 | 결정 | 근거 |
|---|---|---|
| 브라우저 BM25 | 색인은 로컬과 같은 Kiwi 결과를 쓰고, **질문만** 색인 어휘에서 가장 긴 단어부터 맞춰 자른다 (어휘 사전 방식). 어휘에 없는 글자(조사, 어미)는 건너뛴다 | 평가셋 50문항에서 Kiwi, 어휘 사전, 바이그램의 점수가 1문항 이내로 같았다. 어휘 사전 방식은 추가 다운로드가 없고 색인이 평가한 것과 같다 (사용자 선택) |
| 로컬 평가의 배포 방식 | `web` 모드(e5-small 하이브리드 + 어휘 사전 질문 토큰화)를 `search`와 `evaluate`에 둔다 | 블로그에 실제로 나가는 방식을 로컬에서 평가한다. Recall@5 0.930, MRR@10 0.868 |
| Chroma 탐색 폭 | HNSW `ef_search` 100에서 **500** | 기본값에서는 상위 50개가 정확 검색과 55문항 중 31~34문항에서 달랐고 실행마다 순위가 바뀌었다. 500이면 정확 검색과 같다. 브라우저는 정확 검색(청크 2,461개 전체와 코사인)을 한다 |
| 내보내기 형식 | `index.json`(글, 청크, BM25 idf와 출현 목록, 관련 글, 기준값)과 `vectors.bin`(float32) | gzip 기준 0.46MB, 3.47MB. 벡터를 양자화하지 않아 기준값과 평가 점수가 그대로 성립한다. BM25 idf는 rank_bm25가 계산한 값을 그대로 넣는다 |
| 결과 일치 검증 | `web/test/parity.mjs`: Node에서 transformers.js(e5-small `q8`)로 질문을 임베딩해 평가셋 50문항을 돌리고 Python `web` 방식과 상위 5개, 관련 글, 첫 정답 순위를 비교 | 50문항 모두 같았다. 규칙을 바꾸면 이 대조를 다시 돌린다 |
| JS 실행 환경 | `node:22-slim` 컨테이너 (`docker compose run --rm node`) | PC에 Node를 설치하지 않는다 (ADR 4의 Docker 우선 원칙) |
| 라이브러리와 모델 | `@huggingface/transformers` 4.3.2를 jsDelivr에서 받는다. 모델은 Hugging Face의 `Xenova/multilingual-e5-small` `onnx/model_quantized.onnx` | 로컬 평가와 같은 파일. 블로그 저장소에 118MB 파일을 두지 않는다 |
| 다운로드 용량 안내 | **약 170MB** | 실측: 모델 118.3MB, 토크나이저 17.1MB, ONNX Runtime wasm 26.9MB, 색인과 벡터 약 5.4MB (압축 전) |
| 다시 묻지 않기 | 브라우저 캐시(`transformers-cache`)에 모델 파일이 있으면 안내 없이 바로 준비 | 앱 안 브라우저에서 재방문 시 묻지 않고 1.5초 안에 검색됨을 확인 |
| 화면 구조 | `page.js`가 화면 골격을 만든다. 블로그 탭 파일과 개발용 페이지는 설정 값이 담긴 `<div id="ss-app">`만 둔다 | 같은 구조를 두 곳에 쓰지 않는다 |
| 블로그 탭 | 이름 "의미 검색", 아이콘 `fas fa-magnifying-glass`, 순서 5 (기존 탭 뒤) | 사용자 선택 (이름) |
| 블로그에 추가할 파일 | `_tabs/semantic-search.md`, `assets/js/semantic-search/`(JS 3개), `assets/data/semantic-search/`(색인 2개). 기존 파일은 고치지 않는다 | ADR 6 |

## 대안과 트레이드오프

| 옵션 | 장점 | 단점 | 선택 여부 |
|---|---|---|---|
| Kiwi를 브라우저에서 실행 (`kiwi-nlp` WASM) | 로컬과 완전히 같음 | 방문자가 e5 모델에 더해 약 105MB를 더 받음 | 미선택 |
| 바이그램 (글자 2개씩) | 형태소 분석이 전혀 필요 없음 | 색인이 로컬(Kiwi)과 달라지고 파일이 커짐 | 미선택 |
| 어휘 사전 방식 | 추가 다운로드 없음, 색인은 평가한 것과 같음 | 질문 토큰화가 Kiwi와 조금 다름 (MRR 0.873에서 0.868) | **선택** |
| Python도 HNSW 기본값 유지, 브라우저만 정확 검색 | 설정 변경 없음 | 로컬 평가와 블로그 결과가 달라지고 평가 수치가 실행마다 흔들림 | 미선택 |
| 벡터를 int8로 줄여 내보내기 | 파일 약 1MB | 유사도가 바뀌어 기준값과 평가 수치를 다시 맞춰야 함. 모델 118MB에 비해 절약이 작음 | 미선택 |

## 기대 효과와 리스크 (Consequences)
### 기대 효과
- 평가 문서의 "블로그 배포" 수치가 실제 블로그 검색의 성능이다.
- 글을 읽는 방문자는 아무것도 받지 않는다. 의미 검색 페이지에서도 동의한 사람만 받는다.

### 리스크 및 대응
- 리스크: Hugging Face의 모델 파일(`main`)이 바뀌면 질문 임베딩이 문서 벡터와 어긋날 수 있다.
- 대응: 블로그 결과가 이상하면 `parity.mjs`로 확인한다. 필요하면 모델 리비전을 고정한다 (로컬과 브라우저 모두).
- 리스크: 블로그에 새 글을 올리면 `index.json`, `vectors.bin`이 오래된다.
- 대응: 색인을 다시 만든 뒤 `export-web`으로 다시 내보내 블로그에 복사한다 (README).
- 리스크: 모바일 기기에서는 170MB 다운로드와 메모리가 부담이 될 수 있다.
- 대응: 받기 전에 동의를 받는다. 실제 휴대폰 확인은 배포 후 사용자가 한다.

## 미해결 이슈
- [x] 블로그 저장소에 파일 추가, 로컬 Jekyll 미리보기, 배포 (2026-12-25, 블로그 `9d12152`)
- [x] 실제 휴대폰에서 다운로드와 검색 확인 (사용자, 2026-12-25)
- [ ] 모델 리비전 고정 여부

## 변경 이력
| 버전 | 날짜 | 변경 내용 | 작성자 |
|---|---|---|---|
| v1.0 | `2026-12-25` | 최초 작성 | Claude |
