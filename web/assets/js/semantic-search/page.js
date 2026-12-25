// 의미 검색 페이지: 왼쪽 기존 키워드 검색, 오른쪽 의미 검색 (ADR 6).
// 모델은 방문자가 검색창을 누르거나 검색할 때, 용량 안내에 동의한 뒤에만 받는다. 이미 받았으면 묻지 않는다.
import { keywordSearch } from './search-core.js';

const app = document.getElementById('ss-app');
const config = app.dataset;

document.head.append(Object.assign(document.createElement('style'), { textContent: `
  .ss-form { display: flex; gap: .5rem; margin-bottom: .5rem; }
  .ss-form button { flex-shrink: 0; white-space: nowrap; }
  .ss-columns { display: grid; grid-template-columns: 1fr 1fr; gap: 2rem; margin-top: 1.5rem; }
  .ss-columns[hidden] { display: none; }
  @media (max-width: 767px) { .ss-columns { grid-template-columns: 1fr; } }
  .ss-heading { font-size: 1.15rem; margin: 0 0 .75rem; }
  .ss-list { padding-left: 1.25rem; }
  .ss-list li { margin-bottom: .6rem; }
  .ss-meta { font-size: .85rem; color: var(--text-muted-color, #6c757d); }
  .ss-status progress { width: 100%; }
  #ss-more summary { cursor: pointer; margin: .5rem 0; }
` }));

// 화면 골격. 블로그 탭 파일과 개발용 페이지가 같은 구조를 쓰도록 여기서 만든다
app.innerHTML = `
<form id="ss-form" class="ss-form" role="search">
  <input id="ss-query" type="search" class="form-control" placeholder="검색어나 질문을 입력하세요" aria-label="검색어" autocomplete="off">
  <button type="submit" class="btn btn-primary">검색</button>
</form>
<p class="ss-meta">왼쪽은 블로그의 기존 검색(글자가 모두 들어 있는 글, 최신순), 오른쪽은 의미 검색(뜻이 가까운 글, 관련도순)입니다.</p>
<div id="ss-results" class="ss-columns" hidden>
  <section>
    <h2 class="ss-heading">키워드 검색</h2>
    <ol id="ss-keyword-results" class="ss-list"></ol>
    <p id="ss-keyword-empty" class="ss-meta" hidden>검색어가 모두 들어 있는 글이 없습니다.</p>
  </section>
  <section>
    <h2 class="ss-heading">의미 검색</h2>
    <div id="ss-status" class="ss-status"></div>
    <ol id="ss-semantic-results" class="ss-list"></ol>
    <p id="ss-semantic-empty" class="ss-meta" hidden>관련도가 충분히 높은 글이 없습니다. 아래 더보기를 확인해 보세요.</p>
    <details id="ss-more" hidden>
      <summary title="검색어와 관련도가 낮아 정확하지 않을 수 있습니다">검색 결과 더보기</summary>
      <p class="ss-meta">검색어와 관련도가 낮아 정확하지 않을 수 있습니다.</p>
      <ol id="ss-more-results" class="ss-list"></ol>
    </details>
    <div id="ss-related" hidden>
      <h3 class="ss-heading">이것도 읽어보세요</h3>
      <ul id="ss-related-results" class="ss-list"></ul>
    </div>
  </section>
</div>`;

const $ = (id) => document.getElementById(id);
const form = $('ss-form');
const input = $('ss-query');
const status = $('ss-status');

const MODEL_CACHE = 'transformers-cache';
const MODEL_FILE = 'https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx';

let keywordRecords = null;
let worker = null;
let semanticState = 'idle'; // idle, asking, loading, ready, error
let pendingQuery = null;
let searchId = 0;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

function setStatus(...children) {
  status.replaceChildren(...children);
}

// --- 왼쪽: 기존 키워드 검색 ---

async function runKeyword(query) {
  keywordRecords ??= await fetch(config.searchJson).then((r) => r.json());
  const found = keywordSearch(keywordRecords, query);
  $('ss-keyword-results').replaceChildren(
    ...found.map((r) => el('li', {}, el('a', { href: r.url, textContent: r.title }),
      el('span', { className: 'ss-meta', textContent: ` ${r.date.slice(0, 10)}` }))),
  );
  $('ss-keyword-empty').hidden = found.length > 0;
}

// --- 오른쪽: 의미 검색 ---

async function modelCached() {
  try {
    const cache = await caches.open(MODEL_CACHE);
    return Boolean(await cache.match(MODEL_FILE));
  } catch {
    return false;
  }
}

async function prepareSemantic() {
  if (semanticState !== 'idle') return;
  if (await modelCached()) {
    startDownload();
    return;
  }
  semanticState = 'asking';
  setStatus(
    el('p', { textContent: `의미 검색을 쓰려면 검색 모델과 색인 약 ${config.downloadMb}MB를 처음 한 번 내려받습니다. `
      + '모바일 데이터를 쓰고 있다면 요금이 발생할 수 있습니다.' }),
    el('button', { type: 'button', className: 'btn btn-sm btn-primary me-2', textContent: '내려받기', onclick: startDownload }),
    el('button', { type: 'button', className: 'btn btn-sm btn-outline-secondary', textContent: '나중에', onclick: declineDownload }),
  );
}

function declineDownload() {
  semanticState = 'idle';
  pendingQuery = null;
  setStatus(el('p', { textContent: '의미 검색은 모델을 내려받은 뒤 쓸 수 있습니다. 키워드 검색은 그대로 쓸 수 있습니다.' }));
}

function startDownload() {
  semanticState = 'loading';
  setStatus(el('p', { textContent: '검색 모델을 내려받는 중입니다. 처음 한 번만 받습니다.' }), el('progress', { id: 'ss-progress', max: 1, value: 0 }));
  worker = new Worker(config.workerUrl, { type: 'module' });
  worker.onmessage = onWorkerMessage;
  // worker 안의 상대 주소는 worker 파일 기준으로 풀리므로 페이지 기준 절대 주소로 넘긴다
  const absolute = (url) => new URL(url, location.href).href;
  worker.postMessage({ type: 'init', indexUrl: absolute(config.indexUrl), vectorsUrl: absolute(config.vectorsUrl) });
}

function onWorkerMessage({ data }) {
  if (data.type === 'progress') {
    const files = Object.values(data.files);
    const loaded = files.reduce((sum, f) => sum + f.loaded, 0);
    const total = files.reduce((sum, f) => sum + (f.total || f.loaded), 0);
    const bar = $('ss-progress');
    if (bar && total) {
      bar.value = loaded / total;
      bar.title = `${(loaded / 1e6).toFixed(0)}MB / ${(total / 1e6).toFixed(0)}MB`;
    }
  } else if (data.type === 'ready') {
    semanticState = 'ready';
    setStatus();
    if (pendingQuery) runSemantic(pendingQuery);
  } else if (data.type === 'result') {
    if (data.id === searchId) renderSemantic(data);
  } else if (data.type === 'error') {
    semanticState = 'error';
    setStatus(el('p', { className: 'text-danger', textContent: `의미 검색을 준비하지 못했습니다: ${data.message}` }));
  }
}

function runSemantic(query) {
  pendingQuery = null;
  searchId += 1;
  worker.postMessage({ type: 'search', id: searchId, query });
}

function hitItem(hit) {
  const href = hit.url + (hit.anchor ? `#${hit.anchor}` : '');
  return el('li', { title: `유사도 ${hit.similarity.toFixed(3)}` },
    el('a', { href, textContent: hit.title }),
    hit.heading ? el('div', { className: 'ss-meta', textContent: hit.heading }) : null);
}

function renderSemantic({ main, more, related }) {
  $('ss-semantic-results').replaceChildren(...main.map(hitItem));
  $('ss-semantic-empty').hidden = main.length > 0;
  // 기준값을 넘는 결과가 없어도 더보기 버튼은 보여준다 (ADR 6)
  $('ss-more').hidden = false;
  $('ss-more').open = false;
  $('ss-more-results').replaceChildren(...more.map(hitItem));
  $('ss-related').hidden = related.length === 0;
  $('ss-related-results').replaceChildren(...related.map((r) => el('li', {}, el('a', { href: r.url, textContent: r.title }))));
}

// --- 입력 ---

input.addEventListener('focus', prepareSemantic, { once: true });

form.addEventListener('submit', (event) => {
  event.preventDefault();
  const query = input.value.trim();
  if (!query) return;
  $('ss-results').hidden = false;
  history.replaceState(null, '', `?q=${encodeURIComponent(query)}`);
  runKeyword(query);
  if (semanticState === 'ready') {
    runSemantic(query);
  } else {
    pendingQuery = query;
    if (semanticState === 'idle') prepareSemantic();
  }
});

const shared = new URLSearchParams(location.search).get('q');
if (shared) {
  input.value = shared;
  form.requestSubmit();
}
