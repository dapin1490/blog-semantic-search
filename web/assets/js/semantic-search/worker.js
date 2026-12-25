// 의미 검색 Web Worker: 모델과 색인을 받고 검색한다. 화면이 멈추지 않도록 페이지와 다른 스레드에서 돈다 (ADR 6).
// 메시지: init {indexUrl, vectorsUrl} -> progress..., ready | search {id, query} -> result {id, ...}
import { env, pipeline } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

import { longestTerm, semanticSearch } from './search-core.js';

env.allowLocalModels = false;

let state = null;

async function fetchWithProgress(url, name, report) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  const total = Number(response.headers.get('content-length')) || 0;
  const reader = response.body.getReader();
  const parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    report(name, loaded, total);
  }
  return new Blob(parts).arrayBuffer();
}

async function init({ indexUrl, vectorsUrl }) {
  const files = {};
  const report = (file, loaded, total) => {
    files[file] = { loaded, total };
    postMessage({ type: 'progress', files });
  };
  const [indexBuffer, vectorsBuffer] = await Promise.all([
    fetchWithProgress(indexUrl, '색인', report),
    fetchWithProgress(vectorsUrl, '문서 벡터', report),
  ]);
  const index = JSON.parse(new TextDecoder().decode(indexBuffer));
  const extractor = await pipeline('feature-extraction', index.model.repo, {
    dtype: 'q8', // onnx/model_quantized.onnx: 로컬 평가와 같은 파일
    progress_callback: (p) => {
      if (p.status === 'progress') report(p.file, p.loaded, p.total);
    },
  });
  state = { index, vectors: new Float32Array(vectorsBuffer), extractor, longest: longestTerm(index.bm25.terms) };
  postMessage({ type: 'ready' });
}

async function search({ id, query }) {
  const { index, vectors, extractor, longest } = state;
  const output = await extractor(index.model.query_prefix + query, { pooling: 'mean', normalize: true });
  const result = semanticSearch(index, vectors, output.data, query, longest);
  const post = (i) => ({ title: index.posts[i][0], url: index.posts[i][1] });
  const hit = (r) => ({ ...post(r.post), anchor: r.anchor, heading: r.heading, similarity: r.similarity });
  postMessage({
    type: 'result',
    id,
    query,
    main: result.main.map(hit),
    more: result.more.map(hit),
    related: result.related.map(([p, s]) => ({ ...post(p), similarity: s })),
  });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') await init(data);
    if (data.type === 'search') await search(data);
  } catch (error) {
    postMessage({ type: 'error', message: String(error?.message ?? error) });
  }
};
