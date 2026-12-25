// search-core.js 단위 테스트. Python 테스트(tests/test_keyword.py, test_search.py, test_results.py,
// test_webexport.py)와 같은 예제를 쓴다.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  bm25Scores, bm25Search, cosineAll, groupByPost, keywordSearch, literalMatch, pickRelated, rrf,
  splitByThreshold, vectorSearch, vocabTokenize,
} from '../assets/js/semantic-search/search-core.js';

// --- 기존 블로그 검색 ---

test('모든 단어가 한 필드에 있어야 일치', () => {
  assert.ok(literalMatch('공정능력지수 Cpk 계산 예시', 'cpk 계산'));
  assert.ok(!literalMatch('공정능력지수 Cpk 예시', 'cpk 계산'));
  assert.ok(literalMatch('SQLAlchemy', 'alchemy'));
  assert.ok(!literalMatch('', 'a'));
  assert.ok(literalMatch('a b', 'a  b')); // 빈 단어는 항상 들어 있다고 본다 (원본 동작)
});

const RECORDS = [
  { id: 'new', title: 'MES 3일차', url: '/p/new/', categories: 'HAE', tags: '', date: '2026', snippet: '', content: 'BOM 설명' },
  { id: 'mid', title: '품질', url: '/p/mid/', categories: 'HAE', tags: 'BOM', date: '2025', snippet: '', content: '관리도' },
  { id: 'old', title: '옛 글', url: '/p/old/', categories: 'IT', tags: '', date: '2024', snippet: '', content: 'BOM 관리' },
];
const ids = (records) => records.map((r) => r.id);

test('search.json 순서 그대로, 한 필드 안에서 일치, 개수 제한', () => {
  assert.deepEqual(ids(keywordSearch(RECORDS, 'bom')), ['new', 'mid', 'old']);
  assert.deepEqual(ids(keywordSearch(RECORDS, 'bom 관리')), ['old']);
  assert.deepEqual(ids(keywordSearch(RECORDS, 'bom', 2)), ['new', 'mid']);
  assert.deepEqual(keywordSearch(RECORDS, ''), []);
});

// --- 질문 토큰화 ---

const TERMS = Object.fromEntries(['bom', '컨테이너', '현대', '현대오토에버', '코딩', '테스트', 's', 'prodis', '5060'].map((t) => [t, 0]));

test('색인 어휘에서 가장 긴 단어부터, 모르는 글자는 건너뜀', () => {
  assert.deepEqual(vocabTokenize('현대오토에버 코딩테스트 봐?', TERMS), ['현대오토에버', '코딩', '테스트']);
  assert.deepEqual(vocabTokenize('BOM이 뭐야', TERMS), ['bom']);
  assert.deepEqual(vocabTokenize('컨테이너에서', TERMS), ['컨테이너']);
  assert.deepEqual(vocabTokenize('S-Prodis RTX5060', TERMS), ['s', 'prodis', '5060']);
  assert.deepEqual(vocabTokenize('', TERMS), []);
});

test('Object 기본 속성 이름은 어휘로 보지 않는다', () => {
  assert.deepEqual(vocabTokenize('constructor', TERMS), ['s']);
});

// --- BM25: rank_bm25 값 (Python으로 계산해 고정) ---

const BM25 = {
  k1: 1.5, b: 0.75, avgdl: 7 / 3, doc_len: [2, 3, 2],
  terms: {
    mes: [0.07662384356489861, [0, 1, 1, 1]],
    도입: [0.5108256237659907, [0, 1]],
    설치: [0.5108256237659907, [1, 2]],
    머신: [0.5108256237659907, [2, 1]],
    비전: [0.5108256237659907, [2, 1]],
  },
};

test('BM25 점수가 rank_bm25와 같다', () => {
  const scores = bm25Scores(BM25, ['설치', 'mes'], 3);
  const expected = [0.08188807709225805, 0.7362645199518454, 0];
  scores.forEach((s, i) => assert.ok(Math.abs(s - expected[i]) < 1e-12));
});

test('BM25 검색은 0점 청크를 뺀다', () => {
  assert.deepEqual(bm25Search(BM25, ['설치', 'mes'], 3, 3).map(([i]) => i), [1, 0]);
  assert.deepEqual(bm25Search(BM25, ['없는말'], 3, 3), []);
});

// --- 벡터, RRF ---

test('코사인 유사도와 정확 검색 순위', () => {
  const vectors = new Float32Array([1, 0, 0, 1, 1, 1]);
  const sims = cosineAll(vectors, 2, new Float32Array([1, 0]));
  assert.ok(Math.abs(sims[2] - Math.SQRT1_2) < 1e-7);
  assert.deepEqual(vectorSearch(sims, 2).map(([i]) => i), [0, 2]);
});

test('RRF: 두 방식에서 모두 위에 있으면 앞선다', () => {
  const fused = rrf([['a', 'b', 'c'], ['b', 'c', 'a']]);
  assert.equal(fused[0][0], 'b');
  assert.ok(Math.abs(fused[0][1] - (1 / 62 + 1 / 61)) < 1e-12);
});

// --- 결과 화면 ---

const CHUNKS = [[0, '', ''], [0, '설치', '설치'], [1, '개요', '개요']];

test('같은 글의 청크는 하나로, 먼저 나온 청크의 소제목', () => {
  const posts = groupByPost([[1, 0.9], [2, 0.8], [0, 0.7]], CHUNKS, [0.5, 0.6, 0.4]);
  assert.deepEqual(posts.map((p) => [p.post, p.anchor, p.similarity, p.matchedChunks]), [[0, '설치', 0.6, 2], [1, '개요', 0.4, 1]]);
  const [main, more] = splitByThreshold(posts, 0.5);
  assert.deepEqual([main.map((p) => p.post), more.map((p) => p.post)], [[0], [1]]);
});

test('이것도 읽어보세요: 검색 결과에 나온 글과 기준값 아래는 뺀다', () => {
  const related = [[[1, 0.95], [2, 0.94], [3, 0.80]]];
  assert.deepEqual(pickRelated(related, [{ post: 0 }, { post: 1 }], 3, 0.93), [[2, 0.94]]);
  assert.deepEqual(pickRelated(related, [], 3, 0.93), []);
});
