// 블로그 의미 검색의 계산 부분 (화면, 모델과 무관한 순수 함수).
// Python 쪽(src/blogsearch)과 규칙이 같아야 한다. 대응하는 함수를 주석에 적는다.

// --- 기존 블로그 검색: Simple-Jekyll-Search 1.10.0 (keyword.py) ---------------------

export const KEYWORD_FIELDS = ['title', 'url', 'categories', 'tags', 'date', 'snippet', 'content'];
export const KEYWORD_LIMIT = 10;

// 검색어를 공백으로 나눈 단어가 모두 들어 있으면 일치 (대소문자 무시, 부분 문자열)
export function literalMatch(value, query) {
  if (!value) return false;
  const text = String(value).trim().toLowerCase();
  return query.trim().toLowerCase().split(' ').every((word) => text.includes(word));
}

// search.json 순서(최신 글부터) 그대로, 한 필드라도 일치하면 결과에 넣는다
export function keywordSearch(records, query, limit = KEYWORD_LIMIT) {
  if (!query) return [];
  const found = [];
  for (const record of records) {
    if (KEYWORD_FIELDS.some((f) => literalMatch(record[f], query))) {
      found.push(record);
      if (found.length >= limit) break;
    }
  }
  return found;
}

// --- 질문 토큰화: 색인 어휘에서 가장 긴 단어부터 (search.py vocab_tokenize) ------------

const WORD = /[0-9a-zA-Z가-힣]+/g;

export function longestTerm(terms) {
  let longest = 0;
  for (const term in terms) longest = Math.max(longest, term.length);
  return longest;
}

export function vocabTokenize(text, terms, longest = longestTerm(terms)) {
  const out = [];
  for (const piece of text.toLowerCase().match(WORD) ?? []) {
    let i = 0;
    while (i < piece.length) {
      let j = Math.min(piece.length, i + longest);
      for (; j > i; j--) {
        if (Object.hasOwn(terms, piece.slice(i, j))) break;
      }
      if (j > i) {
        out.push(piece.slice(i, j));
        i = j;
      } else {
        i += 1;
      }
    }
  }
  return out;
}

// --- BM25: rank_bm25 BM25Okapi.get_scores와 같은 계산 (webexport.py bm25_scores) -------

export function bm25Scores(bm25, tokens, n) {
  const { k1, b, avgdl, doc_len: docLen, terms } = bm25;
  const scores = new Float64Array(n);
  for (const term of tokens) {
    if (!Object.hasOwn(terms, term)) continue;
    const [idf, postings] = terms[term];
    for (let p = 0; p < postings.length; p += 2) {
      const i = postings[p];
      const tf = postings[p + 1];
      scores[i] += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * docLen[i]) / avgdl)));
    }
  }
  return scores;
}

// 점수 높은 순 k개. 같은 점수는 청크 순서대로 (Python sorted의 안정 정렬과 같게)
function rank(scores, k) {
  const order = Array.from(scores.keys());
  order.sort((x, y) => scores[y] - scores[x] || x - y);
  return order.slice(0, k).map((i) => [i, scores[i]]);
}

// BM25Index.search: 상위 k개를 자른 뒤 0점은 뺀다
export function bm25Search(bm25, tokens, n, k) {
  return rank(bm25Scores(bm25, tokens, n), k).filter(([, s]) => s > 0);
}

// --- 벡터: 정확 검색 (Chroma ef_search=500과 같은 결과, ADR 10) ------------------------

export function cosineAll(vectors, dims, query) {
  const n = vectors.length / dims;
  let qn = 0;
  for (let d = 0; d < dims; d++) qn += query[d] * query[d];
  qn = Math.sqrt(qn);
  const sims = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let dot = 0;
    let vn = 0;
    const base = i * dims;
    for (let d = 0; d < dims; d++) {
      const v = vectors[base + d];
      dot += v * query[d];
      vn += v * v;
    }
    sims[i] = dot / (Math.sqrt(vn) * qn);
  }
  return sims;
}

export function vectorSearch(sims, k) {
  return rank(sims, k);
}

// --- 하이브리드: RRF (search.py rrf) -----------------------------------------------------

export function rrf(rankings, k = 60) {
  const scores = new Map();
  for (const ranking of rankings) {
    ranking.forEach((id, r) => scores.set(id, (scores.get(id) ?? 0) + 1 / (k + r + 1)));
  }
  return [...scores.entries()].sort((x, y) => y[1] - x[1]);
}

// --- 결과 화면 (results.py) --------------------------------------------------------------

// 같은 글의 청크는 하나로. 순서를 정한 가장 높은 청크의 소제목과 유사도를 쓴다
export function groupByPost(hits, chunks, sims) {
  const posts = new Map();
  for (const [i] of hits) {
    const [post, anchor, heading] = chunks[i];
    if (posts.has(post)) {
      posts.get(post).matchedChunks += 1;
      continue;
    }
    posts.set(post, { post, chunk: i, anchor, heading, similarity: sims[i], matchedChunks: 1 });
  }
  return [...posts.values()];
}

export function splitByThreshold(results, threshold) {
  return [results.filter((r) => r.similarity >= threshold), results.filter((r) => r.similarity < threshold)];
}

// 1위 글과 비슷한 글. 검색 결과(main)에 나온 글만 뺀다 (더보기의 글은 다시 보여줄 수 있음, ADR 8)
export function pickRelated(related, shown, topK, threshold) {
  if (!shown.length) return [];
  const shownIds = new Set(shown.map((r) => r.post));
  return (related[shown[0].post] ?? []).filter(([p, s]) => !shownIds.has(p) && s >= threshold).slice(0, topK);
}

// --- 검색 한 번 (search.py Searcher.search_posts, mode=web) ------------------------------

export function semanticSearch(index, vectors, queryVector, query, longest = longestTerm(index.bm25.terms)) {
  const { settings, chunks, bm25, dims } = index;
  const n = chunks.length;
  const sims = cosineAll(vectors, dims, queryVector);
  const vector = vectorSearch(sims, settings.candidates).map(([i]) => i);
  const keyword = bm25Search(bm25, vocabTokenize(query, bm25.terms, longest), n, settings.candidates).map(([i]) => i);
  const hits = rrf([vector, keyword], settings.rrf_k).slice(0, settings.candidates);
  const ranked = groupByPost(hits, chunks, sims);
  const [main, more] = splitByThreshold(ranked, settings.threshold);
  const related = pickRelated(index.related, main, settings.related_count, settings.related_threshold);
  return { ranked, main, more: more.slice(0, settings.more_count), related };
}
