// 브라우저 검색(search-core.js + transformers.js)이 Python 평가의 web 방식과 같은 결과를 내는지 대조한다.
// 준비: docker compose run --rm app export-web && docker compose run --rm app evaluate
// 실행: docker compose run --rm node node test/parity.mjs
import { readFileSync } from 'node:fs';

import { env, pipeline } from '@huggingface/transformers';

import { pickRelated, semanticSearch } from '../assets/js/semantic-search/search-core.js';

const root = new URL('../../', import.meta.url);
const read = (path) => readFileSync(new URL(path, root));
const jsonl = (path) => read(path).toString('utf-8').trim().split('\n').map((line) => JSON.parse(line));

env.cacheDir = process.env.TRANSFORMERS_CACHE_DIR ?? './.cache';
const index = JSON.parse(read('data/web/index.json'));
const blob = read('data/web/vectors.bin');
const vectors = new Float32Array(blob.buffer, blob.byteOffset, blob.byteLength / 4);
const postIdByUrl = Object.fromEntries(jsonl('data/processed/posts.jsonl').map((p) => [p.url, p.post_id]));
const postIds = index.posts.map(([, url]) => postIdByUrl[url]);
const questions = jsonl('eval/questions.jsonl').filter((q) => q.group !== 'unanswerable');
const python = Object.fromEntries(
  JSON.parse(read('eval/results/retrieval.json')).methods.web.questions.map((r) => [r.id, r]),
);

const extractor = await pipeline('feature-extraction', index.model.repo, { dtype: 'q8' });
const embed = async (text) => (await extractor(index.model.query_prefix + text, { pooling: 'mean', normalize: true })).data;

let same = 0;
let recall = 0;
let rr = 0;
for (const q of questions) {
  const result = semanticSearch(index, vectors, await embed(q.question), q.question);
  const ranked = result.ranked.map((r) => postIds[r.post]);
  const top = ranked.slice(0, 5);
  const shown = result.ranked.slice(0, 5);
  const related = pickRelated(index.related, shown, index.settings.related_count, -1).map(([p]) => postIds[p]);
  const firstRank = ranked.findIndex((p) => q.core.includes(p)) + 1 || null;

  const py = python[q.id];
  const ok = JSON.stringify(top) === JSON.stringify(py.top) && JSON.stringify(related) === JSON.stringify(py.related_posts)
    && firstRank === py.first_rank;
  same += ok;
  if (!ok) console.log(`다름 ${q.id} JS ${firstRank} ${top.join(' ')} | Python ${py.first_rank} ${py.top.join(' ')}`);
  recall += top.filter((p) => q.core.includes(p)).length / q.core.length;
  rr += firstRank && firstRank <= 10 ? 1 / firstRank : 0;
}
console.log(`Python과 같은 질문 ${same}/${questions.length}`);
console.log(`JS Recall@5 ${(recall / questions.length).toFixed(3)}, MRR@10 ${(rr / questions.length).toFixed(3)}`);
process.exit(same === questions.length ? 0 : 1);
