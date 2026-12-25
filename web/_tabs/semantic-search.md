---
# 블로그 의미 검색 페이지 (blog-semantic-search 저장소의 web/_tabs에서 복사해 온 파일)
title: 의미 검색
icon: fas fa-magnifying-glass
order: 5
---

<div id="ss-app"
     data-index-url="{{ '/assets/data/semantic-search/index.json' | relative_url }}"
     data-vectors-url="{{ '/assets/data/semantic-search/vectors.bin' | relative_url }}"
     data-worker-url="{{ '/assets/js/semantic-search/worker.js' | relative_url }}"
     data-search-json="{{ '/assets/js/data/search.json' | relative_url }}"
     data-download-mb="170"></div>
<script type="module" src="{{ '/assets/js/semantic-search/page.js' | relative_url }}"></script>
