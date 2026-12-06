"""Rank original passages against the question while retaining semantic anchors."""
from .associative_recall import question_facets
from collections import Counter
import re


def detail_facets(query):
    """Keep scene-setting clauses attached to the question they qualify."""
    sentences = [s.strip() for s in re.split(r'[？?；;]', query) if s.strip()]
    if len(sentences) > 1:
        return sentences[:4]
    clauses = question_facets(query)
    interrogative = r'谁|哪|何|几|多少|什么|怎么|怎样|如何|为何|为什么'
    if len(clauses) > 1 and all(re.search(interrogative, clause) for clause in clauses):
        return clauses
    return [query]


def detail_order(query, passages, score_pairs, *, legacy=False):
    """Input order is the semantic ranking. Return indices into that same list."""
    if not passages:
        return []
    facets = (question_facets(query) or [query]) if legacy else detail_facets(query)
    orders = []
    for facet in facets:
        scores = score_pairs(facet, tuple(passages))
        if len(scores) != len(passages):
            raise ValueError('Incomplete passage scores')
        orders.append(sorted(range(len(passages)), key=lambda i: (-scores[i], i)))
    # Interleave evidence for distinct subquestions before filling other positions.
    evidence = list(dict.fromkeys(i for group in zip(*orders) for i in group))
    anchors = iter(range(len(passages)))
    selected = []
    for i in evidence:
        if i in selected:
            continue
        selected.append(i)
        anchor = next((j for j in anchors if j not in selected), None)
        if anchor is not None:
            selected.append(anchor)
    if not legacy and len(facets) == 1 and question_facets(query) and selected[0] >= 3:
        # Disagreement at the top: keep the semantic leader and the cross-encoder
        # leader adjacent. This changes no membership at cutoff two or six.
        selected[0], selected[1] = selected[1], selected[0]
    return selected


def detail_candidates(engine, query, cap):
    allowed = engine._allowed(cap)
    if not allowed:
        return [], set()
    dense = engine.semantic(query, allowed)
    lexical = engine.bm25(query, allowed)
    fused = Counter()
    for ranking in (dense, lexical):
        for rank, (i, score) in enumerate(ranking[:100]):
            if score > 0:
                fused[i] += 1 / (61 + rank)
    hybrid = sorted(fused, key=lambda i: (-fused[i], i))
    pool = list(dict.fromkeys([i for i, _ in dense[:10]] + hybrid[:10]))
    original = {engine.chunks[i].id for i in pool}
    facets = detail_facets(query)
    if len(facets) > 1:
        for facet in facets:
            for ranking in (engine.semantic(facet, allowed), engine.bm25(facet, allowed)):
                leads = [i for i, value in ranking[:6] if value > 0]
                pool.extend(leads)
                for i in leads[:2]:
                    pool.extend(j for j in (i-1,i+1) if 0 <= j < len(engine.chunks)
                                and engine.chunks[j].chapter == engine.chunks[i].chapter)
    # A scene may introduce the event in one passage and answer in the next.
    for i, _ in dense[:2]:
        for j in (i-1, i+1):
            if 0 <= j < len(engine.chunks) and engine.chunks[j].chapter == engine.chunks[i].chapter:
                pool.append(j)
    seeds = set(pool)
    pool.extend(i+1 for i in sorted(seeds) if i+2 in seeds and
                engine.chunks[i].chapter == engine.chunks[i+2].chapter)
    return [engine.chunks[i] for i in dict.fromkeys(pool)], original


def protected_order(query, chunks, original, scorer):
    texts = [c.text for c in chunks]
    # Compute each facet's scores once, then take the original pool as a subset.
    cache = {}
    def all_scores(facet, _):
        if facet not in cache:
            cache[facet] = scorer(facet, tuple(texts))
        return cache[facet]
    order = detail_order(query, texts, all_scores)
    indices = [i for i,c in enumerate(chunks) if c.id in original]
    def subset_scores(facet, _):
        return [all_scores(facet, texts)[i] for i in indices]
    old = detail_order(query, [texts[i] for i in indices], subset_scores, legacy=True)
    keep = {indices[i] for i in old[:4]}
    for i in order:
        if len(keep) >= 6:
            break
        keep.add(i)
    return [i for i in order if i in keep] + [i for i in order if i not in keep]


def semantic_order(query, chunks):
    from .qwen_embedding import encode
    if not chunks:
        return []
    prefix = 'Instruct: Retrieve all evidence needed to answer the question, matching the actions and roles of participants.\nQuery: '
    vectors = encode([prefix + query] + [c.chapter_title + '\n' + c.text for c in chunks])
    cosine = vectors[1:] @ vectors[0]
    baseline = sorted(range(len(chunks)), key=lambda i: (-cosine[i], i))
    return [chunks[i] for i in baseline]


def search_details(engine, query, cap, limit=6):
    from .retrieval import SearchHit
    if engine.reranker is None:
        raise ValueError('细节检索需要本地交叉编码重排模型')
    pool, original = detail_candidates(engine, query, cap)
    chunks = semantic_order(query, pool)
    try:
        order = protected_order(query, chunks, original, engine.reranker)
    except OSError as error:
        if getattr(error, 'winerror', None) != 1455 and '1455' not in str(error):
            raise
        # Windows can exhaust its commit budget mapping both encoders at once.
        from . import qwen_embedding, reranker
        import gc
        import torch
        qwen_embedding.model.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        order = protected_order(query, chunks, original, engine.reranker)
        reranker.model.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
    return [SearchHit(chunks[i], 1 / rank, rank, 0., [])
            for rank, i in enumerate(order[:limit], 1)]
