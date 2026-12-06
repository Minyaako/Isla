"""Candidate merging and fixed-budget passage selection shared by the site and evaluations."""
import numpy as np
from . import qwen_embedding as emb


def pick(pool, anchors, scores):
    orders = np.argsort(-np.asarray(scores), axis=1, kind='stable')
    chosen = list(anchors)
    for slot in range(6 - len(anchors)):
        order = orders[slot % len(orders)]
        chosen.append(next(pool[i] for i in order if pool[i] not in chosen))
    return chosen


def retrieve(question, facets, routes, engine, index, *, observe=None, on_seeds=None, entity_seeds=None):
    def search(text, vector, **options):
        result = routes.search(text, vector, 1, 1, **options)
        if observe is not None:
            observe(text, vector, result)
        return result

    vector = emb.encode([emb.INSTRUCTION + question])[0]
    initial = dict(on_seeds=on_seeds, entity_seeds=entity_seeds) if on_seeds is not None else {}
    whole = search(question, vector, **initial)
    anchors = whole['top'][:2]
    pool = whole['candidate']
    if len(facets) > 1:
        vectors = emb.encode([emb.INSTRUCTION + f for f in facets])
        sides = [search(f, v)['candidate'] for f, v in zip(facets, vectors)]
        pool = list(dict.fromkeys(anchors + pool))[:20]
        for pair in zip(*sides):
            for chunk in pair:
                if len(pool) < 40 and chunk not in pool:
                    pool.append(chunk)
    else:
        vectors = vector[None, :]
    scores = (engine.embedding_vectors[[index[c] for c in pool]] @ vectors.T).T
    return pool, anchors, pick(pool, anchors, scores)
