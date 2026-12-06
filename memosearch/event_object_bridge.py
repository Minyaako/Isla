"""Experimental two-facet recall from one endorsed source. No answer labels are inputs."""
from collections import defaultdict
from functools import lru_cache
from math import log
import re

import jieba.posseg as pos

from . import qwen_embedding as emb, reranker


ASK = re.compile('谁|哪|什么|为何|怎样|怎么|多少|几|如何|何人|何物')


def split_question(text):
    """Split only where both sides ask a question; preserve the second scene's context."""
    cuts = list(re.finditer(r'[？?；;，,]', text.rstrip('？?')))
    valid = [m for m in cuts if ASK.search(text[:m.start()]) and ASK.search(text[m.end():])]
    if not valid:
        return []
    def priority(m):
        return (m[0] in '？?；;', bool(re.match('后来|等|到|又|再|而|随后|此前|当|如今|临到',text[m.end():])),
                -abs(m.start()-len(text)/2))
    cut = max(valid,key=priority)
    return [text[:cut.start()].strip(),text[cut.end():].strip(' ？?')]


@lru_cache(maxsize=4096)
def nouns(text):
    return frozenset(word for word,tag in pos.cut(text) if tag in ('n','nz','ng','nw','nl')
                     and 2 <= len(word) <= 8) | frozenset(re.findall(r'《([^《》]{2,12})》',text))


class BridgeIndex:
    def __init__(self, engine, routes):
        self.engine = engine
        self.routes = routes
        self.postings = defaultdict(dict)
        self.at = defaultdict(set)
        def add(cid, key, quote):
            self.postings[key].setdefault(cid,quote)
            self.at[cid].add(key)
        for chunk in engine.chunks:
            for sent in re.findall(r'[^。！？；\n]+',chunk.text):
                for term in nouns(sent):
                    if term not in engine.resolver.names:
                        add(chunk.id,('名物',term),sent)
        for ev in routes.mem.episodes:
            predicate = ev['predicate']['text']
            for cid in ev['chunks']:
                add(cid,('事件动作',predicate),ev['text'])
                for arg in ev['arguments']:
                    if arg['role'] == 'ARG1':
                        for obj in nouns(arg['text']):
                            if obj not in engine.resolver.names:
                                add(cid,('事件动作与对象',predicate+'·'+obj),ev['text'])

    def paths(self, source, first, second, path_types=None):
        size = len(self.engine.chunks)
        options = []
        for key in self.at[source]:
            if path_types is not None and key[0] not in path_types:
                continue
            target_df = len(self.postings[key])
            if not 2 <= target_df <= size*.12:
                continue
            quote = self.postings[key][source]
            terms = key[1].split('·')
            direct = any(t in first or t in second for t in terms)
            shared = len(nouns(quote) & nouns(first))
            if not direct and not shared:
                continue
            strength = log(size/target_df)*(1 + 1.5*direct + min(shared,2)*.25)
            options.append((strength,key))
        paths = {}
        for weight,key in sorted(options,reverse=True)[:12]:
            for cid in self.postings[key]:
                if self.engine.by_id[cid].chapter != self.engine.by_id[source].chapter:
                    paths.setdefault(cid,(weight,key))
        return paths


def expand(index, question, teaching, source, base, pool, anchors, *, use_paths, blocked=(), path_types=None):
    """16 shortlisted text pairs per arm; keep the first four and protect anchors/endorsed source."""
    facets = split_question(question)
    if not source or not facets:
        return base, pool, {}
    qvec = emb.query_vector(teaching)
    similarity = [float(qvec @ emb.query_vector(f)) for f in facets]
    side = int(similarity[1] > similarity[0])
    if similarity[side] < .65 or source in blocked:
        return base, pool, {}
    focus = facets[1-side]
    engine = index.engine
    vec = emb.query_vector(focus)
    sims = engine.embedding_vectors @ vec
    dense = sorted(index.routes.chunk,key=lambda c:-float(sims[index.routes.chunk[c]]))
    forbidden = set(blocked) | {source}
    dense = [c for c in dense if c not in forbidden]
    paths = index.paths(source, teaching, focus, path_types) if use_paths else {}
    graph_order = sorted((c for c in paths if c not in forbidden),
                         key=lambda c:(-float(sims[index.routes.chunk[c]])-.008*paths[c][0],c))
    shortlist = list(dict.fromkeys(dense[:8]+graph_order[:8]+dense))[:16]
    chosen = list(base)
    def replace(target, protect):
        slot = next((i for i in reversed(range(4,len(chosen))) if chosen[i] not in protect),None)
        if slot is None:
            return None
        displaced = chosen[slot]
        chosen[slot] = target
        return displaced
    protected = set(anchors) | {source}
    restored = None
    if source not in chosen:
        restored = replace(source,protected)
    scoring = list(dict.fromkeys(shortlist+chosen))
    logits = dict(zip(scoring,reranker.score(focus,tuple(engine.by_id[c].text for c in scoring))))
    lead = max(shortlist,key=lambda c:logits[c])
    trace = dict(facet=focus, source=source, restored=restored, shortlist=shortlist,
                 via_path_only=lead in graph_order[:8] and lead not in dense[:16])
    if lead not in chosen and logits[lead] > max(logits[c] for c in chosen) + .20:
        displaced = replace(lead,protected)
        if displaced:
            trace.update(target=lead,displaced=displaced)
            if lead in paths:
                _,key = paths[lead]
                trace.update(kind=key[0],cue=key[1],sourceQuote=index.postings[key][source],
                             targetQuote=index.postings[key][lead])
    # Keep new evidence inside the same 40-candidate envelope.
    updated = list(pool)
    for cid in chosen:
        if cid not in updated:
            slot = next(i for i in reversed(range(len(updated))) if updated[i] not in chosen)
            updated[slot] = cid
    return chosen,updated,trace
