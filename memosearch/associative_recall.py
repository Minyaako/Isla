"""Bounded cue propagation over corpus passages; edges are retrieval hypotheses.

No benchmark answers or chapter-specific rules are consulted. Each hop preserves
its parent and shared, corpus-derived cues for inspection.
"""
from collections import Counter, defaultdict
import math
import re
import numpy as np
import jieba.posseg

VERSION = 'cue-propagation-v2-facets'

def question_facets(query):
    parts=[s.strip() for s in re.split(r'[，,；;？?]|以及|并且',query)]
    parts=list(dict.fromkeys(s for s in parts if len(s)>=6))[:4]
    return parts if len(parts)>1 else []


class AssociativeRecall:
    def __init__(self, engine):
        self.engine = engine
        self.cues = []
        self.postings = defaultdict(set)
        for i, c in enumerate(engine.chunks):
            words = {w for w, tag in jieba.posseg.cut(c.text)
                     if 2 <= len(w) <= 8 and tag.startswith(('n', 'v'))
                     and re.fullmatch(r'[\u3400-\u9fff]+', w)}
            self.cues.append(words)
            for w in words:
                self.postings[w].add(i)

    def search(self, query, cap=120, top_k=6, hops=2, beam=5,
               candidate_budget=40, use_semantic=True, propagate=True, facets=False):
        e = self.engine
        if top_k < 1 or candidate_budget < top_k or hops < 0:
            raise ValueError('Invalid recall budget')
        allowed = set(e._allowed(cap))
        if not allowed:
            return [], []
        bm = e.bm25(query, sorted(allowed))
        dense = e.semantic(query, sorted(allowed)) if use_semantic else []
        score = Counter()
        for ranking in [bm, dense]:
            for rank, (i, s) in enumerate(ranking[:100]):
                if s > 0:
                    score[i] += 1 / (61 + rank)
        baseline = sorted(score, key=lambda i: (-score[i], i))
        if not baseline:
            return [], []
        peak = max(score.values())
        relevance = {i: s / peak for i, s in score.items()}
        # Half the budget stays available to direct recall; the rest is discovery.
        pool = {i: relevance[i] for i in baseline[:candidate_budget//2]}
        parents = {}; trace = []
        facet_orders=[]
        if facets:
            for facet in question_facets(query):
                ranking=e.semantic(facet,sorted(allowed)) if use_semantic else e.bm25(facet,sorted(allowed))
                facet_orders.append([i for i,s in ranking[:4] if s>0])
                for rank,(i,s) in enumerate(ranking[:4]):
                    if s>0 and (i in pool or len(pool)<candidate_budget):
                        pool[i]=max(pool.get(i,0),.8/(1+.1*rank))
        frontier = baseline[:beam]
        seen = set(frontier)
        scoped_df = {w: len(ids & allowed) for w, ids in self.postings.items()}
        n = len(allowed)
        for hop in range(1, hops + 1 if propagate else 1):
            candidates = {}
            for source in frontier:
                rare = sorted((w for w in self.cues[source]
                               if 2 <= scoped_df[w] <= max(3, int(n*.035))),
                              key=lambda w: (scoped_df[w], w))[:18]
                targets = set().union(*(self.postings[w] & allowed for w in rare)) if rare else set()
                for target in targets - seen:
                    shared = set(rare) & self.cues[target]
                    if len(shared) < 2:
                        continue
                    strength = sum(math.log(1+n/scoped_df[w]) for w in shared)
                    norm = sum(math.log(1+n/scoped_df[w]) for w in rare) or 1
                    edge = strength/norm
                    # Query relevance gates each hop; no unconstrained chaining.
                    value = .72*relevance.get(target, 0) + .28*edge*(.7**(hop-1))
                    if target not in candidates or value > candidates[target][0]:
                        candidates[target] = (value, source, sorted(shared))
            frontier = []
            for target, (value, source, shared) in sorted(candidates.items(), key=lambda x:(-x[1][0],x[0]))[:beam]:
                if target not in pool and len(pool) >= candidate_budget:
                    break
                pool[target] = max(pool.get(target, 0), value)
                parents[target] = (source, shared, hop)
                frontier.append(target);seen.add(target)
                trace.append(dict(source=e.chunks[source].id,target=e.chunks[target].id,
                                  cues=shared,hop=hop,score=value,relation='共有线索候选'))
            if not frontier:
                break
        for i in baseline:
            if len(pool) >= candidate_budget: break
            pool.setdefault(i,relevance[i])
        # Redundancy penalty avoids spending the output budget on overlapping text.
        selected=[]
        # Each explicit question clause gets one slot; remaining slots compete.
        for order in facet_orders:
            if len(selected)>=top_k:break
            for i in order:
                if i in pool and i not in selected:
                    selected.append(i);pool.pop(i);break
        while pool and len(selected)<top_k:
            def utility(i):
                a=e.chunks[i]; redundancy=0
                for j in selected:
                    b=e.chunks[j]
                    overlap=max(0,min(a.end,b.end)-max(a.start,b.start)) if a.chapter==b.chapter else 0
                    redundancy=max(redundancy,overlap/max(1,min(a.end-a.start,b.end-b.start)))
                return pool[i]-.45*redundancy
            i=max(pool,key=lambda i:(utility(i),-i));selected.append(i);pool.pop(i)
        rows=[]
        for i in selected:
            path=[];node=i;visited=set()
            while node in parents and node not in visited:
                visited.add(node);parent,cues,hop=parents[node]
                path.insert(0,dict(source=e.chunks[parent].id,target=e.chunks[node].id,cues=cues,hop=hop))
                node=parent
            rows.append(dict(chunk=e.chunks[i].asdict(),score=relevance.get(i,0),association_path=path))
        return rows,trace


def focused_sentences(rows, query, encode, temperature=.12,query_prefix=''):
    """Query→chunk→sentence soft attention, not a trained token decoder."""
    if not rows:return rows
    if temperature<=0:raise ValueError('temperature must be positive')
    sentences=[];owners=[]
    for owner,row in enumerate(rows):
        c=row['chunk']
        for m in re.finditer(r'[^。！？\n]+[。！？]?|[^\n]+$',c['text']):
            if len(m.group().strip())<5:continue
            sentences.append((m.group(),c['start']+m.start(),c['start']+m.end()));owners.append(owner)
    vectors=encode([query_prefix+query]+[r['chunk']['text'] for r in rows]+[s[0] for s in sentences])
    q=vectors[0];chunk_logits=vectors[1:1+len(rows)]@q/temperature
    chunk_weights=np.exp(chunk_logits-chunk_logits.max());chunk_weights/=chunk_weights.sum()
    sv=vectors[1+len(rows):]@q/temperature
    out=[]
    for i,row in enumerate(rows):
        ids=[j for j,o in enumerate(owners) if o==i]
        highlights=[]
        if ids:
            logits=sv[ids];weights=np.exp(logits-logits.max());weights/=weights.sum()
            for local in np.argsort(-weights)[:2]:
                j=ids[local];quote,start,end=sentences[j]
                highlights.append(dict(quote=quote,start=start,end=end,weight=float(chunk_weights[i]*weights[local])))
        out.append(row|dict(chunk_attention=float(chunk_weights[i]),highlights=highlights))
    return out
