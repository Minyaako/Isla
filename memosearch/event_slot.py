"""Retain a reader-confirmed answer and offer one graph event to the reranker."""
import re

import numpy as np

from . import qwen_embedding as emb, reranker
from .event_object_bridge import split_question
from .reader_association import naming_records


def source_for_question(question, history, blocked):
    facets = split_question(question)
    if not facets:
        return None
    latest = {(r['query'].strip('？?。 '), r['target']):r for r in history if r['kind'] != 'link'}
    eligible = [r for r in latest.values() if r['kind']=='passage' and r['target'] not in blocked
                and not split_question(r['query']) and r['query'].strip('？?。 ') != question.strip('？?。 ')]
    if not eligible:
        return None
    vectors = [emb.query_vector(f) for f in facets]
    options = []
    for row in eligible:
        vector = np.frombuffer(row['vector'], dtype=np.float32)
        if vector.shape != vectors[0].shape:
            continue
        similarities = [float(vector @ f) for f in vectors]
        best = int(similarities[1]>similarities[0])
        if similarities[best] >= .65:
            options.append((similarities[best],row['seq'],row['target'],facets[1-best],row['query']))
    if options:
        return max(options)[2:]
    return None


def tokens(text):
    """Chinese bigrams retain short names and action/object phrases in narrative clauses."""
    return {s[i:i+2] for s in re.findall('[\u3400-\u9fff]+',text) for i in range(len(s)-1)}


def shortlist(engine, routes, source, focus, teaching, blocked, reserve):
    if 'c:'+source not in routes.graph:
        return [], {}, {}
    _, aliases = naming_records(engine)
    mentions = {n[2:] for n in routes.graph['c:'+source] if n.startswith('e:')}
    people = {n[2:] for q in (teaching,focus) for n in routes.query_entity_seeds(q)}
    cues = {}
    for person in sorted(people):
        forms = {person} | aliases.get(person,set())
        present = sorted(forms & mentions)
        if present:
            for label in sorted(forms):
                cues.setdefault(label, person if person in present else present[0])
    words = tokens(focus)
    records = {}
    for person, source_label in cues.items():
        for event in routes.mem.by_person.get(person,()):
            if event['chapter']==engine.by_id[source].chapter:
                continue
            predicate = event['predicate']['text']
            text = event['text']
            # Prefer events whose verb and arguments match the remaining question.
            overlap = len(words & tokens(text))
            score = overlap + 2*int(predicate in focus) + sum(
                1 for a in event['arguments'] if len(a['text'])>=2 and a['text'] in focus)
            for cid in event['chunks']:
                chunk = engine.by_id[cid]
                if cid in blocked or text not in chunk.text:
                    continue
                if cid not in records or score>records[cid][0]:
                    records[cid]=(score,event,person,source_label)
    if not records:
        return [],{},{}
    vec = emb.query_vector(focus)
    ids = sorted(records)
    sims = engine.embedding_vectors[[routes.chunk[c] for c in ids]] @ vec
    dense = sorted(zip(ids,sims),key=lambda p:-p[1])
    ranked = [c for c,_ in dense]
    short = ranked[:12]
    special = max(ranked,key=lambda c:records[c][0])
    audit = dict(candidate=special,denseRank=ranked.index(special)+1,
                 eventScore=records[special][0],replacedCandidate=None)
    if reserve and special not in short and records[special][0]>0:
        audit['replacedCandidate']=short[-1]
        short[-1]=special
    return short,records,audit


def apply_slot(engine, routes, match, base, pool, protected, blocked, variant):
    source, focus, teaching = match
    chosen = list(base)
    protected = set(protected) | {source}
    trace = dict(source=source,facet=focus,teaching=teaching,restored=False,displaced=[])
    def seat(cid, first_replaceable=4):
        slot = next((i for i in reversed(range(first_replaceable,len(chosen)))
                     if chosen[i] not in protected), None)
        if slot is None:
            return False
        trace['displaced'].append(chosen[slot])
        chosen[slot]=cid
        return True
    if source not in chosen:
        # A confirmed passage has priority over ordinary hits, even when both tails
        # are anchors. Newly inferred events may only take one of the last two seats.
        if not seat(source, first_replaceable=0):
            return chosen,pool,trace
        trace['restored']=True
    if variant!='retain':
        short,records,audit=shortlist(engine,routes,source,focus,teaching,blocked,variant=='event')
        trace.update(shortlist=short,nomination=audit)
        if short:
            ids=list(dict.fromkeys(short+chosen))
            # Same excerpt selection and reranker in both 12-candidate arms.
            excerpts=tuple(records[c][1]['text'] if c in records else engine.by_id[c].text for c in ids)
            scores=dict(zip(ids,reranker.score(focus,excerpts)))
            lead=max(short,key=lambda c:scores[c])
            trace.update(leader=lead,leadScore=float(scores[lead]),bestShown=float(max(scores[c] for c in chosen)))
            if lead not in chosen and scores[lead] > trace['bestShown']+.20 and seat(lead):
                _,ev,person,src_person=records[lead]
                trace.update(target=lead,eventId=ev['id'],quote=ev['text'],verb=ev['predicate']['text'],
                             person=person,sourcePerson=src_person)
    updated=list(pool)
    for cid in chosen:
        if cid not in updated:
            slot=next(i for i in reversed(range(len(updated))) if updated[i] not in chosen)
            updated[slot]=cid
    return chosen,updated,trace
