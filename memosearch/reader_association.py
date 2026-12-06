"""Use an endorsed passage as an entity cue for a different question."""
import re
from collections import defaultdict

from . import qwen_embedding as emb, reranker
from .identity_retrieval import REGISTER


FOLLOWUP = re.compile(r'^(?:那么|那|请问)?(?:后来|当时)?(?P<pronoun>他|她|此人)(?!们|人|乡|处)')
ASK_STYLE = re.compile(r'(?:的)?(?:表字|字)(?:是|叫|为)?(?:什么|何)[呢吗？?。]*$')


def naming_records(engine):
    """A literal name/register in the book can connect a passage even when NER missed it."""
    if not hasattr(engine, '_reader_naming_records'):
        records = defaultdict(dict)
        spellings = defaultdict(set)
        for chunk in engine.chunks:
            for m in REGISTER.finditer(chunk.text):
                name = m['surname'] + m['given']
                records[name][chunk.id] = m[0]
                for style in (m['style'], m['later']):
                    if style:
                        for surface in (style, m['surname'] + style):
                            spellings[surface].add(name)
        aliases = defaultdict(set)
        for surface, owners in spellings.items():
            if len(owners) == 1:
                aliases[next(iter(owners))].add(surface)
        engine._reader_naming_records = records, aliases
    return engine._reader_naming_records


def recall(reader_rows, previous_query, question, cue, cue_match, engine, routes,
           pool, chosen, facets, protected, blocked):
    if routes is None:
        return None
    follow = FOLLOWUP.match(question)
    # A correction in a later search supersedes a previous endorsement of that pair.
    opinions = {(row['query'], row['target']): row for row in reader_rows if row['kind'] != 'link'}
    options = []
    for row in opinions.values():
        if row['kind'] != 'passage' or row['target'] in blocked:
            continue
        weight, exact = cue_match(question, cue, row)
        if exact:
            continue
        contextual = bool(follow and previous_query == row['query'])
        if follow and not contextual:
            continue
        if not contextual and not weight:
            continue
        options.append((contextual, weight, row['seq'], row))
    if not options:
        return None
    graph = routes.graph
    named = set(routes.query_entity_seeds(question))
    for contextual, _, _, row in sorted(options, key=lambda o: o[:3], reverse=True)[:3]:
        source = row['target']
        source_node = 'c:' + source
        if source_node not in graph:
            continue
        people = {n for n in graph[source_node] if n.startswith('e:')}
        records, aliases = naming_records(engine)
        asked = set(routes.query_entity_seeds(row['query']))
        witnesses = {}
        for person in asked:
            forms = {person} | {'e:'+form for form in aliases[person[2:]]}
            matches = forms & people
            if matches:
                witnesses[person] = person if person in matches else min(matches)
        taught = set(witnesses)
        if contextual:
            if ASK_STYLE.search(question):
                attested = {n for n in taught if records[n[2:]]}
                if attested:
                    taught = attested
            if len(taught) > 1:
                # Multiple named people need a dominant referent in the endorsed text.
                counts = sorted(((engine.by_id[source].text.count(n[2:]), n) for n in taught), reverse=True)
                if counts[0][0] >= max(3, 2 * counts[1][0] + 1):
                    taught = {counts[0][1]}
            if len(taught) != 1:
                continue
            bridges = {witnesses[n] for n in taught}
        else:
            bridges = people & named
            if not bridges and source in pool[:20]:
                bridges = {witnesses[n] for n in taught}
        if not bridges:
            continue
        names = [n[2:] for n in sorted(taught if contextual else bridges)]
        bridges = bridges | {('e:'+alias) for n in names for alias in aliases[n] if ('e:'+alias) in people}
        destinations = {}
        citations = {}
        for person in sorted(bridges, key=lambda n: (graph.degree(n), n))[:4]:
            for node in graph[person]:
                if node.startswith('c:'):
                    cid = node[2:]
                    if cid not in blocked and engine.by_id[cid].chapter != engine.by_id[source].chapter:
                        destinations.setdefault(cid, person)
        # A naming question can use a primary introduction, including separated 姓 / 名.
        direct_style = False
        for name in names:
            # Only bind a direct question about this person; a relative's courtesy name
            # calls for different evidence.
            subject = r'(?:他|她|此人)' if contextual else re.escape(name)
            if re.fullmatch(r'(?:请问)?'+subject+ASK_STYLE.pattern,
                            question.strip()):
                direct_style = True
                for cid, quote in records[name].items():
                    if cid not in blocked and cid != source and quote not in engine.by_id[source].text:
                        citations[cid] = quote
                        destinations[cid] = 'e:'+name
        if direct_style and not citations:
            continue
        if not destinations:
            continue
        # For a compound question, seek evidence for the part least like the endorsed passage.
        source_vector = engine.embedding_vectors[routes.chunk[source]]
        facet = min(facets, key=lambda q: float(emb.query_vector(q) @ source_vector)) if len(facets)>1 else facets[0]
        if contextual:
            # Offsets belong to the full query, even if it was split into facets.
            facet = FOLLOWUP.sub(lambda m: m[0][:m.start('pronoun')]+next(iter(taught))[2:], facet, count=1)
        vector = emb.query_vector(facet)
        ids = sorted(destinations)
        sims = engine.embedding_vectors[[routes.chunk[c] for c in ids]] @ vector
        shortlist = sorted(zip(ids, sims), key=lambda p: -p[1])[:12]
        eligible = [cid for cid in dict.fromkeys([*citations, *(c for c,_ in shortlist)]) if cid not in chosen]
        if citations:
            eligible = [c for c in chosen if c in citations] or list(citations)
        # Only one tail slot competes, leaving the other five passages in their order.
        tail = next((c for c in reversed(chosen) if c not in protected and c not in chosen[:4]), None)
        if not eligible or (tail is None and not (citations.keys() & set(chosen))):
            continue
        if citations:
            target = eligible[0]
            return dict(source=source, target=target, person=destinations[target][2:], facet=facet,
                        teachingQuery=row['query'], replaced=target if target in chosen else tail,
                        namingQuote=citations[target],
                        sourcePerson=witnesses.get(destinations[target],destinations[target])[2:])
        scored = eligible + [tail]
        scores = reranker.score(facet, tuple(engine.by_id[c].text for c in scored))
        winner = max(range(len(eligible)), key=lambda i: scores[i])
        if scores[winner] <= scores[-1] + 0.25:
            continue
        target = eligible[winner]
        return dict(source=source, target=target, person=destinations[target][2:], facet=facet,
                    teachingQuery=row['query'], replaced=tail, namingQuote=citations.get(target),
                    sourcePerson=witnesses.get(destinations[target],destinations[target])[2:])
    return None
