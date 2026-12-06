"""Evidence-grounded event occurrences and cross-chapter associative indexes.

Narrative order is not story time. Shared participants/predicates are not causality
or event coreference. No new named participant is inferred from a pronoun.
"""
from collections import defaultdict

VERSION = 'episodic-v1'

class EpisodicMemory:
    def __init__(self, graph, events):
        self.episodes=[]
        self.by_person=defaultdict(list)
        seen=set()
        for event in sorted(events,key=lambda e:(e['chapter'],e['start'],e['id'])):
            # Overlapping retrieval chunks must not create duplicate memories.
            key=(event['chapter'],event['predicate']['start'],event['predicate']['end'],
                 tuple((a['role'],a['start'],a['end']) for a in event['arguments']))
            if key in seen: continue
            seen.add(key)
            participants=[dict(entity=e,role=r) for e,r in sorted({(p['entity'],p['role']) for p in event['participants']})]
            anchors=sorted(graph.nodes[n]['chunk_id'] for n in graph.neighbors(event['id']) if graph.nodes[n].get('type')=='chunk')
            episode={**event,'participants':participants,'chunks':anchors,
                     'time_expressions':[a for a in event['arguments'] if a['role']=='ARGM-TMP'],
                     'locations':[a for a in event['arguments'] if a['role']=='ARGM-LOC'],
                     'negation':[a for a in event['arguments'] if a['role']=='ARGM-NEG'],
                     'status':'模型事件候选','order_basis':'回目与章内位置；不是故事发生时间',
                     'confidence':None}
            self.episodes.append(episode)
            for person in {p['entity'] for p in participants}: self.by_person[person].append(episode)
        self.by_id={e['id']:e for e in self.episodes}

    def browse(self, person='', predicate='', chapter=0, offset=0, limit=12):
        rows=self.by_person.get(person,[]) if person else self.episodes
        if predicate: rows=[e for e in rows if predicate in e['predicate']['text']]
        chapters=sorted({e['chapter'] for e in rows})
        if chapter: rows=[e for e in rows if e['chapter']==chapter]
        return dict(version=VERSION,total=len(rows),offset=offset,limit=limit,
                    episodes=rows[offset:offset+limit],chapters=chapters,
                    people=sorted(self.by_person,key=lambda p:(-len(self.by_person[p]),p)),
                    stats=dict(episodes=len(self.episodes),chapters=len({e['chapter'] for e in self.episodes}),
                               cross_chapter_people=sum(len({e['chapter'] for e in es})>1 for es in self.by_person.values())))

    def related(self,event_id,limit=6):
        if event_id not in self.by_id: raise ValueError('情景不在当前阅读范围')
        origin=self.by_id[event_id]
        roles=defaultdict(set)
        for p in origin['participants']: roles[p['entity']].add(p['role'])
        candidates={e['id']:e for person in roles for e in self.by_person[person] if e['chapter']!=origin['chapter']}
        ranked=[]
        for e in candidates.values():
            shared=sorted({p['entity'] for p in e['participants']} & roles.keys())
            same_roles=sorted({p['entity'] for p in e['participants'] if p['role'] in roles.get(p['entity'],set())})
            same_predicate=e['predicate']['text']==origin['predicate']['text']
            score=4*int(same_predicate)+len(shared)+len(same_roles)
            ranked.append((score,e,shared,same_roles,same_predicate))
        ranked.sort(key=lambda row:(-row[0],abs(row[1]['chapter']-origin['chapter']),row[1]['chapter'],row[1]['start'],row[1]['id']))
        # One representative per chapter makes cross-chapter context visible.
        links=[]; chapters=set()
        for score,e,shared,same_roles,same_predicate in ranked:
            if e['chapter'] in chapters: continue
            chapters.add(e['chapter'])
            links.append(dict(source=origin['id'],target=e['id'],episode=e,shared_people=shared,
                              same_role_people=same_roles,same_predicate=same_predicate,
                              relation='跨回目线索关联',order='前文' if e['chapter']<origin['chapter'] else '后文',
                              causal=False))
            if len(links)==limit: break
        return dict(episode=origin,links=links,related_chapters=len({e['chapter'] for e in candidates.values()}))

def scoped_memory(engine,cap):
    cache=getattr(engine,'_episodic_cache',None)
    if cache is None: engine._episodic_cache=cache={}
    if cap not in cache:
        graph,_,_,events=engine.graph_scope(cap)
        cache[cap]=EpisodicMemory(graph,events)
        if len(cache)>3: del cache[next(iter(cache))]
    return cache[cap]
