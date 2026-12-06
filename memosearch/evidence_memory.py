"""Multi-episode evidence selection, with quarantined model interpretations.

Raw citations remain primary. Shared cues propose links, never prove causality.
"""
import re
from collections import defaultdict
import numpy as np
import jieba.posseg

VERSION='evidence-memory-v1'
def is_relational(query):
    return bool(re.search(r'联系|关系|前因|来龙去脉|前后经过|如何演变|怎样演变',query))

def audit_candidates(facts):
    groups=defaultdict(list);audit=[]
    for f in facts:groups[(f['chapter'],f['start'],f['end'],f['quote'])].append(f)
    for group in groups.values():
        variants={(f.get('actor',''),f.get('patient',''),f.get('state','')) for f in group}
        for f in group:
            reasons=[]
            if len(variants)>1:reasons.append('同一引文存在不同角色或状态解释，需联合核对')
            if f.get('actor') and f['actor'] not in f['quote']:reasons.append('施事未在引文中明确出现，需补上下文')
            if f.get('state')=='实际发生' and re.search(r'[说问答道][：:]|说道|告诉',f['quote']):
                reasons.append('证据含人物陈述，话中内容不能自动认定实际发生')
            audit.append(dict(id=f['id'],chapter=f['chapter'],summary=f['summary'],quote=f['quote'],reasons=reasons,
                              status='隔离待核对' if reasons else '未发现机械冲突，语义仍待核对'))
    return audit

def query_cues(query):
    # Named participants and concrete nouns come from the question, not a
    # novel-specific dictionary or an inferred answer.
    return sorted({w for w,t in jieba.posseg.cut(query) if len(w)>=2 and t.startswith('n') and w not in {'关系','联系','事情','影响','前因','后果','时候','什么'}})

def evidence_windows(passages):
    rows={}
    for p in passages:
        for match in re.finditer(r'[^\n]+(?:\n|$)',p['text']):
            quote=match.group();start=p['start']+match.start()
            if len(quote.strip())<12:continue
            key=(p['chapter'],start,start+len(quote))
            rows.setdefault(key,dict(chapter=p['chapter'],chapter_title=p['title'],start=start,end=start+len(quote),quote=quote,chunk=p['chunk']))
    return sorted(rows.values(),key=lambda f:(f['chapter'],f['start']))

def choose(rows,scores,cues,capacity=6,floor=.48,facet_scores=None):
    from .anchored_memory import overlap
    terms=[{t for t in cues if t in r['quote']} for r in rows]
    floor=max(floor,float(max(scores,default=0))-.20)
    eligible={i for i in range(len(rows)) if scores[i]>=floor and terms[i]}
    chosen=[];trace=[]
    if facet_scores is not None:
        # Each part of a compound question gets a retrieval opportunity.
        for column in range(facet_scores.shape[1]):
            options=[i for i in eligible if not any(overlap(rows[i],rows[j])>.45 for j in chosen)]
            if not options or len(chosen)>=capacity:break
            i=max(options,key=lambda i:float(facet_scores[i,column]))
            if facet_scores[i,column]>=floor:chosen.append(i);eligible.remove(i)
    while eligible and len(chosen)<capacity:
        covered=set().union(*(terms[i] for i in chosen)) if chosen else set()
        chapters={rows[i]['chapter'] for i in chosen}
        i=max(eligible,key=lambda i:(float(scores[i])+.08*len(terms[i]-covered),-i))
        eligible.remove(i)
        if sum(rows[j]['chapter']==rows[i]['chapter'] for j in chosen)>=2:continue
        if any(overlap(rows[i],rows[j])>.45 for j in chosen):continue
        chosen.append(i)
    chosen.sort(key=lambda i:(rows[i]['chapter'],rows[i]['start']))
    facts=[]
    for i in chosen:
        r=rows[i];facts.append(r|dict(id='e'+str(i),actor='',patient='',action='阅读原文证据',state='原文证据（未判定话中真假）',
            summary=' / '.join(sorted(terms[i]))+' · 原文上下文',cues=sorted(terms[i]),score=float(scores[i])))
    links=[]
    for n,b in enumerate(facts):
        options=[]
        for a in facts[:n]:
            shared=sorted(set(a['cues'])&set(b['cues']))
            if a['chapter']==b['chapter'] or not shared:continue
            options.append((len(shared),a,shared))
        if options:
            _,a,shared=max(options,key=lambda x:(x[0],x[1]['score']))
            links.append(dict(source=a['id'],target=b['id'],relation='跨回目线索对照',
                reason='共有问题线索：'+' / '.join(shared)+'；允许角色变化和向前追溯。两端为相关证据候选，不据此断言同一事件或因果。',
                source_quote=a['quote'],target_quote=b['quote']))
    for i,r in enumerate(rows):trace.append(dict(chapter=r['chapter'],start=r['start'],end=r['end'],score=float(scores[i]),cues=sorted(terms[i]),selected=i in chosen))
    return facts,links,trace

def reusable_evidence(text,query,cap):
    import json
    from .fact_memory import ROOT
    from .corpus import parse_chapters
    chapters={n:b for n,_,b in parse_chapters(text)}
    for p in sorted((ROOT/'data/fact_memory').glob('*/result.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        r=json.loads(p.read_text(encoding='utf-8'))
        if r.get('version')!= 'anchored-memory-v2' or r.get('query')!=query or r.get('max_chapter')!=cap:continue
        req=json.loads(p.with_name('request.json').read_text(encoding='utf-8'))
        if req.get('text')!=text:continue
        passages=r.get('passages',[])
        if all(x['chapter']<=cap and chapters.get(x['chapter'],'')[x['start']:x['end']]==x['text'] for x in passages):return r,str(p)
    return None,None

def build(text,query,cap,progress=lambda *a:None):
    from .fact_memory import retrieve_passages,REVISION
    from .qwen_embedding import encode,INSTRUCTION
    progress(0,3,'准备多回目原文证据')
    old,source=reusable_evidence(text,query,cap)
    passages=old['passages'] if old else retrieve_passages(text,query,cap)
    from .corpus import parse_chapters
    chapters={n:b for n,_,b in parse_chapters(text)}
    expanded=[]
    for p in passages:
        body=chapters[p['chapter']];start=body.rfind('\n',0,p['start'])+1;end=body.find('\n',p['end'])
        if end<0:end=len(body)
        expanded.append(p|dict(start=start,end=end,text=body[start:end]))
    audit=audit_candidates(old['facts']) if old else []
    rows=evidence_windows(expanded);cues=query_cues(query)
    stem=re.split(r'之间|有什么联系|有什么关系',query)[0]
    facets=[s for s in re.split(r'[、，]|和',stem) if len(s)>2]
    progress(1,3,'编码完整上下文与问题线索')
    if rows:
        vectors=encode([r['quote'] for r in rows]);q=encode([INSTRUCTION+query])[0]
        facet_vectors=encode([INSTRUCTION+s for s in facets]) if facets else None
        facts,links,trace=choose(rows,vectors@q,cues,capacity=4,facet_scores=vectors@facet_vectors.T if facets else None)
    else:facts=[];links=[];trace=[]
    progress(3,3,'多回目证据关联完成')
    return dict(version=VERSION,revision=REVISION,model='Qwen3-Embedding 本地多证据记忆',query=query,max_chapter=cap,
        intent='multi_episode_evidence',facts=facts,selected=[f['id'] for f in facts],links=links,passages=passages,
        audit=audit,trace=trace,cues=cues,facets=facets,reused_evidence=source,
        scope='完整上下文、分问题召回与问题线索关联；最多4个证据节点',
        verification='原文证据与模型解释分开；冲突解释隔离，连接只表示可核对的相关线索，不自动证明因果')
