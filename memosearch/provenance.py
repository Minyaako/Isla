"""Statement-origin retrieval: topic recall plus explicit attribution evidence.

Discourse patterns are ranking features, not inferred speakers or plot answers.
"""
import re

INTENT=re.compile(r'提出者|谁.{0,5}(?:提出|提起|说出|说的|主张)|(?:谁|何人)(?:最早|首先|先).{0,5}(?:说|提)|(?:由谁|是谁)(?:提出|提倡)|说法.{0,4}(?:来源|来历)|(?:来源|由来|起源)')
ATTRIBUTION=re.compile(r'(?:对|向)[^。！？\n“”]{1,16}(?:曾|早|先)[^。！？\n“”]{0,4}(?:提过|说过|提起|说起|讲过|告诉)|(?<!何)(?:曾说|曾提|曾告诉)|[^。！？\n“”]{1,8}(?:也有个|有个)[^。！？\n“”]{1,8}说过')

def is_origin_query(query):return bool(INTENT.search(query))

def rank(engine,query,allowed,use_semantic=True,hybrid=False):
    """Expand seed neighbors before attribution scoring, within reading scope."""
    semantic=engine.semantic(query,allowed) if use_semantic and engine.embedding_vectors is not None else []
    if semantic:
        base=dict(semantic);seeds=[i for i,_ in semantic[:40]]
        # Hybrid encoders can miss the topic seed altogether. Retain lexical
        # topic hits as additional neighbors, while dense-only stays semantic.
        if hybrid:
            lexical=engine.bm25(query,allowed);maximum=max((s for _,s in lexical),default=0) or 1
            scores=dict(lexical)
            base={i:.8*s+.2*scores.get(i,0)/maximum for i,s in semantic}
            seeds=list(dict.fromkeys(seeds+[i for i,s in lexical[:40] if s>0]))
    else:
        lexical=engine.bm25(query,allowed)
        maximum=max((s for _,s in lexical),default=0) or 1
        base={i:s/maximum for i,s in lexical};seeds=[i for i,s in lexical[:40] if s>0]
    permitted=set(allowed);candidates=set(seeds)
    prior=dict(base)
    for i in seeds:
        for j in (i-1,i+1):
            if j in permitted and engine.chunks[j].chapter==engine.chunks[i].chapter:
                candidates.add(j);prior[j]=max(prior.get(j,0),base[i]-.025)
    rows=[]
    for i in candidates:
        c=engine.chunks[i]
        evidence=list(ATTRIBUTION.finditer(c.text))
        score=prior.get(i,0)+(.12 if evidence else 0)
        rows.append((i,score))
    return sorted(rows,key=lambda row:(-row[1],row[0]))

PROMPT='''你从给定原文抽取与问题有关的说法来源。不要依靠小说常识补名字。区分当前转述者speaker、转述所归于的来源attributed_source、听者recipient、说法claim。每个非空字段必须逐字复制证据中的连续原文；例如原文只有“母亲”，就输出“母亲”，不得改成一个推断姓名。没有明确提到的角色输出空字符串。不要把听者当来源。对观点的讨论或反驳不等于提出。输出JSON {"statements":[{"speaker":"", "attributed_source":"", "recipient":"", "claim":"", "evidence_start":0,"evidence_end":0}]}。证据使用units编号，包含角色及说法所在完整句子。无相关来源证据则空列表。最多2条。'''

PROMPT+=''' 示例：原文“阿青的母亲对先生曾提过‘道士说有银牌者可成亲’。”应抽取speaker=母亲, attributed_source=道士, recipient=先生, claim=有银牌者可成亲。角色只能是人名或简短称谓，不是整个句子。优先解析标为target的来源句，周边句只用来理解上下文。'''

def ground_statements(output,p):
    from .fact_memory import evidence_units
    units=evidence_units(p['text']);facts=[]
    rows=output.get('statements',[]) if isinstance(output,dict) else []
    if not isinstance(rows,list):return facts
    for row in rows:
        if not isinstance(row,dict):continue
        a=row.get('evidence_start');b=row.get('evidence_end')
        if type(a) is not int or type(b) is not int or not 0<=a<=b<len(units):continue
        quote=''.join(units[a:b+1])
        if not ATTRIBUTION.search(quote):continue
        fields=['speaker','attributed_source','recipient','claim']
        if any(not isinstance(row.get(k),str) or (row[k] and row[k] not in quote) for k in fields):continue
        if any(len(row[k])>16 or re.search(r'[，。！？：“”]',row[k]) for k in fields[:3]):continue
        # A visible recipient phrase contradicts a model assigning that person
        # as the originator. Reject the relation, not the retrieved evidence.
        target=re.search(r'(?:对|向)([^，。：“”]{1,12}?)(?:曾|早|先)(?:提过|说过|提起|说起)',quote)
        if target and ((row['recipient'] and row['recipient']!=target[1]) or row['attributed_source']==target[1]):continue
        if len(row['claim'])<6 or not (row['speaker'] or row['attributed_source']):continue
        start=p['start']+sum(map(len,units[:a]))
        facts.append(dict(**{k:row[k] for k in fields},actor=row['speaker'],patient=row['recipient'],
            action='转述说法',state='来源陈述候选',summary=row['claim'],quote=quote,
            chapter=p['chapter'],chapter_title=p['title'],start=start,end=start+len(quote),chunk=p['chunk']))
    return facts

def retrieve_origin(text,query,cap):
    import gc
    import torch
    from .retrieval import MemoSearch
    from . import qwen_embedding as emb
    from .corpus import parse_chapters
    from .fact_memory import evidence_units
    engine=MemoSearch(text,overlap=80)
    if not emb.attach(engine):raise ValueError('请先构建本地Qwen语义索引')
    allowed=engine._allowed(cap);rows=rank(engine,query,allowed)
    if not rows:return []
    first=rows[0][0];chosen=[first]
    # Evidence-driven second hop: use retrieved attribution sentences, never a
    # hand-authored answer or a predetermined person/chapter.
    cues=[u for u in evidence_units(engine.chunks[first].text) if ATTRIBUTION.search(u)]
    follow=rank(engine,query+'。'+''.join(cues),allowed) if cues else rows
    for i,_ in follow:
        if ATTRIBUTION.search(engine.chunks[i].text) and engine.chunks[i].chapter not in {engine.chunks[j].chapter for j in chosen}:
            chosen.append(i)
        if len(chosen)>=4:break
    chapters={n:(title,body) for n,title,body in parse_chapters(text)}
    passages=[]
    for i in chosen:
        c=engine.chunks[i];title,body=chapters[c.chapter]
        start=max(0,c.start-180);end=min(len(body),c.end+180)
        passages.append(dict(id='p'+str(len(passages)),chapter=c.chapter,title=title,start=start,end=end,text=body[start:end],chunk=c.id))
    del engine
    emb.model.cache_clear();emb.query_vector.cache_clear();gc.collect();torch.cuda.empty_cache()
    return passages

def build_origin(text,query,cap,progress=lambda *a:None):
    from difflib import SequenceMatcher
    from .fact_memory import generate,evidence_units,VERSION,REVISION
    progress(0,1,'检索说法来源与转述证据')
    passages=retrieve_origin(text,query,cap);facts=[];raw=[]
    for n,p in enumerate(passages):
        progress(n,len(passages),'解析来源、转述者与接收者')
        units=evidence_units(p['text']);targets={i for i,s in enumerate(units) if ATTRIBUTION.search(s)}
        indices={j for i in targets for j in (i-1,i,i+1) if 0<=j<len(units)}
        output=generate(PROMPT,dict(query=query,units=[dict(id=i,text=units[i],target=i in targets) for i in sorted(indices)]),max_tokens=900) if targets else {'statements':[]}
        raw.append(output);rows=ground_statements(output,p)
        # Preserve inspectable evidence even when the small model abstains.
        if not rows:
            for u in evidence_units(p['text']):
                if ATTRIBUTION.search(u):
                    start=p['start']+p['text'].index(u)
                    rows.append(dict(actor='',patient='',action='来源待解析',state='原文证据',summary='检索到来源陈述，角色待核对',quote=u,chapter=p['chapter'],chapter_title=p['title'],start=start,end=start+len(u),chunk=p['chunk']))
        facts.extend(rows)
    for n,f in enumerate(facts):f['id']='s'+str(n)
    links=[]
    for i,a in enumerate(facts):
        for b in facts[i+1:]:
            if a['chapter']==b['chapter']:continue
            left=a.get('claim','');right=b.get('claim','')
            match=SequenceMatcher(None,left,right,autojunk=False).find_longest_match()
            grams=lambda s:{s[i:i+2] for i in range(len(s)-1) if re.fullmatch('[\u4e00-\u9fff]{2}',s[i:i+2])}
            shared=sorted(grams(a['quote']) & grams(b['quote']))
            if match.size>=8 or len(shared)>=5:
                links.append(dict(source=a['id'],target=b['id'],relation='转述文本对照',reason='来源候选共享用语：'+' / '.join(shared[:12])+'；并列对照原文，不据此认定传播方向或最初创始人。',source_quote=a['quote'],target_quote=b['quote']))
    progress(1,1,'说法来源证据完成')
    return dict(version=VERSION+'-origin-v1',model='Qwen3 本地语义召回与来源解析',revision=REVISION,query=query,max_chapter=cap,
        intent='statement_origin',facts=facts,selected=[f['id'] for f in facts],links=links,passages=passages,raw_extraction=raw,
        scope='说法来源检索：邻接补召回、原文驱动二跳检索、来源与转述角色分离',
        verification='角色字段逐字定位原文；角色关系仍需核对。回目顺序不代表说法的创始顺序')
