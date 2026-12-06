"""Deterministic episodic controller over local semantic representations.

No instruction-model calls, novel-specific names, chapters or event rules.
Scores are retrieval signals, not probabilities or proof of causality.
"""
from dataclasses import dataclass,asdict
import numpy as np

@dataclass(frozen=True)
class Config:
    anchor_floor:float=.50
    activation_floor:float=.48
    seed_margin:float=.06
    competition_margin:float=0.0
    capacity:int=6
    overlap_limit:float=.5

SLOTS=('事件经过','状态变化','后续处置')

def overlap(a,b):
    if a['chapter']!=b['chapter']:return 0.
    return max(0,min(a['end'],b['end'])-max(a['start'],b['start']))/max(1,min(a['end']-a['start'],b['end']-b['start']))

def focus_entity(anchor,query):
    # Prefer the question's explicit argument. No global alias replacement.
    choices=[anchor.get('patient',''),anchor.get('actor','')]
    return next((s for s in choices if 1<len(s)<=12 and s in query),'')

def role_matches(f,focus,binding=None):
    if not focus:return False
    patient=f.get('patient','');actor=f.get('actor','')
    if binding and binding.get('actor')==focus and binding.get('patient') and binding['patient']!=focus:
        return actor==focus and patient in {'',binding['patient']}
    return focus in patient or (actor==focus and not patient)

def select(facts,query,vectors,q,slot_vectors,config=Config(),*,competition=True,roles=True,boundary=True,slot_evidence=None):
    """Pure controller; same tensors support meaningful mechanism ablations."""
    scores=vectors@q
    eligible=[i for i,f in enumerate(facts) if f['state'] in {'实际发生','转述已发生'} and focus_entity(f,query)]
    if not eligible:return dict(anchor=None,selected=[],links=[],trace=[],reason='未找到问题明确指向的事件角色')
    root=max(eligible,key=lambda i:float(scores[i]))
    if scores[root]<config.anchor_floor:return dict(anchor=None,selected=[],links=[],trace=[],reason='核心事件激活不足')
    anchor=facts[root];focus=focus_entity(anchor,query)
    seeds=[i for i in eligible if facts[i]['chapter']==anchor['chapter'] and scores[i]>=scores[root]-config.seed_margin and role_matches(facts[i],focus,anchor)]
    if root not in seeds:seeds.insert(0,root)
    prototype=np.mean(vectors[seeds],axis=0);prototype/=max(np.linalg.norm(prototype),1e-9)
    # Competing episodes need a different argument binding; shared names alone
    # must not collapse an agent-object event into a patient-state episode.
    competitors=[]
    for chapter in sorted({f['chapter'] for f in facts}):
        group=[i for i,f in enumerate(facts) if f['chapter']==chapter and chapter!=anchor['chapter'] and not role_matches(f,focus,anchor)]
        if group:competitors.append(max(group,key=lambda i:float(scores[i])))
    core=vectors@prototype
    rival=np.max(vectors@vectors[competitors].T,axis=1) if competitors else np.full(len(facts),-1.)
    slot_scores=(vectors if slot_evidence is None else slot_evidence)@slot_vectors.T
    context_slots=vectors@slot_vectors.T
    trace=[];accepted=[]
    for i,f in enumerate(facts):
        slot=0 if f['chapter']==anchor['chapter'] else 1+int(np.argmax(slot_scores[i,1:]));margin=float(core[i]-rival[i])
        context_slot=0 if f['chapter']==anchor['chapter'] else 1+int(np.argmax(context_slots[i,1:]))
        cues=sorted({SLOTS[slot],SLOTS[context_slot]})
        activation=float(.45*scores[i]+.35*slot_scores[i,slot]+.20*core[i]-(.30*max(0,-margin) if competition else 0))
        reasons=[]
        if f['state'] not in {'实际发生','转述已发生'}:reasons.append('未发生或状态不明')
        if roles and not role_matches(f,focus,anchor):reasons.append('核心角色绑定不一致')
        if boundary and f['chapter']<anchor['chapter']:reasons.append('前置情节缺少连接证据，不推成后果或前因')
        if competition and margin<config.competition_margin:reasons.append('另一情景的解释强于当前锚点')
        if activation<config.activation_floor:reasons.append('线索激活不足')
        if i==root:reasons=[]
        row=dict(id=f['id'],chapter=f['chapter'],slot=SLOTS[slot],cues=cues,query_score=float(scores[i]),activation=activation,
                 anchor_similarity=float(core[i]),competitor_similarity=float(rival[i]),competition_margin=margin,
                 role_match=role_matches(f,focus,anchor),reasons=reasons,accepted=not reasons)
        trace.append(row)
        if not reasons:accepted.append(i)
    # Capacity-limited working memory: anchor, then uncovered slots/chapters.
    chosen=[root];remaining=set(accepted)-{root}
    while remaining and len(chosen)<config.capacity:
        def gain(i):
            return trace[i]['activation']+.08*(trace[i]['slot'] not in {trace[j]['slot'] for j in chosen})+.08*(facts[i]['chapter'] not in {facts[j]['chapter'] for j in chosen})
        i=max(remaining,key=lambda i:(gain(i),-i));remaining.remove(i)
        if any(overlap(facts[i],facts[j])>config.overlap_limit for j in chosen):
            trace[i]['reasons'].append('与已有证据高度重叠，不能重复计票');trace[i]['accepted']=False;continue
        chosen.append(i)
    for i in remaining:trace[i]['accepted']=False;trace[i]['reasons'].append('工作记忆容量限制')
    chosen.sort(key=lambda i:(facts[i]['chapter'],facts[i]['start']))
    links=[]
    for i in chosen:
        f=facts[i]
        if f['chapter']==anchor['chapter']:continue
        links.append(dict(source=anchor['id'],target=f['id'],relation='情景补充候选',
            reason=f"围绕{focus}补充{trace[i]['slot']}：角色约束、情景竞争和激活阈值通过；这是证据关联，不表示因果已证实。",
            source_quote=anchor['quote'],target_quote=f['quote'],verification='程序约束通过；语义归属仍需核验'))
    return dict(anchor=dict(id=anchor['id'],focus=focus,chapter=anchor['chapter'],score=float(scores[root])),
                selected=[facts[i]['id'] for i in chosen],links=links,trace=trace,
                competitors=[facts[i]['id'] for i in competitors],config=asdict(config),
                slots_covered=sorted({cue for i in chosen for cue in trace[i]['cues']}),reason='')

def prepare(facts,query,progress=lambda *a:None):
    from .qwen_embedding import encode,INSTRUCTION
    if not facts:return None
    progress(0,1,'编码事件与角色线索')
    vectors=encode([f['summary']+'\n'+f['quote'] for f in facts])
    q=encode([INSTRUCTION+query])[0]
    # Anchor-dependent cues perform directed pattern completion, without
    # generating new facts or guessing a narrative answer.
    choices=[i for i,f in enumerate(facts) if focus_entity(f,query) and f['state'] in {'实际发生','转述已发生'}]
    if not choices:return None
    root=max(choices,key=lambda i:float(vectors[i]@q));anchor=facts[root];focus=focus_entity(anchor,query)
    cues=[query+'，实际发生的事件经过',f"{focus}在事件之后身体、健康或感受发生了什么变化",f"事件之后其他人怎样照料、救助、探望或处理{focus}的情况"]
    slots=encode([INSTRUCTION+c for c in cues])
    actions=encode([f"{f.get('actor','')} {f.get('action','')} {f.get('patient','')}" for f in facts])
    recall_cues=[cues[0]]+[cue+'；围绕事件：'+anchor['summary'] for cue in cues[1:]]
    return vectors,q,slots,recall_cues,actions

def assemble(facts,query,progress=lambda *a:None):
    prepared=prepare(facts,query,progress)
    if prepared is None:return dict(anchor=None,selected=[],links=[],trace=[],reason='缺少可锚定的事实')
    vectors,q,slots,cues,actions=prepared
    result=select(facts,query,vectors,q,slots,slot_evidence=actions);result['retrieval_cues']=cues
    result['ablations']={name:select(facts,query,vectors,q,slots,slot_evidence=actions,**options) for name,options in [
        ('without_competition',{'competition':False}),('without_role_gate',{'roles':False}),
        ('without_boundary',{'boundary':False}),('activation_only',{'competition':False,'roles':False,'boundary':False})]}
    progress(1,1,'情景记忆组装完成')
    return result

def completion_passages(text,cap,memory,existing,limit=2):
    """One bounded completion round, driven only by uncovered evidence slots."""
    from .corpus import make_chunks,parse_chapters
    from .qwen_embedding import encode,INSTRUCTION,index_path
    missing=[i for i,s in enumerate(SLOTS) if s not in memory.get('slots_covered',[]) and i>0]
    if not memory.get('anchor') or not missing:return []
    chunks=make_chunks(text,overlap=80);vectors=np.load(index_path(chunks),allow_pickle=False)
    chapter_min=memory['anchor']['chapter']
    allowed=[i for i,c in enumerate(chunks) if chapter_min<c.chapter<=cap and c.id not in existing]
    chapters={n:(title,body) for n,title,body in parse_chapters(text)}
    out=[];seen=set()
    for slot in missing:
        cue=memory['retrieval_cues'][slot]
        q=encode([INSTRUCTION+cue])[0]
        order=sorted(allowed,key=lambda i:float(vectors[i]@q),reverse=True)
        for i in order:
            c=chunks[i]
            if i in seen:continue
            title,body=chapters[c.chapter];start=max(0,c.start-260);end=min(len(body),c.end+260)
            out.append(dict(id='completion'+str(len(out)),chapter=c.chapter,title=title,start=start,end=end,
                            text=body[start:end],chunk=c.id,completion_slot=SLOTS[slot]))
            seen.add(i);break
        if len(out)>=limit:break
    return out
