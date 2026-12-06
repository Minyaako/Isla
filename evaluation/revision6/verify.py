"""Verify the paper tables against novel offsets. No model weights are needed."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPORT=HERE.parent
ROOT=REPORT.parent
sys.path.insert(0,str(ROOT))
from memosearch.corpus import make_chunks,parse_chapters

def read(path):
    return json.loads(path.read_bytes())

def hits(ids,required,docs,facts):
    selected=[docs[i] for i in ids]
    def covers(s):
        lo,hi=s['start'],s['end']
        for start,end in sorted((d.start,d.end) for d in selected if d.chapter==s['chapter']):
            if start>lo: break
            lo=max(lo,end)
            if lo>=hi: return True
        return False
    return [f for f in required if any(covers(s) for s in facts[f]['evidence'])]

def main():
    design=read(REPORT/'revision2/design.json')
    ranked=read(HERE/'rankings.json')
    feedback=read(HERE/'feedback.json')
    assert len({q['id'] for q in ranked})==len(ranked)==136
    assert len({q['id'] for q in feedback})==len(feedback)==130
    summary=Counter()
    records=[]
    for book,state in design.items():
        raw=(ROOT/'data'/f'{book}.txt').read_text('utf8')
        chapters={n:t for n,_,t in parse_chapters(raw)}
        docs={c.id:c for c in make_chunks(raw,overlap=80)}
        facts=state['facts']
        for f in facts.values():
            for s in f['evidence']:
                assert chapters[s['chapter']][s['start']:s['end']]==s['quote']
        comp={r['id']:r for r in read(REPORT/'latex'/f'{book}_comparators.json')}
        ab={r['id']:r for r in read(REPORT/'domain_transfer'/f'{book}_paired.json')}
        def check(q,method,ids,reported,pool=False,group=None):
            found=hits(ids,q['required'],docs,facts);assert found==reported
            assert len(set(ids))==len(ids)==(40 if pool else 6)
            complete=int(len(found)==len(q['required']))
            records.append([book,q['id'],group or q['kind'],method,len(ids),complete,len(found),','.join(ids)])
            return complete
        for q in ranked:
            if q['book']!=book:continue
            for method,v in q['methods'].items():
                full=check(q,method,v['top'],v['hits'])
                check(q,method,v['pool'],v['pool_hits'],True)
                if q['id'] in comp:summary[method]+=full
            if q['id'] not in comp: continue
            for method in ('whole_bge','bm25','rrf','hybrid_bge'):
                v=comp[q['id']]['methods'][method]
                complete=check(q,method,v['ids'],v['hits'])
                if method=='hybrid_bge':summary['hybrid']+=complete
            hybrid=comp[q['id']]['methods']['hybrid_bge']['all_facts']
            scene=int(len(q['methods']['scene']['hits'])==len(q['required']))
            summary[f'pair_{scene}{hybrid}']+=1
            for method in ('dense','fixed_only','fixed_time','surprise_only','surprise_time'):
                v=ab[q['id']]['methods'][method]
                summary[method]+=check(q,method,v['top'],v['hits'])
                check(q,method,v['pool'],v['pool_hits'],True)
        for q in feedback:
            if q['book']!=book:continue
            for method,v in q['methods'].items():
                complete=check(q,'reader_'+method,v['ids'],v['hits'],group=q['group'])
                summary[q['group']+'_'+method]+=complete
            if q['group']=='other':
                assert q['methods']['base']['all_facts']==q['methods']['query']['all_facts']
    assert [summary[k] for k in ('scene','verified','hybrid','pair_11','pair_10','pair_01','pair_00')]==[83,83,75,66,17,9,28]
    assert [summary[k] for k in ('dense','fixed_only','fixed_time','surprise_only','surprise_time')]==[69,79,81,80,83]
    assert [[summary[g+'_'+k] for k in ('base','score','link','query')] for g in ('teach','other','new')]==[[0,1,5,5],[83,83,83,83],[1,1,1,2]]
    with (HERE/'逐题证据.tsv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['书','题号','题组','方法','预算','找全','命中事实','段落编号']);w.writerows(records)
    print('Verified',len(records),'question-method-budget records.')
if __name__=='__main__':
    main()
