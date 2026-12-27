"""Continuous-context metasearch pilot; original annotations stay outside requests."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import math
import sys
from herb_fusion_v14 import ROOT, RAW, SOURCES, RAW_SOURCES, BM25, read, write, digest, artifact_text

OLD = ROOT/'outputs/herb-fusion-v14'
OUT = ROOT/'outputs/herb-fusion-v15'
SEED = 'activerank-herb-v15-20261113'


def chunks_for(parent):
    words=parent['text'].split(); result=[]
    for start in range(0,len(words),150):
        if start and start+30>=len(words):break
        end=min(start+180,len(words))
        spans=[{'artifact_id':s['artifact_id'],'start':max(start,s['start']),'end':min(end,s['end'])}
               for s in parent['spans'] if s['start']<end and s['end']>start]
        result.append({'id':parent['id']+f'|w{start}','parent_id':parent['id'],
                       'product':parent['product'],'library':parent['library'],'source':parent['source'],
                       'offset':start,'end':end,'text':' '.join(words[start:end]),'spans':spans})
    return result


def build_parents():
    parents=[]
    for p in sorted((RAW/'data/products').glob('*.json')):
        d=read(p)
        for source in RAW_SOURCES:
            if source=='slack':continue
            for i,a in enumerate(d[source]):
                text=artifact_text(p.stem,source,a)
                parents.append({'id':f'{p.stem}|{source}|{i}|{a["id"]}','product':p.stem,
                                'source':source,'library':'meetings' if source.startswith('meeting_') else source,
                                'text':text,'spans':[{'artifact_id':a['id'],'start':0,'end':len(text.split())}]})
        groups=defaultdict(list)
        for i,a in enumerate(d['slack']):
            u=a['Message']['User'];groups[(a['Channel']['channelID'],u['timestamp'][:10])].append((i,a))
        for (channel,day),rows in sorted(groups.items()):
            rows.sort(key=lambda pair:(pair[1]['Message']['User']['timestamp'],pair[0]))
            words=f'Product: {p.stem} Source: slack Channel: {rows[0][1]["Channel"]["name"]} Date: {day}'.split()
            spans=[]
            for _,a in rows:
                u=a['Message']['User'];start=len(words)
                words.extend(f'[{a["id"]}] {u["userId"]}: {u["text"]}'.split())
                spans.append({'artifact_id':a['id'],'start':start,'end':len(words)})
            parents.append({'id':f'{p.stem}|slack|{channel}|{day}','product':p.stem,'source':'slack','library':'slack',
                            'text':' '.join(words),'spans':spans})
    assert len({p['id'] for p in parents})==len(parents)
    return parents


def prepare():
    oldsample=read(OLD/'sample.json');exclude={q['id'] for q in oldsample['questions']}
    eligible=set(oldsample['eligible_ids']); inventory=read(OLD/'question-inventory.json')
    questions=[q for q in inventory if q['id'] in eligible]
    sample=sorted([q for q in questions if q['id'] not in exclude],
                  key=lambda q:hashlib.sha256(f'{SEED}|{q["id"]}'.encode()).hexdigest())[:2]
    write(OUT/'sample.json',{'seed':SEED,'excluded':sorted(exclude),'eligible_new_count':48,'questions':sample})
    parents=build_parents();byid={p['id']:p for p in parents};chunks={p['id']:chunks_for(p) for p in parents}
    write(OUT/'parents.json',parents)
    indexes={s:BM25([p for p in parents if p['library']==s]) for s in SOURCES}
    products=sorted({p['product'] for p in parents});selections=[]
    employees=read(RAW/'data/metadata/employee.json')
    for q in questions:
        mentioned=[p for p in products if re.search(r'\b'+re.escape(p)+r'\b',q['question'])]
        assert len(mentioned)==1
        candidates=[]
        for source in SOURCES:
            scores=indexes[source].scores(q['question'])
            ranked=sorted([p for p in indexes[source].ids if byid[p]['product']==mentioned[0]],
                          key=lambda pid:(-scores.get(pid,0),pid))
            local=[]
            for parent_rank,pid in enumerate(ranked,1):
                for c in chunks[pid]:
                    local.append({**c,'parent_rank':parent_rank,'local_rank':len(local)+1,'local_score':scores.get(pid,0)})
                    if len(local)==10:break
                if len(local)==10:break
            for c in local:candidates.append({**c,'candidate_id':f'C{len(candidates)+1:02d}'})
        selections.append({'question':q,'candidates':candidates})
        if q['id'] in {x['id'] for x in sample}:
            text=' '.join(c['text'] for c in candidates)
            directory={eid:{'name':e['name']} for eid,e in employees.items() if eid in text or e['name'] in text}
            write(OUT/'requests'/f'{q["id"]}.json',{'question':q,'employee_name_lookup':directory,
                    'budget_chunks':10,'budget_words':1800,'candidates':candidates})
    write(OUT/'retrieval-pools.json',selections)
    write(OUT/'manifest.json',{'raw_commit':read(OLD/'manifest.json')['benchmark_commit'],
            'v14_seal_sha256':digest(OLD/'delivery-seal.json'),'protocol_sha256':digest(ROOT/'docs/herb-fusion-v15-protocol.md'),
            'prepare_script_sha256':digest(__file__),'parents':len(parents),'queries':50,'new_direct_queries':2,
            'parent_counts':{s:sum(p['library']==s for p in parents) for s in SOURCES},'external_model_api_calls':0})
    print(json.dumps({'sample':sample,'parents':len(parents),'candidate_counts':[len(r['candidates']) for r in selections]},indent=2))


def template_coverage(req):
    cs=req['candidates'];question=req['question']['question']
    match=re.search(r'authors and key reviewers of the (.+?) for the ',question)
    if not match:raise ValueError('unsupported template')
    title=match.group(1).casefold();parents={}
    for c in cs:parents.setdefault(c['parent_id'],[]).append(c)
    matching={pid:rows for pid,rows in parents.items() if title in ' '.join(c['text'] for c in rows).casefold()}
    picked=[]
    author=[c for c in cs if c['library']=='documents' and c['parent_id'] in matching and 'Author:' in c['text']]
    if author:picked.append(author[0]['candidate_id'])
    queues=[]
    for lib in ['slack','meetings']:
        pool=[rows for rows in matching.values() if rows[0]['library']==lib]
        pool.sort(key=lambda rows:(rows[0]['parent_rank'],rows[0]['parent_id']))
        queues.append([c['candidate_id'] for rows in pool for c in rows])
    for i in range(max(map(len,queues),default=0)):
        for queue in queues:
            if i<len(queue) and queue[i] not in picked:picked.append(queue[i])
    picked.extend(c['candidate_id'] for c in cs if c['parent_id'] in matching and c['candidate_id'] not in picked)
    return picked[:10]


def baselines():
    from activeprobe.set_pilot_v8 import Encoder, MODEL_PATH
    import numpy as np
    encoder=Encoder()
    for p in sorted((OUT/'requests').glob('*.json')):
        req=read(p);cs=req['candidates'];q=req['question']['question'];vec=[encoder.encode(q)]+[encoder.encode(c['text']) for c in cs]
        mat=np.array([v['vector'] for v in vec]);sim=mat[1:]@mat[0];pair=mat[1:]@mat[1:].T
        methods={};bm=BM25(cs).scores(q)
        methods['round_robin']=[c['candidate_id'] for c in sorted(cs,key=lambda c:(c['local_rank'],SOURCES.index(c['library'])))[:10]]
        methods['candidate_bm25']=[c['candidate_id'] for c in sorted(cs,key=lambda c:(-bm.get(c['id'],0),c['id']))[:10]]
        for name in ['minmax','zscore']:
            norm={}
            for s in SOURCES:
                rows=[c for c in cs if c['library']==s];xs=[c['local_score'] for c in rows]
                center=min(xs) if name=='minmax' else sum(xs)/len(xs)
                scale=max(xs)-min(xs) if name=='minmax' else math.sqrt(sum((x-center)**2 for x in xs)/len(xs))
                norm.update({c['id']:(c['local_score']-center)/scale if scale else 0 for c in rows})
            methods[name]=[c['candidate_id'] for c in sorted(cs,key=lambda c:(-norm[c['id']],c['id']))[:10]]
        methods['minilm']=[cs[i]['candidate_id'] for i in sorted(range(len(cs)),key=lambda i:(-sim[i],cs[i]['id']))[:10]]
        chosen=[]
        for _ in range(min(10,len(cs))):
            def key(i):return (- (.7*float(sim[i])-.3*(max(float(pair[i,j]) for j in chosen) if chosen else 0)),cs[i]['id'])
            chosen.append(min((i for i in range(len(cs)) if i not in chosen),key=key))
        methods['minilm_mmr']=[cs[i]['candidate_id'] for i in chosen]
        methods['template_coverage']=template_coverage(req)
        write(OUT/'baselines'/p.name,{'question_id':req['question']['id'],'model_path':str(MODEL_PATH),
                'methods':methods,'vectors_and_chunk_audit':vec,'bm25_scores':bm})
        print(p.stem,'7 baselines complete',flush=True)


def covered_length(intervals):
    total=0;right=-1
    for a,b in sorted(intervals):
        if b>right:total+=b-max(a,right);right=b
    return total


def coverage(candidates,parents,product,citations):
    intervals=defaultdict(list);sizes={}
    for p in parents:
        if p['product']==product:
            for s in p['spans']:sizes[(p['id'],s['artifact_id'])]=s['end']-s['start']
    for c in candidates:
        if c['product']!=product:continue
        for s in c['spans']:intervals[(c['parent_id'],s['artifact_id'])].append((s['start'],s['end']))
    partial={aid for (_,aid) in intervals};full={aid for key in intervals for aid in [key[1]] if covered_length(intervals[key])==sizes[key]}
    target=set(citations)
    return {'partial_citation_recall':len(partial&target)/len(target),'full_citation_recall':len(full&target)/len(target),
            'partial_hits':sorted(partial&target),'full_hits':sorted(full&target),'gold_count':len(target)}


def evaluate():
    decisions=read(OUT/'assistant-decisions.json');answers=read(OUT/'answers.json')
    qids={q['id'] for q in read(OUT/'sample.json')['questions']}
    assert {(d['question_id'],d['method']) for d in decisions}=={(q,m) for q in qids for m in ['assistant_utility','assistant_relevance']}
    assert {(a['question_id'],a['method']) for a in answers}=={(q,m) for q in qids for m in ['assistant_utility','assistant_relevance','template_coverage','round_robin','minilm_mmr']}
    assert len(answers)==10 and len(decisions)==4
    parents=read(OUT/'parents.json');pools=read(OUT/'retrieval-pools.json');retrieval=[];results=[]
    for pool in pools:
        q=pool['question'];gold=read(RAW/'data/products'/f'{q["product"]}.json')['answerable_questions'][q['index']]
        retrieval.append({'question_id':q['id'],**coverage(pool['candidates'],parents,q['product'],gold['citations'])})
        if q['id'] not in qids:continue
        req=read(OUT/'requests'/f'{q["id"]}.json');cs=req['candidates'];byid={c['candidate_id']:c for c in cs}
        methods=read(OUT/'baselines'/f'{q["id"]}.json')['methods']
        methods.update({d['method']:d['selected'] for d in decisions if d['question_id']==q['id']})
        for method,selected in methods.items():
            assert len(selected)==len(set(selected))<=10 and set(selected)<=set(byid)
            views=[byid[c] for c in selected];words=sum(len(c['text'].split()) for c in views);assert words<=1800
            row={'question_id':q['id'],'method':method,'selected':selected,'words':words,
                 **coverage(views,parents,q['product'],gold['citations'])}
            a=next((a for a in answers if a['question_id']==q['id'] and a['method']==method),None)
            if a:
                pred=set(a['employee_ids']);target=set(gold['ground_truth']);assert len(pred)==len(a['employee_ids'])
                assert set(a['support'])==pred and all(v and set(v)<=set(selected) for v in a['support'].values())
                hit=len(pred&target)
                row.update({'prediction':sorted(pred),'gold':sorted(target),'precision':hit/len(pred) if pred else 0,
                            'recall':hit/len(target),'f1':2*hit/(len(pred)+len(target)),'missing':sorted(target-pred),'extra':sorted(pred-target)})
            results.append(row)
    write(OUT/'retrieval-evaluation.json',retrieval);write(OUT/'answer-evaluation.json',results)
    summary={'retrieval_n':50,'mean_partial_citation_recall':sum(r['partial_citation_recall'] for r in retrieval)/50,
             'mean_full_citation_recall':sum(r['full_citation_recall'] for r in retrieval)/50,
             'answer_mean_f1':{m:sum(r['f1'] for r in results if r['method']==m)/2 for m in ['assistant_utility','assistant_relevance','template_coverage','round_robin','minilm_mmr']}}
    write(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','baselines','evaluate']);ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args();OUT=args.out;globals()[args.stage]()
