"""Locked0.30/0.995 transfer to the ten questions outside the26-case sweep."""
import argparse
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# Load installed encoder dependencies before legacy experiments add temporary
# dependency directories to sys.path (one has incomplete tqdm metadata).
from activeprobe.local_need_match import LocalNeedMatcher, MODEL
import mmqa_single_grok_scale36 as engine
import mmqa_gpt_native_transport as native
import mmqa_gpt_http_resume as http
from activeprobe.conditioned_bound_prefix_plan import plan_static
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.text_read_filter import fill_text
from activeprobe.image_redundancy import fill_image_quota

SOURCE=ROOT/'outputs/mmqa-single-gpt-scale36-20261123'
CALIBRATION=ROOT/'outputs/mmqa-gpt-b30-h36-screened26-20261123'
OUT=ROOT/'outputs/mmqa-locked-filter-transfer10-20261124'
WORK=Path('/private/tmp/activerank-locked-filter-transfer10-20261124')
load,write,sha,tree=engine.load,engine.write,engine.sha,engine.tree


def status(value,**extra):
    (OUT/'status.json').write_text(json.dumps(dict(status=value,updated_unix=time.time(),**extra),indent=2)+'\n')


def bind():
    engine.OUT=OUT;engine.WORK=WORK
    engine.resources.cache_clear();engine.canonical_image.cache_clear()
    native.OUT=OUT;native.command=http.command;native.validate_trace=http.validate_trace
    engine.invoke=invoke
    engine.shared_fallback=lambda q,reason: write(OUT/'semantic-blocks'/(q['qid']+'.json'),dict(**q,reason=reason))


def prepare():
    OUT.mkdir(exist_ok=False)
    p=load(SOURCE/'protocol.json');old=load(CALIBRATION/'protocol.json')
    excluded={q['qid'] for q in old['questions']}
    questions=[q for q in p['questions'] if q['qid'] not in excluded]
    assert len(questions)==10 and not excluded&{q['qid'] for q in questions}
    pins=[Path(__file__),ROOT/'activeprobe/local_need_match.py',ROOT/'activeprobe/text_read_filter.py',
          ROOT/'activeprobe/image_redundancy.py',ROOT/'activeprobe/conditioned_bound_prefix_plan.py',
          Path(native.__file__),Path(http.__file__),Path(engine.__file__),SOURCE/'protocol.json',CALIBRATION/'protocol.json',
          SOURCE/'rankings.json',SOURCE/'common-tables.json',SOURCE/'allocator-config.json',
          MODEL/'model.safetensors',MODEL/'tokenizer.json',MODEL/'config.json',
          engine.POOL/'text-catalog.json',engine.POOL/'image-catalog.json',
          engine.POOL/'image-embeddings.json',engine.POOL/'image-receipts.json']
    for name in ('rankings.json','common-tables.json'):
        source=load(SOURCE/name);write(OUT/name,{q['qid']:source[q['qid']] for q in questions})
    write(OUT/'allocator-config.json',load(SOURCE/'allocator-config.json'))
    reused=[]
    for q in questions:
        path=SOURCE/'initial'/(q['qid']+'.json')
        if path.exists():
            pins.append(path);write(OUT/'initial'/path.name,load(path));reused.append(q['index'])
    assert reused==[26,28,29]
    (OUT/'canonical-images').mkdir()
    for f in (SOURCE/'canonical-images').glob('*.png'):os.link(f,OUT/'canonical-images'/f.name)
    write(OUT/'protocol.json',dict(questions=questions,excluded_calibration_qids=sorted(excluded),
        model=native.MODEL,effort=native.EFFORT,max_new_calls=14,concurrency=1,min_request_interval_seconds=90,
        automatic_retries=0,budget=30,metadata_and_scan_horizon=36,
        primary=dict(text_low=.30,text_near=.95,image_similarity=.995),
        secondary_sensitivity_only=dict(text_low=.35,text_near=.95,image_similarity=.995),
        needs_prompt=p['needs_prompt'],parameter_prompt=p['parameter_prompt'],
        reused_initial_indices=reused,input_hashes={str(f):sha(f) for f in pins},
        selection='All10 questions in original36 outside the26 used for threshold analysis; chosen without current outcomes. Historical Grok results may already be exposed; not a pristine unseen or group-disjoint holdout.',
        initial_process='Preserve the26-case procedure: GPT B12/H12 needs/parameters on initial2+2, then deterministic cap30/H36 replan. Reuse3 completed GPT initials, obtain missing7 with at most14 fresh calls. No Grok model judgments.',
        evaluation='Freeze all baseline/primary/secondary selections before labels. Same initial quotas versus uniform15+15, each with and without filter. No threshold changes based on this batch.',
        scope='Filter transfer only, not a new dynamic allocation or final QA run. No source-slot transfer; preserve first2each, source rankings and C01. Exact aliases retain metadata. Near discards receive no equivalence credit.',
        failure='Any transport or semantic contract failure stops; no repair, retry or question replacement. Existing valid outputs retained.'))
    write(OUT/'prepared-lock.json',tree(OUT))
    status('prepared',initials_ready=3,total_questions=10,max_new_calls=14)
    print(json.dumps({'questions':10,'reused_initials':reused,'max_new_calls':14}),flush=True)


def invoke(q,job,data,files,prompt):
    p=load(OUT/'protocol.json');j=engine.packet(q,job,data,files,prompt)
    assert tree(Path(j['workspace']))==j['input_hashes']
    done=OUT/'calls'/job/'validated.json'
    if not done.exists():
        started=list((OUT/'calls').glob('*/started.json'))
        assert len(started)<p['max_new_calls']
        remaining=max((load(f)['started_unix'] for f in started),default=0)+p['min_request_interval_seconds']-time.time()
        if remaining>0: status('cooling_down',active_job=job,wait_seconds=remaining,initials_ready=len(list((OUT/'initial').glob('*.json'))))
        while remaining>0:
            time.sleep(min(30,remaining));remaining=max((load(f)['started_unix'] for f in started),default=0)+p['min_request_interval_seconds']-time.time()
    status('running',active_job=job,initials_ready=len(list((OUT/'initial').glob('*.json'))))
    result=native.call(job,Path(j['workspace']),prompt,True)
    assert tree(Path(j['workspace']))==j['input_hashes']
    return result['response']


def evaluate(p):
    import numpy as np
    status('local_filter_evaluation',initials_ready=10,new_calls=len(list((OUT/'calls').glob('*/validated.json'))))
    matcher=LocalNeedMatcher()
    ranks,catalogs,receipts,tables=engine.resources()
    raw=load(engine.POOL/'image-embeddings.json');matrix=np.asarray(raw['image_embeddings'],dtype=np.float64)
    matrix/=np.linalg.norm(matrix,axis=1,keepdims=True)
    vectors={did:matrix[i] for i,did in enumerate(raw['image_ids'])}
    cfg=load(OUT/'allocator-config.json');cfg['metadata_horizon']=36
    selections=[];profiles=[]
    for q in p['questions']:
        qid=q['qid'];a=deepcopy(load(OUT/'initial'/(qid+'.json')));a['state']['total_candidate_budget']=30
        order={'text':ranks[qid]['text'],'image':ranks[qid]['image_clip']}
        preview=engine.app.make_preview(order,catalogs,{'text':2,'image':2},30,q['question'],tables[qid],horizon=36)
        a['preview']=engine.old.previous.prior.reuse.features({'cheap_metadata_preview':preview},a['state']['requirements'])
        a['plan']=plan_static(a['state'],a['parameters'],a['preview'],cfg)
        write(OUT/'allocations-b30'/(qid+'.json'),a)
        records={s:[dict(id=('T' if s=='text' else 'I')+f'{k:02d}',rank=k,doc_id=did,title=catalogs[s][did]['title'],
                        **({'content':catalogs[s][did]['text']} if s=='text' else {}))
                    for k,did in enumerate(order[s][:36],1)] for s in order}
        ih={};iv={}
        for r in records['image']:
            source=receipts[r['doc_id']];path=engine.canonical_image(r['doc_id'],source['path'],source['sha256'])
            ih[r['id']]=sha(path);iv[r['id']]=vectors[r['doc_id']]
        notes=[dict(id='original_question',text=q['question'])]+[
            dict(id=r['id'],text=r.get('question_span','')+' '+r.get('relation',''))
            for r in a['state']['requirements'] if r['kind']!='computation' and 'text' in r['sources']]
        bound={title_key(t) for h in a['parameters']['hypotheses'].values() for params in h.values() for t in params['entity_titles']}
        protected_ranks={r['rank'] for r in a['preview']['text'] if r.get('table_match_count',0) or r.get('title_mentioned_in_question',False)
                         or r.get('same_title_as_observed') or title_key(r['title']) in bound}
        protected={r['id'] for r in records['text'] if r['rank'] in protected_ranks}
        details=[dict(id=r['id'],rank=r['rank'],per_need=matcher.score(r['content'],notes),protected=r['id'] in protected) for r in records['text']]
        scores={r['id']:max(r['per_need'].values()) for r in details};profiles.append(dict(**q,notes=notes,scores=details))
        for arm,quota in [('frozen_initial',a['plan']['quotas']),('uniform_15_15',dict(text=15,image=15))]:
            selections.append(dict(**q,arm=arm,policy='unfiltered',paid_counts=quota,
                selected_doc_ids={s:order[s][:quota[s]] for s in order},text_selection=None,image_selection=None))
            for policy,low in [('primary_0.30',.30),('secondary_0.35',.35)]:
                t=fill_text(records['text'],2,quota['text'],scores,protected,near=.95,low=low)
                i=fill_image_quota(records['image'],ih,iv,2,quota['image'],threshold=.995)
                selected={s:[order[s][int(eid[1:])-1] for eid in part['evidence_ids']] for s,part in [('text',t),('image',i)]}
                paid=dict(text=t['paid_count'],image=i['paid_count']);assert sum(paid.values())<=30
                selections.append(dict(**q,arm=arm,policy=policy,paid_counts=paid,selected_doc_ids=selected,
                                       text_selection=t,image_selection=i))
        print(json.dumps({'index':q['index'],'filter_selections_frozen':True}),flush=True)
    write(OUT/'profiles.json',profiles);write(OUT/'selections.json',selections)
    write(OUT/'selection-lock.json',tree(OUT))
    ids={q['qid'] for q in p['questions']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        labels={q['qid']:q for line in f if (q:=json.loads(line))['qid'] in ids}
    baselines={(r['qid'],r['arm']):r for r in selections if r['policy']=='unfiltered'}
    results=[]
    for r in selections:
        gold={s:{e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part']==s} for s in ('text','image')}
        b=baselines[r['qid'],r['arm']];by_source={}
        for s in gold:
            picked=set(r['selected_doc_ids'][s]);old=set(b['selected_doc_ids'][s]);order=ranks[r['qid']]['image_clip' if s=='image' else s]
            part=r[s+'_selection'];decisions=part['decisions'] if part else []
            by_source[s]=dict(hits=len(picked&gold[s]),total=len(gold[s]),covered=gold[s]<=picked,
                gained_ranks=[order.index(d)+1 for d in sorted((picked-old)&gold[s])],
                lost_ranks=[order.index(d)+1 for d in sorted((old-picked)&gold[s])],
                discarded_support=[d for d in decisions if d['action'] in ('near_discard','low_match_discard') and order[d['rank']-1] in gold[s]],
                skips=sum(d['action']!='read' for d in decisions))
        results.append(dict(index=r['index'],qid=r['qid'],arm=r['arm'],policy=r['policy'],
            covered=all(v['covered'] for v in by_source.values()),
            baseline_covered=all(gold[s]<=set(b['selected_doc_ids'][s]) for s in gold),
            paid=sum(r['paid_counts'].values()),sources=by_source))
    summary={}
    for arm,policy in sorted({(r['arm'],r['policy']) for r in results}):
        part=[r for r in results if (r['arm'],r['policy'])==(arm,policy)]
        summary[arm+'/'+policy]=dict(n=10,covered=sum(r['covered'] for r in part),paid=sum(r['paid'] for r in part),
            wins=[r['index'] for r in part if r['covered'] and not r['baseline_covered']],
            losses=[r['index'] for r in part if not r['covered'] and r['baseline_covered']],
            sources={s:dict(hits=sum(r['sources'][s]['hits'] for r in part),total=sum(r['sources'][s]['total'] for r in part),
                skips=sum(r['sources'][s]['skips'] for r in part),
                support_discard_questions=[r['index'] for r in part if r['sources'][s]['discarded_support']]) for s in ('text','image')})
    write(OUT/'results.json',results);write(OUT/'summary.json',summary)
    for name,digest in load(OUT/'selection-lock.json').items():assert sha(OUT/name)==digest
    for name,digest in p['input_hashes'].items():assert sha(Path(name))==digest
    write(OUT/'audit.json',dict(new_llm_calls=len(list((OUT/'calls').glob('*/validated.json'))),
        reused_gpt_initials=3,source_hashes_unchanged=True,selection_frozen_before_labels=True,
        calibration_question_overlap=0,all10_included=True,thresholds_reselected=False,
        fresh_dynamic_run=False,final_answer_accuracy_measured=False))
    status('complete',initials_ready=10,summary=summary)
    print(json.dumps(summary),flush=True)


def run():
    p=load(OUT/'protocol.json')
    for f,h in p['input_hashes'].items():assert sha(Path(f))==h
    for f,h in load(OUT/'prepared-lock.json').items():assert sha(OUT/f)==h
    cfg=load(OUT/'allocator-config.json')
    try:
        for q in p['questions']:
            a=engine.initial(q,p,cfg)
            if a is None: raise RuntimeError('Semantic contract failure; see preserved logs for query '+str(q['index']))
        evaluate(p)
    except Exception as exc:
        status('blocked',error=str(exc),initials_ready=len(list((OUT/'initial').glob('*.json'))),
               valid_new_calls=len(list((OUT/'calls').glob('*/validated.json'))))
        print(json.dumps({'blocked':str(exc)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run'])
    args=parser.parse_args();bind();globals()[args.command]()
