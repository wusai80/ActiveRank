"""Fully crossed observation interventions on all seven previously declined probes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import mmqa_single_probe as e

PARENT=e.OUT
PARENT_WORK=e.WORK
OUT=e.ROOT/'outputs/mmqa-declined-probe-audit-20261117'
WORK=Path('/private/tmp/activerank-mmqa-declined-probe-audit-20261117')
SEED='rejected-probe-audit-v1'
INTERVENTIONS={'rethink':{'text':2,'image':2},'probe_text':{'text':4,'image':2},'probe_image':{'text':2,'image':4}}
ARMS=('fixed','head_only',*INTERVENTIONS)
raw_save=e.save


def native(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:native(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [native(v) for v in x]
    return x


def save(path,value):
    value=native(value)
    if path.exists():
        assert json.loads(path.read_text())==value,f'Refuse changed values: {path}'
        return
    raw_save(path,value)


def bind():
    e.OUT=OUT;e.WORK=WORK;e.save=save;e.transport.OUT=OUT


def job_id(stage,key):return hashlib.sha256((SEED+':'+stage+':'+key).encode()).hexdigest()[:20]


def prepare():
    assert not OUT.exists()
    for name,digest in e.load(PARENT/'delivery-manifest.json').items():assert e.sha(PARENT/name)==digest,name
    plans=[e.load(p) for p in (PARENT/'plans').glob('*.json')]
    declined=[p for p in plans if p['response']['probe_source']=='none'];assert len(declined)==7
    declined.sort(key=lambda p:hashlib.sha256((SEED+':sample:'+p['qid']).encode()).hexdigest())
    oldq={q['qid']:q['question'] for q in e.load(PARENT/'protocol.json')['questions']}
    questions=[{'qid':p['qid'],'question':oldq[p['qid']]} for p in declined]
    bind();jobs=[]
    for plan in declined:
        qid=plan['qid'];head=e.load(PARENT_WORK/plan['job_id']/'input.json')
        for arm,visible in INTERVENTIONS.items():
            payload,files,_=e.evidence(qid,visible)
            new=[] if arm=='rethink' else [('T' if arm=='probe_text' else 'I')+f'{k:02d}' for k in [3,4]]
            payload.update(question=oldq[qid],unique_evidence_budget=8,observed_prefix_depths=visible,
                new_observations=new,previous_decision=plan['response'],statistical_reference=head['statistical_reference'])
            job=job_id(arm,qid);e.packet(job,payload,files)
            jobs.append({'qid':qid,'arm':arm,'job_id':job,'visible':visible,'parent_plan_id':plan['job_id']})
    jobs.sort(key=lambda j:j['job_id'])
    save(OUT/'decision-jobs.json',jobs);save(OUT/'sample-lock.json',{'qids':[q['qid'] for q in questions]})
    protocol={'questions':questions,'model':e.transport.MODEL,'arms':list(ARMS),'update_prompt':e.UPDATE,'reader_prompt':e.READER,
        'population':'All7 questions whose previous planner declined probing; no new sampling by answer success or oracle feasibility. All are already exposed development cases.',
        'selection_history':'Initially considered first3 by preregistered-in-code hash seed. A pre-call annotation feasibility check found0/3 reachable under cap8. Rather than redraw a favorable sample, expand to the entire7-question declined population. This is a disclosed adaptive design choice before any new model calls.',
        'design':'Each question receives all three interventions: no new evidence, text ranks3-4, image ranks3-4. Job order is deterministic hash-shuffled. This is NOT a randomly assigned deployment policy or quota enumeration.',
        'original_refusal':'Preserve the complete previous planner response, including probe_source=none, in every second-stage input. Same update prompt for all arms; only new observations and spent visibility differ.',
        'cost':'Original preview2+2 and intervention observations count toward cap8 UNIQUE source records. max(visible_text,k_text)+max(visible_image,k_image)<=8. Observations cannot be refunded. Tokens/calls separate; final quotas still chosen by LLM.',
        'baselines':'Reuse original fixed and head_only contexts/readers for these same7 questions. Rethink is a new second call for all7, matched to both intervention arms.',
        'cache':'Any exactly identical question+canonical selected document set reuses a reader only if prompt/model and payload/image file hashes match. Reused outputs are shared measurements, not independent replications.',
        'accounting':'Prior planner and reader calls attributed to each hypothetical standalone path although not physically rerun. Each new intervention path charges one extra selector call. No free probe pixels or hidden local quota repair.',
        'metrics':'Official MMQA EM/F1, all-support coverage, actual per-query exposure union, reader records, selector presentations, calls and observed token usage. All7 denominator. Pair text/image interventions separately against rethink and head_only; no posthoc best-source policy.',
        'call_cap':42,'maximum_new_calls':{'decisions':21,'readers':21},'concurrency':6,'repeats':1,
        'failure':'Reuse audited transport. Stop dispatch on errors, drain in-flight calls. Only exact pre-TLS abort with no stdout can retry once per job and at most2 total. No retry after model output or result-dependent repair.',
        'limits':['Small, exposed, previously declined population; not generalization evidence.','Only1/7 questions can cover all official support within cap8 under the head budget; no semantic impossibility claim follows from incomplete annotations.','Head and image-probe visibility leave that1 reachable; text probing consumes enough budget to make it unreachable. This feasibility audit is never sent to the model.','Strict reader may abstain despite full annotated support, and exact matching may penalize acceptable wording. No prompt or alias changes after observing results.','No no-context control and no independent factuality judge.','These interventions test actual feedback and cost, not whether the planner could have predicted their value in advance.'],
        'inputs':{str(p):e.sha(p) for p in [PARENT/'delivery-manifest.json',e.RANKS,e.CATALOG,e.ASSETS/'image-receipts.json',e.DEV]},
        'code':{str(p):e.sha(p) for p in [Path(__file__).resolve(),Path(e.__file__),Path(e.transport.__file__),e.ROOT/'scripts/m3doc_grok_comparison.py',e.ROOT/'scripts/m3doc_grok_evaluate.py',e.ROOT/'outputs/m3doc-grok-comparison-20261116/evaluation-code/upstream-evaluate.py']}}
    save(OUT/'protocol.json',protocol);save(OUT/'prepared-manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'questions':7,'intervention_calls':21,'max_new_readers':21}),flush=True)


def decisions():
    def perform(j):
        r=e.call(j['job_id'],e.UPDATE);e.validate_quota(r['quotas'],j['visible'])
        assert r['answers']==[] and r['evidence_ids']==[] and r['insufficient_evidence'] is True
        assert type(r['probe_changed_decision']) is bool and isinstance(r['allocation_reason'],str)
        assert set(r['missing_information'])==set(e.LIBS) and all(isinstance(v,str) for v in r['missing_information'].values())
        save(OUT/'decisions'/f"{j['job_id']}.json",dict(j,response=r))
        print(json.dumps({'qid':j['qid'],'arm':j['arm'],'quotas':r['quotas']}),flush=True)
    e.batch(e.load(OUT/'decision-jobs.json'),perform)


def context_signature(qid,ids):return json.dumps([qid,ids],ensure_ascii=False)


def readers(protocol):
    parent=e.load(PARENT/'reader-mappings.json');cache={}
    parent_protocol=e.load(PARENT/'protocol.json')
    assert parent_protocol['reader_prompt']==e.READER and parent_protocol['model']==protocol['model']
    for m in parent:cache[context_signature(m['qid'],m['selected_doc_ids'])]={'root':str(PARENT),'call_id':m['reader_call'],'work':str(PARENT_WORK)}
    qids={q['qid'] for q in protocol['questions']};questions={q['qid']:q['question'] for q in protocol['questions']}
    policy=[]
    for m in parent:
        if m['qid'] in qids and m['arm'] in ('fixed','head_only'):
            policy.append({'qid':m['qid'],'arm':m['arm'],'quotas':m['quotas'],'visible':m['visible'],
                'selector_calls':[{'root':str(PARENT),'work':str(PARENT_WORK),'call_id':c} for c in m['selector_calls']]})
    for j in e.load(OUT/'decision-jobs.json'):
        r=e.load(OUT/'decisions'/f"{j['job_id']}.json")['response']
        policy.append({'qid':j['qid'],'arm':j['arm'],'quotas':r['quotas'],'visible':j['visible'],
            'selector_calls':[{'root':str(PARENT),'work':str(PARENT_WORK),'call_id':j['parent_plan_id']},
                              {'root':str(OUT),'work':str(WORK),'call_id':j['job_id']}]})
    mappings=[];new_jobs={}
    for d in policy:
        payload,files,ids=e.evidence(d['qid'],d['quotas'],reader=True);payload['question']=questions[d['qid']]
        sig=context_signature(d['qid'],ids);job=job_id('reader',sig);e.packet(job,payload,files)
        hashes=e.load(OUT/'workspace-locks'/f'{job}.json')
        if sig in cache:
            receipt=cache[sig];prior_files={p.name:e.sha(p) for p in (Path(receipt['work'])/receipt['call_id']).iterdir()}
            assert hashes==prior_files,'Cache hit has different actual reader input'
        else:
            receipt={'root':str(OUT),'work':str(WORK),'call_id':job};cache[sig]=receipt;new_jobs[job]={'job_id':job}
        mappings.append({**d,'selected_doc_ids':ids,'reader':receipt,'materialized_input_job':job})
    assert len(mappings)==35 and len(new_jobs)<=21
    save(OUT/'reader-mappings.json',mappings);save(OUT/'reader-jobs.json',list(new_jobs.values()))
    print(json.dumps({'phase':'readers','new_calls':len(new_jobs),'policy_contexts':35,'reused_contexts':35-len(new_jobs)}),flush=True)
    e.batch(list(new_jobs.values()),lambda j:e.call(j['job_id'],e.READER))


def receipt(ref):return e.load(Path(ref['root'])/'calls'/ref['call_id']/'validated.json')


def evaluate(protocol):
    mappings=e.load(OUT/'reader-mappings.json');qids={q['qid'] for q in protocol['questions']}
    gold={q['qid']:q for q in e.records(e.DEV) if q['qid'] in qids}
    refs={q:[[str(a['answer']) for a in gold[q]['answers']]] for q in qids};metric=e.metric_functions()
    summary={'n':7,'arms':{},'pairs':{},'limits':protocol['limits']};results=[]
    for arm in ARMS:
        ms=[m for m in mappings if m['arm']==arm];assert len(ms)==7
        pred={m['qid']:receipt(m['reader'])['response']['answers'] for m in ms}
        aggregate,scores=metric['evaluate_predictions'](pred,refs);rows=[]
        for m in ms:
            e.validate_quota(m['quotas'],m['visible']);selected=set(m['selected_doc_ids']);support={s['doc_id'] for s in gold[m['qid']]['supporting_context']}
            cs=[receipt(c) for c in m['selector_calls']+[m['reader']]];keys=sorted({k for c in cs for k in (c.get('usage') or {})})
            usage={k:sum((c.get('usage') or {}).get(k,0) for c in cs) for k in keys}
            presentations=0
            for c in m['selector_calls']:
                payload=e.load(Path(c['work'])/c['call_id']/'input.json');presentations+=len(payload['documents'])+len(payload['images'])
            r={**m,'answers':pred[m['qid']],'scores':scores[m['qid']],'all_support':support<=selected,
                'reader_records':len(selected),'unique_exposed_records':sum(max(m['visible'][s],m['quotas'][s]) for s in e.LIBS),
                'selector_record_presentations':presentations,'attributed_calls':len(cs),'attributed_usage':usage,
                'attributed_call_wall_seconds':sum(c['wall_seconds'] for c in cs)}
            rows.append(r);results.append(r)
        keys=sorted({k for r in rows for k in r['attributed_usage']})
        summary['arms'][arm]={**aggregate,'exact_correct':int(sum(r['scores']['list_em']==1 for r in rows)),
            **{k:sum(r[k] for r in rows) for k in ['all_support','reader_records','unique_exposed_records','selector_record_presentations','attributed_calls','attributed_call_wall_seconds']},
            'attributed_usage':{k:sum(r['attributed_usage'].get(k,0) for r in rows) for k in keys}}
    for intervention in ('probe_text','probe_image'):
        for baseline in ('head_only','rethink','fixed'):
            a={r['qid']:r for r in results if r['arm']==intervention};b={r['qid']:r for r in results if r['arm']==baseline}
            summary['pairs'][intervention+'_vs_'+baseline]={k:{'wins':int(sum(a[q]['scores'][k]>b[q]['scores'][k] for q in qids)),
                'losses':int(sum(a[q]['scores'][k]<b[q]['scores'][k] for q in qids)),
                'ties':int(sum(a[q]['scores'][k]==b[q]['scores'][k] for q in qids))} for k in ['list_em','list_f1']}
    calls=[e.load(p) for p in (OUT/'calls').glob('*/validated.json')]
    assert len(calls)<=42 and len({c['session_id'] for c in calls})==len(calls)
    summary['physical_new_calls']=len(calls);summary['physical_new_decisions']=21;summary['physical_new_readers']=len(e.load(OUT/'reader-jobs.json'))
    summary['archived_pre_tls_failures']=len(list((OUT/'failed-attempts').glob('*/*/failed.json')))
    summary['dollar_cost']=None;summary['no_posthoc_best_source_policy']=True
    save(OUT/'evaluation/results.json',results);save(OUT/'evaluation/summary.json',summary)
    print(json.dumps(native(summary),ensure_ascii=False),flush=True)


def run():
    bind();p=e.verify()
    def status(phase,**extra):(OUT/'status.json').write_text(json.dumps({'phase':phase,'time':time.time(),**extra})+'\n')
    try:
        status('decisions');decisions();e.verify()
        status('readers');readers(p);e.verify()
        status('evaluation');evaluate(p);status('complete')
        save(OUT/'manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    except Exception as exc:status('stopped',error=str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);globals()[p.parse_args().command]()
