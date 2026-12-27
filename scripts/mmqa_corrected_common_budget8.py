"""Matched budget8 comparison after common-table repair; frozen exposed16 sample."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
import mmqa_corrected_common_budget6 as b6
from activeprobe.depth_probability import statistical_quotas

e=b6.e;ROOT=e.ROOT;PARENT=b6.OUT
OUT=ROOT/'outputs/mmqa-corrected-common-budget8-20261118'
WORK=Path('/private/tmp/activerank-mmqa-corrected-common-budget8-20261118')
ARMS=(*b6.ARMS,'uniform_4_4')
save=b6.save;check_table=b6.check_table;table_record=b6.table_record;receipt=b6.receipt
PROMPT=b6.PROMPT.replace('exactly6','exactly8').replace('k_text+k_image=6','k_text+k_image=8').replace('integers0..6','integers0..8').replace('those6','those8').replace('exact6','exact8').replace('"quotas":{"text":3,"image":3}','"quotas":{"text":4,"image":4}')
LOCK=threading.Lock();ATTEMPTS=0;RETRIES=0
TLS_ERROR='Error: [aborted] Client network socket disconnected before secure TLS connection was established'


def bind():
    e.OUT=OUT;e.WORK=WORK;e.save=save;e.transport.OUT=OUT
    sys.path.insert(0,str(b6.prior.shared.WHEEL))


def jid(stage,key):return hashlib.sha256(('corrected-common-B8-v1:'+stage+':'+key).encode()).hexdigest()[:20]


def validate(q):
    assert set(q)=={'text','image'}
    assert all(type(v) is int and 0<=v<=8 for v in q.values()) and sum(q.values())==8


def prepare():
    assert not OUT.exists();bind()
    for name,digest in e.load(PARENT/'delivery-manifest.json').items():assert e.sha(PARENT/name)==digest,name
    parent=e.load(PARENT/'protocol.json');questions=parent['questions'];tables=e.load(PARENT/'common-tables.json')
    oldjobs={j['qid']:j['job_id'] for j in e.load(PARENT/'selector-jobs.json')};jobs=[]
    for q in questions:
        qid=q['qid'];old=oldjobs[qid]
        payload,files,_=e.evidence(qid,{'text':2,'image':2});payload['documents'].append(table_record(tables[qid]))
        payload.update(question=q['question'],reader_candidate_budget=8,common_table_is_fixed_background=True,
            observed_candidate_depths={'text':2,'image':2},statistical_reference=e.load(PARENT/'inputs'/f'{old}.json')['statistical_reference'])
        expected=e.load(PARENT/'inputs'/f'{old}.json');expected['reader_candidate_budget']=8
        assert payload==expected;check_table(payload,tables[qid])
        job=jid('selector',qid);e.packet(job,payload,files);jobs.append({'qid':qid,'job_id':job})
        hashes=e.load(OUT/'workspace-locks'/f'{job}.json');oldhashes=e.load(PARENT/'workspace-locks'/f'{old}.json')
        assert {k:v for k,v in hashes.items() if k.endswith('.png')}=={k:v for k,v in oldhashes.items() if k.endswith('.png')}
    jobs.sort(key=lambda j:j['job_id']);save(OUT/'selector-jobs.json',jobs)
    for name in ('common-tables.json','labels-audit-only.json','sample-lock.json','sample-audit-only.json'):save(OUT/name,e.load(PARENT/name))
    stats=e.load(e.SOURCE/'statistical-reference-audit.json');baselines={}
    for q in e.load(OUT/'sample-audit-only.json'):
        fold=str(q['fold']);k=stats['fixed_text_quotas'][fold]['8']
        baselines[q['qid']]={'statistical_greedy':statistical_quotas(stats['priors'][fold],8),
            'crossfit_fixed':{'text':k,'image':8-k},'uniform_4_4':{'text':4,'image':4}}
    save(OUT/'baseline-quotas.json',baselines)
    source={r['qid']:r for r in e.load(e.SOURCE/'evaluation/results.json')};coverage={}
    for budget in (6,8):
        coverage[str(budget)]={'annotation_oracle':sum(sum(source[q['qid']]['depths'])<=budget for q in questions),
            'posthoc_fixed_coverage':{str(k):sum(source[q['qid']]['depths'][0]<=k and source[q['qid']]['depths'][1]<=budget-k for q in questions) for k in range(budget+1)}}
    save(OUT/'feasibility-audit-only.json',{'budgets':coverage,'warning':'Annotation-only retrospective diagnostic, not answer accuracy. Uniform4+4 is included before new model calls because it is the natural equal allocation and already covers all6 feasible cases in this exposed sample. No oracle depths or labels sent to model.'})
    protocol={'questions':questions,'model':e.transport.MODEL,'selector_prompt':PROMPT,'reader_prompt':e.READER,'arms':list(ARMS),
        'scope':'Same16 exposed questions as correctedB6. No resampling or annotation-driven selection. Budget sensitivity, not held-out confirmation.',
        'LLM':'Fresh one-shot B8 needs/probabilities/quotas; selector prompt differs from correctedB6 only in budget numbers and numeric schema example3+3 to4+4. Same2+2 head preview, table, priors and images. No old decisions supplied.',
        'ordinary':'Original other-fold priors and B8 fixed quotas, no fitting. Add natural uniform4+4 baseline, motivated by local coverage inspection before new calls; report this development-set choice.',
        'budget':'Exactly8 candidate prefix records plus1 identical shared common table per reader. Preview separately charged. Quotas may decrease in a source compared withB6: fresh allocation, not necessarily a superset.',
        'reader':'Same strict reader prompt/model/canonical candidate order as correctedB6. Identical qid and candidate-prefix contexts share one call across arms. No B6 context reuse because record count differs. No rationales or labels sent.',
        'metrics':'Official EM/F1 over all16, paired B8 arm differences and B6-to-B8 changes; separately candidate support coverage, abstention and nonempty errors.',
        'max_total_started_attempts':80,'new_selectors':16,'max_new_readers':64,'concurrency':3,'repeats':1,
        'retry':'At most1 retry/job and3 total, exclusively empty event stream plus exact pre-TLS disconnect. Archive originals and hashes. No other/output-dependent retries; total attempts80 including failures. Stop and drain on failure.',
        'limitations':['Exposed small sample; one observation/context.','Budget increase can bring distractors or move budget away from needed source.','Annotation coverage is not answerability; saved common-table blank cells are unchanged.','Uniform4+4 already reaches annotation oracle coverage on this sample; no oracle coverage headroom over uniform.'],
        'inputs':{**parent['inputs'],str(PARENT/'delivery-manifest.json'):e.sha(PARENT/'delivery-manifest.json'),str(e.SOURCE/'evaluation/results.json'):e.sha(e.SOURCE/'evaluation/results.json')},
        'code':{**parent['code'],str(Path(__file__).resolve()):e.sha(__file__),str(ROOT/'scripts/mmqa_budget6_other_groups.py'):e.sha(ROOT/'scripts/mmqa_budget6_other_groups.py')}}
    save(OUT/'protocol.json',protocol)
    save(OUT/'preflight-audit.json',{'selectors_with_identical_native_table':16,'selector_inputs_differ_only_in_budget':True,'same_preview_png_bytes':True,'ordinary_allocations_recomputed':48,'candidate_budget8_plus_fixed_table':True})
    save(OUT/'prepared-manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'prepared':True,'questions':16,'max_started_attempts':80,'coverage':coverage}),flush=True)


def batch(items,fn):
    pending=iter(items);failure=None
    with ThreadPoolExecutor(max_workers=3) as pool:
        active={}
        def submit():
            item=next(pending,None)
            if item is not None:active[pool.submit(fn,item)]=item
        for _ in range(3):submit()
        while active:
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                active.pop(future)
                try:future.result()
                except Exception as ex:failure=failure or ex
            if not failure:
                for _ in done:submit()
    if failure:raise failure


def call(job,prompt):
    global ATTEMPTS,RETRIES
    folder=OUT/'calls'/job
    def once():
        global ATTEMPTS
        with LOCK:
            if not (folder/'validated.json').exists():
                assert ATTEMPTS<80,'Total attempt cap reached';ATTEMPTS+=1
        e.verify_workspace(job)
        result=e.transport.call(job,WORK/job,prompt,True);e.verify_workspace(job)
        return result['response']
    try:return once()
    except Exception:
        with LOCK:
            target=OUT/'failed-attempts'/job
            allowed=(folder/'failed.json').exists() and (folder/'stdout.jsonl').read_bytes()==b'' and (folder/'stderr.txt').read_text().strip()==TLS_ERROR and not target.exists() and RETRIES<3
            if not allowed:raise
            hashes={p.name:e.sha(p) for p in folder.iterdir()};target.parent.mkdir(parents=True,exist_ok=True);folder.rename(target);RETRIES+=1
            save(OUT/'retry-receipts'/f'{job}.json',{'reason':'predeclared empty pre-TLS retry only','hashes':hashes})
        print(json.dumps({'event':'empty_pre_tls_retry','job_id':job}),flush=True)
        return once()


def selectors():
    tables=e.load(OUT/'common-tables.json')
    def one(j):
        check_table(e.load(WORK/j['job_id']/'input.json'),tables[j['qid']]);r=call(j['job_id'],PROMPT)
        validate(r['quotas']);assert r['answers']==r['evidence_ids']==[] and r['insufficient_evidence'] is True
        assert set(r['sources'])=={'text','image'} and isinstance(r['allocation_reason'],str)
        for s in r['sources'].values():
            pp=s['state_probabilities'];assert set(pp)=={'sufficient_now','recoverable_within_horizon','outside_horizon'}
            assert all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in pp.values()) and abs(sum(pp.values())-1)<1e-6
            assert all(isinstance(s[k],str) for k in ('required_information','established_information','missing_information','reason'))
        save(OUT/'decisions'/f"{j['qid']}.json",dict(j,response=r));print(json.dumps({'qid':j['qid'],'quotas':r['quotas']}),flush=True)
    batch(e.load(OUT/'selector-jobs.json'),one)


def readers(protocol):
    tables=e.load(OUT/'common-tables.json');baselines=e.load(OUT/'baseline-quotas.json');jobs={};maps=[]
    for q in protocol['questions']:
        qid=q['qid'];decision=e.load(OUT/'decisions'/f'{qid}.json')
        for arm,quota in {'llm_with_prior':decision['response']['quotas'],**baselines[qid]}.items():
            validate(quota);payload,files,ids=e.evidence(qid,quota,reader=True)
            payload['question']=q['question'];payload['documents'].append(table_record(tables[qid]));check_table(payload,tables[qid])
            assert len(payload['documents'])+len(payload['images'])==9
            job=jid('reader',json.dumps([qid,ids]));e.packet(job,payload,files);jobs[job]={'qid':qid,'job_id':job}
            maps.append({'qid':qid,'arm':arm,'quotas':quota,'selected_doc_ids':ids,'common_table_id':tables[qid]['id'],
                'selector_call':decision['job_id'] if arm=='llm_with_prior' else None,
                'reader':{'root':str(OUT),'work':str(WORK),'call_id':job},'materialized_job':job})
    save(OUT/'reader-mappings.json',maps);save(OUT/'reader-jobs.json',list(jobs.values()))
    assert ATTEMPTS+sum(not (OUT/'calls'/j/'validated.json').exists() for j in jobs)<=80
    print(json.dumps({'phase':'readers','policy_contexts':64,'new_readers':len(jobs)}),flush=True)
    def one(j):
        check_table(e.load(WORK/j['job_id']/'input.json'),tables[j['qid']]);call(j['job_id'],e.READER)
    batch(list(jobs.values()),one)


def evaluate():
    maps=e.load(OUT/'reader-mappings.json');labels=e.load(OUT/'labels-audit-only.json');old=e.load(PARENT/'evaluation/results.json')
    refs={q:[[str(a['answer']) for a in l['answers']]] for q,l in labels.items()};metric=e.metric_functions();rows=[]
    summary={'n':16,'arms':{},'paired':{},'budget6_to8':{}}
    for arm in ARMS:
        mm=[m for m in maps if m['arm']==arm];pred={m['qid']:receipt(m['reader'])['response']['answers'] for m in mm}
        aggregate,scores=metric['evaluate_predictions'](pred,refs)
        for m in mm:
            union=sum(max(2,k) for k in m['quotas'].values()) if arm=='llm_with_prior' else 8
            rows.append(dict(m,answers=pred[m['qid']],scores=scores[m['qid']],candidate_support_covered={s.split(':')[1] for s in labels[m['qid']]['support_ids']}<=set(m['selected_doc_ids']),
                candidate_reader_records=8,common_table_records=1,reader_total_records=9,candidate_preview_union=union,total_raw_union_including_table=union+1,attributed_calls=2 if arm=='llm_with_prior' else 1))
        rr=[r for r in rows if r['arm']==arm]
        summary['arms'][arm]={**aggregate,'exact_correct':int(sum(r['scores']['list_em']==1 for r in rr)),'abstentions':sum(not r['answers'] for r in rr),
            'nonexact_nonempty':sum(bool(r['answers']) and r['scores']['list_em']!=1 for r in rr),
            **{k:sum(r[k] for r in rr) for k in ('candidate_support_covered','candidate_reader_records','common_table_records','reader_total_records','total_raw_union_including_table','attributed_calls')}}
        if arm in b6.ARMS:
            before={r['qid']:r for r in old if r['arm']==arm}
            summary['budget6_to8'][arm]={'B6_correct':int(sum(r['scores']['list_em']==1 for r in before.values())),'B8_correct':summary['arms'][arm]['exact_correct'],
                'wins':sum(r['scores']['list_em']>before[r['qid']]['scores']['list_em'] for r in rr),'losses':sum(r['scores']['list_em']<before[r['qid']]['scores']['list_em'] for r in rr),
                'B6_support_covered':sum(r['candidate_support_covered'] for r in before.values()),'B8_support_covered':summary['arms'][arm]['candidate_support_covered']}
    aa={r['qid']:r for r in rows if r['arm']=='llm_with_prior'}
    for arm in ARMS[1:]:
        bb={r['qid']:r for r in rows if r['arm']==arm}
        summary['paired'][arm]={k:{'llm_wins':sum(aa[q]['scores'][k]>bb[q]['scores'][k] for q in aa),'llm_losses':sum(aa[q]['scores'][k]<bb[q]['scores'][k] for q in aa),'ties':sum(aa[q]['scores'][k]==bb[q]['scores'][k] for q in aa)} for k in ('list_em','list_f1')}
    summary.update(new_selectors=16,new_readers=len(e.load(OUT/'reader-jobs.json')),completed_new_calls=16+len(e.load(OUT/'reader-jobs.json')),total_started_attempts=ATTEMPTS,empty_pre_tls_failures=RETRIES)
    save(OUT/'evaluation/results.json',rows);save(OUT/'evaluation/summary.json',summary);print(json.dumps(b6.prior.shared.parent.native(summary)),flush=True)


def run():
    global ATTEMPTS,RETRIES
    bind();p=e.verify();ATTEMPTS=len(list((OUT/'calls').glob('*/started.json')))+len(list((OUT/'failed-attempts').glob('*/started.json')));RETRIES=len(list((OUT/'failed-attempts').glob('*/started.json')))
    def status(phase,**kw):(OUT/'status.json').write_text(json.dumps(dict(phase=phase,time=time.time(),**kw))+'\n')
    try:
        status('selectors');selectors();e.verify();status('readers');readers(p);e.verify();status('evaluation');evaluate();status('complete')
        save(OUT/'manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    except Exception as ex:status('stopped',error=str(ex));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'));globals()[parser.parse_args().command]()
