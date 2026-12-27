"""Frozen metadata router on all remaining14 development questions."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
from pathlib import Path
import shutil
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import mmqa_metadata_routing_pilot as pilot
from activeprobe.source_need_router import next_action
from activeprobe.guarded_prefix_budget import resource_stop

e,c,save=pilot.e,pilot.c,pilot.save
PILOT=pilot.OUT
OUT=ROOT/'outputs/mmqa-metadata-expansion14-20261119'
WORK=Path('/private/tmp/activerank-mmqa-metadata-expansion14-20261119')
HOLD=Path('/private/tmp/activerank-metadata-expansion14-skill-hold-20261119')
LOCK=threading.Lock();STOP=threading.Event();ATTEMPTS=0;RETRIES=0;STATE={}


class SharedCallFailure(RuntimeError):pass


def jid(stage,qid):return hashlib.sha256(('metadata-expansion14-v1:'+stage+':'+qid).encode()).hexdigest()[:20]


def bind():
    e.OUT,e.WORK,e.RANKS,e.save,e.transport.OUT=OUT,WORK,pilot.old.ACTIVE/'rankings.json',save,OUT
    sys.path.insert(0,str(pilot.base.b6.prior.shared.WHEEL))


def select_remaining(questions,excluded):
    ids=[q['qid'] for q in questions]
    if len(ids)!=len(set(ids)) or not set(excluded)<=set(ids):raise ValueError('Invalid frozen population')
    return [q for q in questions if q['qid'] not in excluded]


def dispatch(items,fn,workers=3):
    """Case failures return False; shared failures return True and halt new cases."""
    pending=iter(items);halt=False;attempted=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active={}
        def add():
            item=next(pending,None)
            if item is not None:active[pool.submit(fn,item)]=item;attempted.append(item)
        for _ in range(workers):add()
        while active:
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for f in done:
                active.pop(f);halt=bool(f.result()) or halt
            if not halt:
                for _ in done:add()
    return attempted,halt


def packet(job,data,files,qid,stage):
    e.packet(job,data,files)
    save(OUT/'job-index'/f'{job}.json',{'qid':qid,'job_id':job,'stage':stage})


def progress(qid=None,**kw):
    with LOCK:
        if qid is None:STATE.update(kw)
        else:STATE['questions'][qid].update(kw)
        STATE['updated_unix']=time.time();STATE['started_attempts']=ATTEMPTS;STATE['pre_tls_retries']=RETRIES
        temp=OUT/'status.tmp';temp.write_text(json.dumps(STATE,ensure_ascii=False)+'\n');temp.replace(OUT/'status.json')


def verify():
    p=e.load(OUT/'protocol.json')
    for section in ('inputs','code'):
        for name,h in p[section].items():assert e.sha(name)==h,name
    for name,h in e.load(OUT/'prepared-manifest.json').items():assert e.sha(OUT/name)==h,name
    return p


def prepare():
    bind();assert not OUT.exists()
    for directory,name in [(PILOT,'final-delivery-manifest.json'),(pilot.METADATA,'delivery-manifest.json'),
                            (pilot.old.PARENT,'delivery-manifest.json'),(pilot.old.ACTIVE,'delivery-manifest.json')]:
        for f,h in e.load(directory/name).items():assert e.sha(directory/f)==h,f
    all_questions=e.load(pilot.old.PARENT/'protocol.json')['questions']
    excluded=[q['qid'] for q in e.load(PILOT/'protocol.json')['questions']]
    questions=select_remaining(all_questions,excluded);assert len(questions)==14
    assert pilot.prompt()==e.load(PILOT/'protocol.json')['selector_prompt']
    jobs_by_qid={j['qid']:j['job_id'] for j in e.load(pilot.old.PARENT/'query-jobs.json')}
    jobs=[]
    for q in questions:
        qid=q['qid'];needs=e.load(pilot.old.PARENT/'inputs'/f'{jobs_by_qid[qid]}.json')['frozen_requirements']
        data,files,ids=pilot.make_payload(qid,q['question'],{'text':2,'image':2},needs)
        assert resource_stop(data) is None
        assert 'offline_rank_signals' not in data and data['budget_ledgers']['routing_metadata']['raw_evidence_records_charged']==0
        job=jid('step0',qid);packet(job,data,files,qid,'selector')
        jobs.append({'qid':qid,'job_id':job,'observed_doc_ids':ids})
    save(OUT/'initial-jobs.json',jobs)
    save(OUT/'sample-lock.json',{'population_qids':[q['qid'] for q in all_questions],
        'excluded_prior_pilot_qids':excluded,'selected_qids':[q['qid'] for q in questions],
        'selection':'All remaining cases in unchanged parent protocol order. No answer/support-based selection.'})
    code=[Path(__file__),Path(pilot.__file__),ROOT/'activeprobe/source_need_router.py',ROOT/'activeprobe/conditional_evidence.py',
          ROOT/'activeprobe/guarded_prefix_budget.py',ROOT/'activeprobe/cheap_queue_metadata.py',Path(pilot.old.__file__),
          Path(e.__file__),Path(e.transport.__file__),ROOT/'scripts/audit_mmqa_corrected_common_budget6.py',
          ROOT/'tests/test_metadata_expansion14.py']
    files=[PILOT/'final-delivery-manifest.json',pilot.METADATA/'delivery-manifest.json',pilot.old.PARENT/'delivery-manifest.json',
           pilot.old.ACTIVE/'delivery-manifest.json',ROOT/'configs/mmqa-metadata-budget-v1.json',e.CATALOG,
           e.ASSETS/'image-catalog.json',e.ASSETS/'image-receipts.json',pilot.base.b6.prior.shared.WHEEL]
    p={'questions':questions,'model':e.transport.MODEL,'selector_prompt':pilot.prompt(),'reader_prompt':e.READER,
       'scope':'All14 remaining already-exposed development cases after the2-case metadata pilot. New to this method, not an unseen test set. Prior2 reported separately; no replacement cases.',
       'method':'Exactly unchanged router, prompts, model, frozen needs/rankings, metadata and reader from the completed pilot. At most4 selector tasks and1 fresh reader per case.',
       'budget':'Start2+2; raw unique evidence cap8 plus fixed C01. Native-title metadata horizon8 is a separate ledger and never enters reader input. Contiguous prefixes only.',
       'max_successful_tasks':70,'max_started_attempts':73,'concurrency':3,
       'failure_policy':'Contract-invalid output stops that question, preserves raw output and proceeds with other fixed questions. A transport/trace failure after allowed empty-TLS retry halts new dispatch and drains running calls. No response repair, semantic resampling or replacement.',
       'retry':'At most3 globally, each only for empty stdout and exact pre-TLS disconnect. No retry for any generated response, timeout, schema error or answer outcome.',
       'metrics':'Report all14-assigned operational EM/F1 (failed pipeline means no delivered answer), completed-reader QA metrics separately, failure categories, raw evidence use and metadata/token ledgers. No QA estimate for failed responses. Uniform4+4 annotation coverage is only a retrieval diagnostic; no new baseline reader calls.',
       'comparison_limit':'No ordinary metadata-aware allocation control yet; does not establish LLM superiority. No historical answer reuse. Prior2 kept separate from expansion14.',
       'skill_isolation':{'installed':str(c.INSTALLED),'hold':str(HOLD),'hashes':c.tree(c.INSTALLED)},
       'inputs':{str(f):e.sha(f) for f in files},'code':{str(f):e.sha(f) for f in code}}
    save(OUT/'protocol.json',p);save(OUT/'prepared-manifest.json',c.tree(OUT))
    print(json.dumps({'prepared':len(questions),'excluded_prior_pilot':len(excluded),'max_successful_tasks':70,'max_started_attempts':73}),flush=True)


def call(job,instruction):
    global ATTEMPTS,RETRIES
    folder=OUT/'calls'/job
    def once():
        global ATTEMPTS
        if STOP.is_set():raise SharedCallFailure('Dispatch halted after another call failure')
        with LOCK:assert ATTEMPTS<73;ATTEMPTS+=1
        e.verify_workspace(job);r=e.transport.call(job,WORK/job,instruction,True)
        e.verify_workspace(job);pilot.old.audit_trace(OUT,WORK,job,instruction)
        return r
    try:return once()
    except Exception as exc:
        with LOCK:
            allowed=((folder/'failed.json').exists() and (folder/'stdout.jsonl').read_bytes()==b''
                and (folder/'stderr.txt').read_text().strip()==pilot.base.TLS_ERROR and RETRIES<3 and not STOP.is_set())
            if allowed:
                target=OUT/'failed-attempts'/f'{job}-{RETRIES+1}';target.parent.mkdir(parents=True,exist_ok=True)
                hashes=c.tree(folder);folder.rename(target);RETRIES+=1
                save(OUT/'retry-receipts'/f'{job}.json',{'reason':'Predeclared empty pre-TLS retry','archived':str(target),'hashes':hashes})
        if allowed:
            try:return once()
            except Exception as retry_exc:exc=retry_exc
        STOP.set();raise SharedCallFailure(str(exc)) from exc


def run():
    bind();p=verify();assert not (OUT/'status.json').exists()
    expected=p['skill_isolation']['hashes'];assert c.tree(c.INSTALLED)==expected and not HOLD.exists()
    shutil.move(str(c.INSTALLED),str(HOLD))
    STATE.update(phase='running',started_unix=time.time(),questions={q['qid']:{'phase':'pending'} for q in p['questions']})
    progress()
    try:
        initial={j['qid']:j for j in e.load(OUT/'initial-jobs.json')}
        def one(q):
            qid=q['qid'];data=e.load(WORK/initial[qid]['job_id']/'input.json')
            needs=data['frozen_requirements'];job=initial[qid]['job_id'];steps=[];current_job=job
            progress(qid,phase='selector',observed=data['observed_prefix_depths'])
            try:
                while resource_stop(data) is None:
                    current_job=job;r=call(job,p['selector_prompt'])['response'];a=next_action(r,data)
                    steps.append({'job_id':job,'response':r,'controller':a})
                    assert len(steps)<=4
                    save(OUT/'steps'/qid/f'{len(steps):02d}.json',steps[-1])
                    print(json.dumps({'step':qid,'turn':len(steps),'action':a['action'],'source':a.get('source'),'observed':data['observed_prefix_depths']}),flush=True)
                    if a['action']=='stop':break
                    before=data['observed_prefix_depths'];source=a['source'];prefix='T' if source=='text' else 'I'
                    data,files,_=pilot.make_payload(qid,q['question'],a['next_observed_prefix_depths'],needs)
                    data.update(previous_decision=r,new_observation_ids=[prefix+f'{before[source]+1:02d}'])
                    progress(qid,phase='selector',observed=data['observed_prefix_depths'],selector_tasks=len(steps))
                    if resource_stop(data) is None:
                        job=jid(f'step{len(steps)}',qid);packet(job,data,files,qid,'selector')
                final=dict(data['observed_prefix_depths']);termination=resource_stop(data) or steps[-1]['controller']['reason']
                reader,files,ids=pilot.make_payload(qid,q['question'],final,needs,reader=True)
                job=jid('reader',qid);current_job=job;packet(job,reader,files,qid,'reader')
                progress(qid,phase='reader',final_quotas=final,selector_tasks=len(steps))
                response=call(job,p['reader_prompt'])['response']
                assert not(response['insufficient_evidence'] and response['answers']), 'Reader answer contradicts insufficient flag'
                save(OUT/'final'/f'{qid}.json',{'qid':qid,'pipeline_status':'completed','quotas':final,'termination':termination,
                    'selector_jobs':[s['job_id'] for s in steps],'reader_job':job,'selected_doc_ids':ids,'response':response})
                progress(qid,phase='completed',final_quotas=final)
                print(json.dumps({'completed':qid,'quotas':final,'termination':termination}),flush=True)
                return False
            except Exception as exc:
                fatal=isinstance(exc,SharedCallFailure)
                failure={'qid':qid,'pipeline_status':'shared_call_failure' if fatal else 'invalid_response',
                    'job_id':current_job,'error_type':type(exc).__name__,'error':str(exc),
                    'last_materialized_prefix':data['observed_prefix_depths'],'accepted_selector_jobs':[s['job_id'] for s in steps]}
                save(OUT/'failures'/f'{qid}.json',failure)
                progress(qid,phase=failure['pipeline_status'],error=str(exc))
                print(json.dumps({'case_failed':qid,'category':failure['pipeline_status'],'error':str(exc)}),flush=True)
                return fatal
        attempted,halted=dispatch(p['questions'],one,workers=3)
        attempted_ids={q['qid'] for q in attempted}
        for q in p['questions']:
            if q['qid'] not in attempted_ids:
                save(OUT/'failures'/f"{q['qid']}.json",{'qid':q['qid'],'pipeline_status':'not_started_after_shared_failure'})
                progress(q['qid'],phase='not_started_after_shared_failure')
        verify();progress(phase='evaluation');evaluate(p)
        progress(phase='partial_shared_failure' if halted else 'complete')
    except Exception as exc:progress(phase='audit_or_runner_failure',error=str(exc));raise
    finally:
        assert not c.INSTALLED.exists() and c.tree(HOLD)==expected
        shutil.move(str(HOLD),str(c.INSTALLED));assert c.tree(c.INSTALLED)==expected
        save(OUT/'skill-restored.json',{'restored':True,'hashes':expected})
    save(OUT/'delivery-manifest.json',c.tree(OUT))


def evaluate(p):
    save(OUT/'inference-lock.json',{str(f.relative_to(OUT)):e.sha(f) for f in sorted((OUT/'calls').rglob('*')) if f.is_file()})
    labels=e.load(pilot.old.PARENT/'labels-audit-only.json');metrics=e.metric_functions();ranks=e.load(e.RANKS)
    refs={q['qid']:[[str(a['answer']) for a in labels[q['qid']]['answers']]] for q in p['questions']}
    rows=[];sessions=set();usage={};by_stage={};call_rows=[];metadata=[]
    for f in sorted((OUT/'calls').glob('*/validated.json')):
        job=f.parent.name;index=e.load(OUT/'job-index'/f'{job}.json');receipt=e.load(f)
        instruction=p['reader_prompt'] if index['stage']=='reader' else p['selector_prompt']
        session=pilot.old.audit_trace(OUT,WORK,job,instruction);assert session not in sessions;sessions.add(session)
        e.verify_workspace(job)
        stage=by_stage.setdefault(index['stage'],{'tasks':0,'usage':{}});stage['tasks']+=1
        for k,v in (receipt.get('usage') or {}).items():usage[k]=usage.get(k,0)+v;stage['usage'][k]=stage['usage'].get(k,0)+v
        call_rows.append(dict(index,usage=receipt.get('usage'),trace_sha256=receipt['trace_sha256']))
    for q in p['questions']:
        qid=q['qid'];support={s.split(':',1)[1] for s in labels[qid]['support_ids']}
        row={'qid':qid,'question':q['question'],
             'uniform4plus4_annotated_support_covered':support<=set(ranks[qid]['text'][:4]+ranks[qid]['image_clip'][:4])}
        final=OUT/'final'/f'{qid}.json'
        if final.exists():
            result=e.load(final);_,scores=metrics['evaluate_predictions']({qid:result['response']['answers']},{qid:refs[qid]})
            selected=set(result['selected_doc_ids']);assert len(selected)==sum(result['quotas'].values())<=8
            expected_payload,_,expected_ids=pilot.make_payload(qid,q['question'],result['quotas'],[],reader=True)
            assert expected_payload==e.load(WORK/result['reader_job']/'input.json') and expected_ids==result['selected_doc_ids']
            assert 'cheap_metadata_preview' not in expected_payload
            row.update(result,answers=result['response']['answers'],scores=scores[qid],support_covered=support<=selected)
        else:row.update(e.load(OUT/'failures'/f'{qid}.json'),answers=None,scores=None,support_covered=None)
        rows.append(row)
        reads=[r for r in call_rows if r['qid']==qid and r['stage']=='selector'];unique=set();exposures=[]
        for r in reads:
            data=e.load(WORK/r['job_id']/'input.json');preview=data['cheap_metadata_preview']
            exposures.append(pilot.metadata_ledger(preview))
            for source,items in preview['sources'].items():unique.update((source,item['rank']) for item in items)
        metadata.append({'qid':qid,'verified_selector_tasks':len(reads),'metadata_unique_entries':len(unique),
            'metadata_exposures':sum(v['metadata_items'] for v in exposures),
            'title_character_exposures':sum(v['title_characters'] for v in exposures),
            'compact_metadata_utf8_bytes':sum(v['compact_metadata_json_utf8_bytes'] for v in exposures),
            'raw_evidence_charge_for_metadata':0,'verified_completed_raw_evidence_records':sum(row['quotas'].values()) if row['scores'] is not None else None})
    completed=[r for r in rows if r['scores'] is not None]
    operational,_=metrics['evaluate_predictions']({r['qid']:r['answers'] if r['answers'] is not None else [] for r in rows},refs)
    complete_metrics=None
    if completed:complete_metrics,_=metrics['evaluate_predictions']({r['qid']:r['answers'] for r in completed},{r['qid']:refs[r['qid']] for r in completed})
    summary={'assigned_questions':len(rows),'completed_reader_questions':len(completed),
        'failed_or_not_started_questions':len(rows)-len(completed),'end_to_end_metrics_all_assigned':operational,
        'completed_reader_metrics':complete_metrics,'exact_correct':sum(r['scores']['list_em']==1 for r in completed),
        'annotated_support_covered_completed':sum(r['support_covered'] for r in completed),
        'uniform4plus4_annotated_support_covered_all_assigned':sum(r['uniform4plus4_annotated_support_covered'] for r in rows),
        'early_stops':sum(sum(r['quotas'].values())<8 for r in completed),
        'raw_records_read_completed':sum(sum(r['quotas'].values()) for r in completed),
        'validated_transport_tasks':len(sessions),'started_attempts':ATTEMPTS,'pre_tls_retries':RETRIES,
        'reported_validated_task_input_plus_output_tokens':sum(usage.get(k,0) for k in ('inputTokens','outputTokens')),
        'failed_calls_usage_not_imputed':True,'generalization_claim':False,
        'metric_note':'All-assigned metric treats pipeline failures as no delivered answer; their actual QA scores remain null. Completed-reader metric uses only completed questions.'}
    pilot_rows=e.load(PILOT/'evaluation/results.json');pilot_refs={r['qid']:[[str(a['answer']) for a in labels[r['qid']]['answers']]] for r in pilot_rows}
    combined_predictions={r['qid']:r['answers'] if r['answers'] is not None else [] for r in rows}
    combined_predictions.update({r['qid']:r['response']['answers'] for r in pilot_rows})
    combined,_=metrics['evaluate_predictions'](combined_predictions,{**refs,**pilot_refs})
    save(OUT/'evaluation/results.json',rows);save(OUT/'evaluation/summary.json',summary)
    save(OUT/'evaluation/combined-development16.json',{'prior_pilot_2':e.load(PILOT/'evaluation/summary.json'),
        'new_expansion_14':summary,'combined_all_assigned_metrics_16':combined,'not_independent_heldout':True})
    save(OUT/'call-accounting.json',{'usage':usage,'by_stage':by_stage,'calls':call_rows,
        'note':'Actual validated task usage only. Cache/reasoning fields separate, not added again. Failed transport usage may be unavailable. Shared historical need/query-generation cost is not re-incurred.'})
    save(OUT/'metadata-accounting.json',metadata)
    assert len(sessions)<=70 and ATTEMPTS<=73
    print(json.dumps({'summary':summary,'combined_development16':combined}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'))
    globals()[parser.parse_args().command]()
