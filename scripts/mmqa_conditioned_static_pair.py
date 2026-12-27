"""Two exposed development cases: fixed vs fresh-LLM parameters, fresh readers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
from activeprobe.mmqa_conditioned_adapter import archived_preview, fixed_parameters
from activeprobe.mmqa_parameter_contract import PARAMETER_PROMPT, parse_parameters
from activeprobe.conditioned_static_plan import plan_static

e,c,save=pilot.e,pilot.c,pilot.save
OUT=ROOT/'outputs/mmqa-conditioned-static-pair-20261120'
WORK=Path('/private/tmp/activerank-mmqa-conditioned-static-pair-20261120')
HOLD=Path('/private/tmp/activerank-conditioned-static-pair-skill-hold-20261120')
CONFIG=ROOT/'configs/mmqa-conditioned-budget-prototype-v2.json'
QIDS=['3ff4156642ad08a76fd1c7e83fc702f7','ab244647b971a6d46b9b7a53de5b12e5']
ARMS=('fixed','llm_parameters')
LOCK=threading.Lock();ATTEMPTS=0;RETRIES=0;STATUS={}


def bind():
    e.OUT,e.WORK,e.RANKS,e.save,e.transport.OUT=OUT,WORK,pilot.old.ACTIVE/'rankings.json',save,OUT
    sys.path.insert(0,str(pilot.base.b6.prior.shared.WHEEL))


def jid(kind,qid):return hashlib.sha256(('conditioned-static-pair-v1:'+kind+':'+qid).encode()).hexdigest()[:20]


def progress(qid=None,**values):
    with LOCK:
        if qid is None:STATUS.update(values)
        else:STATUS['questions'][qid].update(values)
        STATUS.update(updated_unix=time.time(),started_attempts=ATTEMPTS,empty_tls_retries=RETRIES)
        temp=OUT/'status.tmp';temp.write_text(json.dumps(STATUS)+'\n');temp.replace(OUT/'status.json')


def packet(job,data,files,qid,stage):
    e.packet(job,data,files);save(OUT/'job-index'/f'{job}.json',{'qid':qid,'stage':stage})


def verify():
    p=e.load(OUT/'protocol.json')
    for name,digest in p['frozen_files'].items():assert e.sha(ROOT/name)==digest,name
    for name,digest in e.load(OUT/'prepared-manifest.json').items():assert e.sha(OUT/name)==digest,name
    return p


def prepare():
    bind();assert not OUT.exists()
    sources=[(pilot.OUT,'final-delivery-manifest.json'),
        (ROOT/'outputs/mmqa-metadata-expansion14-20261119','final-delivery-manifest.json'),
        (ROOT/'outputs/mmqa-conditioned-budget-prototype-v2','final-delivery-manifest.json'),
        (pilot.old.ACTIVE,'delivery-manifest.json'),(pilot.METADATA,'delivery-manifest.json')]
    for directory,manifest in sources:
        for name,digest in e.load(directory/manifest).items():assert e.sha(directory/name)==digest,name
    population=e.load(pilot.old.PARENT/'protocol.json')['questions']
    qs=[next(q for q in population if q['qid']==qid) for qid in QIDS]
    queries={j['qid']:j['job_id'] for j in e.load(pilot.old.PARENT/'query-jobs.json')}
    jobs=[]
    for q in qs:
        needs=e.load(pilot.old.PARENT/'inputs'/f"{queries[q['qid']]}.json")['frozen_requirements']
        data,files,_=pilot.make_payload(q['qid'],q['question'],{'text':2,'image':2},needs)
        job=jid('parameters',q['qid']);packet(job,data,files,q['qid'],'parameters')
        jobs.append({'qid':q['qid'],'job_id':job})
    save(OUT/'initial-jobs.json',jobs)
    files=[Path(__file__),CONFIG,ROOT/'activeprobe/conditioned_static_plan.py',
        ROOT/'activeprobe/mmqa_parameter_contract.py',ROOT/'activeprobe/conditioned_prefix_budget.py',
        ROOT/'activeprobe/mmqa_conditioned_adapter.py',ROOT/'activeprobe/conditional_evidence.py',
        ROOT/'activeprobe/guarded_prefix_budget.py',ROOT/'activeprobe/cheap_queue_metadata.py',
        ROOT/'tests/test_conditioned_static_plan.py',ROOT/'tests/test_conditioned_prefix_budget.py',
        Path(pilot.__file__),Path(pilot.old.__file__),Path(e.__file__),Path(e.transport.__file__),
        ROOT/'scripts/audit_mmqa_corrected_common_budget6.py',pilot.old.ACTIVE/'rankings.json',
        pilot.old.ACTIVE/'affinity-traces-no-labels.json',e.CATALOG,e.ASSETS/'image-catalog.json',
        e.ASSETS/'image-receipts.json']+[d/m for d,m in sources]
    p={'questions':qs,'arms':list(ARMS),'model':e.transport.MODEL,
       'parameter_prompt':PARAMETER_PROMPT+'\nSeparate final reader contract:\n'+e.READER,'reader_prompt':e.READER,
       'selection':'Two previously exposed development cases selected in advance for diagnosing block lookahead and cross-modal need changes. Not a random or held-out sample.',
       'comparison':'One fresh LLM semantic state is shared by both arms. Fixed arm uses generic source eligibility and broad native-title cues. LLM arm uses fresh ordinal affinities and cue/entity bindings. Same untrained equal-weight gain head, rankings, fixed requirements, raw cap8, initial2+2, metadata and reader.',
       'method':'One-shot quota planning. Forecast state never becomes observed support. No dynamic feedback. Read all selected raw prefixes then answer. Initial actual sufficiency may stop at2+2.',
       'deduplication':'Within a question, byte-equivalent reader payloads with the same selected IDs share ONE newly generated reader response. No historical answers reused.',
       'max_successful_tasks':6,'max_started_attempts':7,'concurrency':2,
       'retry':'At most one globally and only exact empty-stdout pre-TLS error. No retry/repair of generated outputs, semantic decisions or wrong answers.',
       'failure_policy':'An invalid parameter response stops both arms for that case; plan/reader failure stops that arm. The other case/arm continues. Preserve every failed output; no case replacement.',
       'metrics':'All-assigned QA metrics plus completed counts; failed actual scores stay null. Support labels read only after inference lock. Cases and arms fully reported; no superiority claim on two exposed cases.',
       'skill_isolation':{'installed':str(c.INSTALLED),'hold':str(HOLD),'hashes':c.tree(c.INSTALLED)},
       'frozen_files':{str(f.relative_to(ROOT)):e.sha(f) for f in files}}
    save(OUT/'protocol.json',p);save(OUT/'prepared-manifest.json',c.tree(OUT))
    print(json.dumps({'prepared_questions':len(qs),'max_generated_tasks':6,'started_tasks':0}),flush=True)


def call(job,instruction):
    global ATTEMPTS,RETRIES
    def once():
        global ATTEMPTS
        with LOCK:assert ATTEMPTS<7;ATTEMPTS+=1
        e.verify_workspace(job);r=e.transport.call(job,WORK/job,instruction,True)
        e.verify_workspace(job);pilot.old.audit_trace(OUT,WORK,job,instruction)
        return r['response']
    try:return once()
    except Exception:
        folder=OUT/'calls'/job
        with LOCK:
            allowed=(RETRIES==0 and (folder/'failed.json').exists() and
                (folder/'stdout.jsonl').read_bytes()==b'' and
                (folder/'stderr.txt').read_text().strip()==pilot.base.TLS_ERROR)
            if allowed:
                archived=OUT/'failed-attempts'/job;archived.parent.mkdir(parents=True,exist_ok=True)
                hashes=c.tree(folder);folder.rename(archived);RETRIES+=1
                save(OUT/'retry-receipt.json',{'job_id':job,'reason':'Exact empty pre-TLS failure only','hashes':hashes})
        if allowed:return once()
        raise


def run():
    bind();p=verify();assert not (OUT/'status.json').exists()
    expected=p['skill_isolation']['hashes'];assert c.tree(c.INSTALLED)==expected and not HOLD.exists()
    STATUS.update(phase='running',questions={q['qid']:{'phase':'pending'} for q in p['questions']});progress()
    shutil.move(str(c.INSTALLED),str(HOLD))
    try:
        jobs={j['qid']:j['job_id'] for j in e.load(OUT/'initial-jobs.json')}
        ranks=e.load(e.RANKS);affinities=e.load(pilot.old.ACTIVE/'affinity-traces-no-labels.json');config=e.load(CONFIG)
        def fail(qid,arm,phase,exc):
            save(OUT/'failures'/qid/f'{arm}.json',{'qid':qid,'arm':arm,'phase':phase,'error_type':type(exc).__name__,'error':str(exc)})
            print(json.dumps({'failed':qid,'arm':arm,'phase':phase,'error':str(exc)}),flush=True)
        def one(q):
            qid=q['qid'];job=jobs[qid];payload=e.load(WORK/job/'input.json');progress(qid,phase='parameters')
            try:
                response=call(job,p['parameter_prompt'])
                preview=archived_preview(payload,ranks[qid],affinities[qid])
                state,parameters=parse_parameters(payload,response,preview,config)
                save(OUT/'parameters'/f'{qid}.json',{'job_id':job,'response':response,'state':state,'preview':preview})
            except Exception as exc:
                for arm in ARMS:fail(qid,arm,'parameters',exc)
                progress(qid,phase='failed');return
            plans={};readers={}
            for arm,params in [('fixed',fixed_parameters(state)),('llm_parameters',parameters)]:
                try:
                    plan=plan_static(state,params,preview,config)
                    if plan['action']=='review':raise ValueError(plan['reason'])
                    save(OUT/'plans'/qid/f'{arm}.json',{'parameters':params,'plan':plan})
                    data,files,ids=pilot.make_payload(qid,q['question'],plan['quotas'],[],reader=True)
                    key=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
                    if key not in readers:
                        rjob=jid('reader-'+arm,qid);packet(rjob,data,files,qid,'reader')
                        readers[key]={'job_id':rjob,'selected_doc_ids':ids,'arms':[]}
                    assert readers[key]['selected_doc_ids']==ids
                    readers[key]['arms'].append(arm);plans[arm]={'plan':plan,'reader_key':key,'ids':ids}
                except Exception as exc:fail(qid,arm,'planning',exc)
            save(OUT/'allocation-locks'/f'{qid}.json',{'plans':plans,'readers':readers,'plans_sha256':c.tree(OUT/'plans'/qid)})
            progress(qid,phase='readers',quotas={a:v['plan']['quotas'] for a,v in plans.items()})
            print(json.dumps({'allocated':qid,'quotas':{a:v['plan']['quotas'] for a,v in plans.items()},'distinct_readers':len(readers)}),flush=True)
            for reader in readers.values():
                try:
                    answer=call(reader['job_id'],p['reader_prompt'])
                    assert not(answer['insufficient_evidence'] and answer['answers'])
                    for arm in reader['arms']:
                        save(OUT/'final'/qid/f'{arm}.json',{'qid':qid,'arm':arm,'quotas':plans[arm]['plan']['quotas'],
                            'parameter_job':job,'reader_job':reader['job_id'],'reader_shared_arms':reader['arms'],
                            'selected_doc_ids':reader['selected_doc_ids'],'response':answer})
                except Exception as exc:
                    for arm in reader['arms']:fail(qid,arm,'reader',exc)
            progress(qid,phase='finished');print(json.dumps({'finished':qid}),flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,p['questions']))
        verify();progress(phase='evaluation');evaluate(p);progress(phase='complete')
    except Exception as exc:progress(phase='runner_failure',error=str(exc));raise
    finally:
        assert not c.INSTALLED.exists() and c.tree(HOLD)==expected
        shutil.move(str(HOLD),str(c.INSTALLED));assert c.tree(c.INSTALLED)==expected
        save(OUT/'skill-restored.json',{'restored':True,'hashes':expected})
    save(OUT/'delivery-manifest.json',c.tree(OUT))


def evaluate(p):
    save(OUT/'inference-lock.json',c.tree(OUT/'calls'))
    labels=e.load(pilot.old.PARENT/'labels-audit-only.json');metrics=e.metric_functions()
    refs={q['qid']:[[str(a['answer']) for a in labels[q['qid']]['answers']]] for q in p['questions']}
    rows=[];sessions=set();usage={};calls=[]
    for f in sorted((OUT/'calls').glob('*/validated.json')):
        job=f.parent.name;index=e.load(OUT/'job-index'/f'{job}.json');receipt=e.load(f)
        instruction=p['parameter_prompt'] if index['stage']=='parameters' else p['reader_prompt']
        session=pilot.old.audit_trace(OUT,WORK,job,instruction);assert session not in sessions;sessions.add(session)
        e.verify_workspace(job)
        for k,v in (receipt.get('usage') or {}).items():usage[k]=usage.get(k,0)+v
        calls.append(dict(index,job_id=job,usage=receipt.get('usage')))
    for q in p['questions']:
        for arm in ARMS:
            f=OUT/'final'/q['qid']/f'{arm}.json'
            if not f.exists():
                rows.append(dict(e.load(OUT/'failures'/q['qid']/f'{arm}.json'),scores=None,answers=None));continue
            r=e.load(f);data,_,ids=pilot.make_payload(q['qid'],q['question'],r['quotas'],[],reader=True)
            assert data==e.load(WORK/r['reader_job']/'input.json') and ids==r['selected_doc_ids']
            assert 'cheap_metadata_preview' not in data and 'parameters' not in data
            assert len(ids)==sum(r['quotas'].values())<=8
            _,scores=metrics['evaluate_predictions']({q['qid']:r['response']['answers']},{q['qid']:refs[q['qid']]})
            rows.append(dict(r,answers=r['response']['answers'],scores=scores[q['qid']],
                support_covered={s.split(':',1)[1] for s in labels[q['qid']]['support_ids']}<=set(ids)))
    summaries={}
    for arm in ARMS:
        subset=[r for r in rows if r['arm']==arm]
        aggregate,_=metrics['evaluate_predictions']({r['qid']:r['answers'] or [] for r in subset},refs)
        summaries[arm]={'assigned':len(subset),'completed':sum(r['scores'] is not None for r in subset),
            'exact_correct':sum(r['scores'] is not None and r['scores']['list_em']==1 for r in subset),
            'all_assigned_metrics':aggregate}
    metadata=[dict(qid=j['qid'],**pilot.metadata_ledger(e.load(OUT/'inputs'/f"{j['job_id']}.json")['cheap_metadata_preview']))
              for j in e.load(OUT/'initial-jobs.json')]
    save(OUT/'evaluation/results.json',rows)
    summary={'arms':summaries,'distinct_validated_tasks':len(sessions),'started_attempts':ATTEMPTS,'empty_tls_retries':RETRIES,
        'usage':usage,'reported_input_plus_output':usage.get('inputTokens',0)+usage.get('outputTokens',0),
        'cache_and_reasoning_separately_reported':True,'generalization_claim':False,'dynamic_feedback_tested':False}
    save(OUT/'evaluation/summary.json',summary);save(OUT/'call-accounting.json',calls);save(OUT/'metadata-accounting.json',metadata)
    assert len(sessions)<=6 and ATTEMPTS<=7
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'))
    globals()[parser.parse_args().command]()
