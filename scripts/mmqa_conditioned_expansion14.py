"""All remaining14 cases, corrected static head, allocation/reader metrics split.

Reuses the frozen paired executor with explicit run-scoped bindings. Historical
scripts, inputs and outputs are never edited. No dynamic-update claim is made.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import mmqa_conditioned_static_pair as base
from activeprobe.conditioned_retrieval_plan import plan_static
from activeprobe.budget_outcome_audit import diagnose

PRIOR=base.OUT
OUT=ROOT/'outputs/mmqa-conditioned-expansion14-20261120'
WORK=Path('/private/tmp/activerank-mmqa-conditioned-expansion14-20261120')
HOLD=Path('/private/tmp/activerank-conditioned-expansion14-skill-hold-20261120')
e,c,pilot,save=base.e,base.c,base.pilot,base.save
ARMS=base.ARMS


def configure():
    base.OUT,base.WORK,base.HOLD=OUT,WORK,HOLD
    base.plan_static=plan_static
    base.call=call
    base.evaluate=evaluate
    base.jid=lambda kind,qid:hashlib.sha256(('conditioned-expansion14-v1:'+kind+':'+qid).encode()).hexdigest()[:20]
    base.bind()


def prepare():
    configure();assert not OUT.exists()
    sources=[(PRIOR,'final-delivery-manifest.json'),(pilot.old.PARENT,'delivery-manifest.json'),
             (pilot.old.ACTIVE,'delivery-manifest.json'),(pilot.METADATA,'delivery-manifest.json')]
    for directory,manifest in sources:
        for name,digest in e.load(directory/manifest).items():assert e.sha(directory/name)==digest,name
    population=e.load(pilot.old.PARENT/'protocol.json')['questions']
    excluded=[q['qid'] for q in e.load(PRIOR/'protocol.json')['questions']]
    qs=[q for q in population if q['qid'] not in excluded]
    assert len(qs)==14 and len({q['qid'] for q in qs})==14
    jobs_by_q={j['qid']:j['job_id'] for j in e.load(pilot.old.PARENT/'query-jobs.json')}
    jobs=[]
    for q in qs:
        qid=q['qid'];needs=e.load(pilot.old.PARENT/'inputs'/f'{jobs_by_q[qid]}.json')['frozen_requirements']
        data,files,_=pilot.make_payload(qid,q['question'],{'text':2,'image':2},needs)
        job=base.jid('parameters',qid);base.packet(job,data,files,qid,'parameters')
        jobs.append({'qid':qid,'job_id':job})
    save(OUT/'initial-jobs.json',jobs)
    save(OUT/'sample-lock.json',{'population_qids':[q['qid'] for q in population],
        'excluded_prior_pair':excluded,'selected_qids':[q['qid'] for q in qs],
        'selection':'All remaining cases in parent order; no filtering by prior QA, annotation reachability or predicted benefit.'})
    prior=e.load(PRIOR/'protocol.json')
    files=[ROOT/name for name in prior['frozen_files']]
    files += [Path(__file__),Path(base.__file__),ROOT/'activeprobe/conditioned_retrieval_plan.py',
              ROOT/'activeprobe/budget_outcome_audit.py',ROOT/'tests/test_conditioned_retrieval_plan.py',
              ROOT/'tests/test_budget_outcome_audit.py']+[d/m for d,m in sources]
    protocol={
        'questions':qs,'arms':list(ARMS),'model':prior['model'],
        'parameter_prompt':prior['parameter_prompt'],'reader_prompt':prior['reader_prompt'],
        'selection':'All14 remaining exposed development questions, excluding the prior2 paired-test cases. Report separately; not held out.',
        'comparison':prior['comparison'],
        'method':prior['method']+' Corrected computation-kind exclusion in retrieval scoring, already audited on the prior pair with identical final contexts.',
        'deduplication':prior['deduplication'],'max_successful_tasks':42,'max_started_attempts':45,'concurrency':2,
        'retry':'At most3 globally, at most1 per job, only exact empty-stdout pre-TLS failure. No semantic resampling or response repair.',
        'failure_policy':prior['failure_policy']+' Every assigned arm remains in reporting. Reader failures do not erase a valid committed allocation.',
        'primary_allocation_metrics':['Complete annotated-support coverage of committed prefixes',
            'Coverage among annotation-feasible questions','Paired coverage gains/losses',
            'Quota differences and raw records selected'],
        'secondary_metrics':['Official EM/F1 with all-assigned denominator','Completed-reader metrics',
            'Covered-but-not-exact count (reader/evidence-contract diagnostic, not allocation miss)',
            'Generation/planning/reader failures separately','Task/token and metadata ledgers'],
        'label_policy':'Labels loaded only after all calls finish and inference files are sealed. Coverage is annotation-based; supports may be non-exhaustive. Unreachable gold supports do not prove that no valid answer is possible.',
        'skill_isolation':{'installed':str(c.INSTALLED),'hold':str(HOLD),'hashes':c.tree(c.INSTALLED)},
        'frozen_files':{str(f.relative_to(ROOT)):e.sha(f) for f in files}}
    save(OUT/'protocol.json',protocol);save(OUT/'prepared-manifest.json',c.tree(OUT))
    print(json.dumps({'prepared_questions':14,'max_generated_tasks':42,'excluded_prior_questions':2,'model_calls_started':0}),flush=True)


def call(job,instruction):
    def once():
        with base.LOCK:
            assert base.ATTEMPTS<45
            base.ATTEMPTS+=1
        e.verify_workspace(job);r=e.transport.call(job,WORK/job,instruction,True)
        e.verify_workspace(job);pilot.old.audit_trace(OUT,WORK,job,instruction)
        return r['response']
    try:return once()
    except Exception:
        folder=OUT/'calls'/job
        with base.LOCK:
            allowed=(base.RETRIES<3 and (folder/'failed.json').exists() and
                (folder/'stdout.jsonl').read_bytes()==b'' and
                (folder/'stderr.txt').read_text().strip()==pilot.base.TLS_ERROR)
            if allowed:
                archived=OUT/'failed-attempts'/job;archived.parent.mkdir(parents=True,exist_ok=True)
                hashes=c.tree(folder);folder.rename(archived);base.RETRIES+=1
                save(OUT/'retry-receipts'/f'{job}.json',{'reason':'Exact empty pre-TLS failure only','hashes':hashes})
        if allowed:return once()
        raise


def evaluate(p):
    save(OUT/'inference-lock.json',c.tree(OUT/'calls'))
    labels=e.load(pilot.old.PARENT/'labels-audit-only.json');metrics=e.metric_functions();ranks=e.load(e.RANKS)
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
        qid=q['qid'];ranking={'text':ranks[qid]['text'],'image':ranks[qid]['image_clip']}
        support={s.split(':',1)[1] for s in labels[qid]['support_ids']}
        lock_path=OUT/'allocation-locks'/f'{qid}.json';lock=e.load(lock_path) if lock_path.exists() else {'plans':{}}
        for arm in ARMS:
            f=OUT/'final'/qid/f'{arm}.json';quota=lock['plans'].get(arm,{}).get('plan',{}).get('quotas')
            if f.exists():
                row=e.load(f)
                assert row['quotas']==quota
                data,_,ids=pilot.make_payload(qid,q['question'],quota,[],reader=True)
                assert data==e.load(WORK/row['reader_job']/'input.json') and ids==row['selected_doc_ids']
                assert 'cheap_metadata_preview' not in data and 'parameters' not in data
                assert len(ids)==sum(quota.values())<=8
                _,scores=metrics['evaluate_predictions']({qid:row['response']['answers']},{qid:refs[qid]})
                row.update(scores=scores[qid],answers=row['response']['answers'],pipeline_status='completed')
            else:
                row=e.load(OUT/'failures'/qid/f'{arm}.json')
                row.update(scores=None,answers=None,pipeline_status='failed')
            row.update(question=q['question'],committed_quotas=quota,
                       **diagnose(support,ranking,quota,row['scores']))
            rows.append(row)
    summaries={}
    for arm in ARMS:
        subset=[r for r in rows if r['arm']==arm];completed=[r for r in subset if r['scores'] is not None]
        allocated=[r for r in subset if r['committed_quotas'] is not None]
        feasible=[r for r in subset if r['annotated_support_feasible']]
        aggregate,_=metrics['evaluate_predictions']({r['qid']:r['answers'] or [] for r in subset},refs)
        complete_metrics=None
        if completed:complete_metrics,_=metrics['evaluate_predictions']({r['qid']:r['answers'] for r in completed},{r['qid']:refs[r['qid']] for r in completed})
        summaries[arm]={'assigned':len(subset),'allocations_completed':len(allocated),'readers_completed':len(completed),
            'annotated_support_covered':sum(r['selected_prefix_support_covered'] is True for r in subset),
            'allocation_coverage_denominator':len(allocated),'annotation_feasible_assigned':len(feasible),
            'feasible_allocations_completed':sum(r['committed_quotas'] is not None for r in feasible),
            'feasible_support_covered':sum(r['selected_prefix_support_covered'] is True for r in feasible),
            'covered_but_not_exact':sum(r['scores'] is not None and r['scores']['list_em']!=1 and r['selected_prefix_support_covered'] for r in subset),
            'exact_correct':sum(r['scores']['list_em']==1 for r in completed),
            'all_assigned_qa_metrics':aggregate,'completed_reader_metrics':complete_metrics,
            'diagnostic_categories':dict(Counter(r['diagnostic_category'] for r in subset)),
            'failures_by_phase':dict(Counter(r.get('phase') for r in subset if r['pipeline_status']=='failed')),
            'raw_records_selected':sum(sum(r['committed_quotas'].values()) for r in allocated),
            'early_allocations':sum(sum(r['committed_quotas'].values())<8 for r in allocated)}
    paired=[]
    for q in p['questions']:
        a,b=[next(r for r in rows if r['qid']==q['qid'] and r['arm']==arm) for arm in ARMS]
        comparable=a['committed_quotas'] is not None and b['committed_quotas'] is not None
        paired.append({'qid':q['qid'],'comparable_allocations':comparable,
            'quotas_differ':a['committed_quotas']!=b['committed_quotas'] if comparable else None,
            'fixed_covered':a['selected_prefix_support_covered'],'llm_covered':b['selected_prefix_support_covered'],
            'llm_coverage_gain':comparable and b['selected_prefix_support_covered'] and not a['selected_prefix_support_covered'],
            'llm_coverage_loss':comparable and a['selected_prefix_support_covered'] and not b['selected_prefix_support_covered'],
            'reader_shared':a.get('reader_job')==b.get('reader_job') if a.get('reader_job') and b.get('reader_job') else None})
    summary={'arms':summaries,'paired_comparable_allocations':sum(r['comparable_allocations'] for r in paired),
        'paired_quota_differences':sum(r['quotas_differ'] is True for r in paired),
        'llm_coverage_gains':sum(r['llm_coverage_gain'] for r in paired),'llm_coverage_losses':sum(r['llm_coverage_loss'] for r in paired),
        'distinct_validated_tasks':len(sessions),'started_attempts':base.ATTEMPTS,'empty_tls_retries':base.RETRIES,
        'usage':usage,'reported_input_plus_output':usage.get('inputTokens',0)+usage.get('outputTokens',0),
        'prior_two_reported_separately':True,'generalization_claim':False,'dynamic_feedback_tested':False,
        'interpretation':'Covered-but-wrong answers are not counted as allocation misses. Annotation coverage is a proxy, not a guarantee of complete semantic sufficiency. All assigned cases retained; failed QA remains null.'}
    metadata=[dict(qid=j['qid'],**pilot.metadata_ledger(e.load(OUT/'inputs'/f"{j['job_id']}.json")['cheap_metadata_preview']))
              for j in e.load(OUT/'initial-jobs.json')]
    save(OUT/'evaluation/results.json',rows);save(OUT/'evaluation/summary.json',summary);save(OUT/'evaluation/paired.json',paired)
    save(OUT/'call-accounting.json',calls);save(OUT/'metadata-accounting.json',metadata)
    assert len(sessions)<=42 and base.ATTEMPTS<=45
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'))
    command=parser.parse_args().command
    if command=='prepare':prepare()
    else:configure();base.run()
