"""Frozen100 validation: reuse unchanged initial/aggregate logic; defer labels."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/private/tmp/activerank-wide-eval-deps-20261124')
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import mmqa_aggregate30 as base
from activeprobe.aggregate_once import pack
from prepare_mmqa_expansion_validation import quota

POOL=ROOT/'outputs/mmqa-old100-common400-pool-20261130'
OUT=ROOT/'outputs/mmqa-old100-common400-run-20261130'
PRIOR=ROOT/'outputs/mmqa-aggregate30-run-20261126'
SAMPLE=ROOT/'outputs/mmqa-expansion-validation-20261126'
load,sha,write,save=base.load,base.sha,base.write,base.save


CACHE=ROOT/'outputs/mmqa-validation100-run-20261127'
FIRST_RUN=ROOT/'outputs/mmqa-validation300-run-20261130'
ORIGINAL_INVOKE=base.invoke


def invoke_cached(job,data,files,prompt,protocol):
    folder=base.old.packet(job,data,files)
    source=CACHE/'calls'/job
    if (source/'validated.json').exists():
        request=load(source/'request.json')
        matches=(request['core_prompt']==prompt and request['input_text']==(folder/'input.json').read_text()
                 and request['image_hashes']=={name:sha(path) for name,path in files.items()})
        if matches:
            result=base.old.native.validate_trace(source/'stdout.jsonl',CACHE/'inputs'/job,False)
            save(OUT/'cached-calls'/f'{job}.json',dict(source=str(source),source_trace_sha256=sha(source/'stdout.jsonl'),
                input_sha256=sha(folder/'input.json'),image_hashes=request['image_hashes'],usage=result['usage'],
                opened_images=result['opened_images'],new_generation_calls=0))
            return result
    return ORIGINAL_INVOKE(job,data,files,prompt,protocol)


def wait_for_prior():
    while True:
        prior=load(FIRST_RUN/'status.json')
        if prior['status']=='blocked':
            status('blocked',error='Prior300 inference blocked; reconciliation has not started.')
            raise RuntimeError('Prior300 blocked; inspect before dispatching additional calls.')
        if prior['status']=='ours_complete_awaiting_external_selection_seal':
            assert prior['completed']==300 and (FIRST_RUN/'ours-selection-lock.json').exists()
            return
        status('queued_after_fresh300',prior_completed=prior['completed'])
        time.sleep(20)


def status(stage,**extra):
    obj=dict(status=stage,updated_unix=time.time(),assigned=100,
        completed=len(list((OUT/'terminal').glob('*.json'))),
        valid_model_returns=len(list((OUT/'calls').glob('*/validated.json'))),
        attempts=len(base.old.attempts()),support_labels_read=False,**extra)
    temp=OUT/'status.next.json';temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(OUT/'status.json')


def install():
    base.OUT=OUT;base.POOL=POOL;base.status=status;base.install()
    base.invoke=invoke_cached;base.old.invoke=invoke_cached


def prepare():
    assert not OUT.exists()
    for lock in ('preparation-lock.json','corpus-lock.json'):
        for name,h in load(POOL/lock)['hashes'].items():assert sha(POOL/name)==h,name
    assert sha(POOL/'rankings.json')==load(POOL/'rankings-lock.json')['rankings_sha256']
    frozen=load(ROOT/'outputs/mmqa-eight-gain-mechanisms-20261126/frozen-method-manifest.json')
    for name,h in frozen['hashes'].items():assert sha(ROOT/name)==h
    qs=load(POOL/'inference-questions.json')
    assert len(qs)==100 and all(set(q)=={'qid','index','question'} for q in qs)
    assert [q['qid'] for q in qs]==load(SAMPLE/'sample-lock.json')['qids']
    OUT.mkdir()
    tables={t['id']:dict(title=t['title'],table_name=t['table']['table_name'],
        header=[c['column_name'] for c in t['table']['header']],
        rows=[[c['text'] for c in row] for row in t['table']['table_rows']]) for t in load(POOL/'common-tables.json')}
    write(OUT/'common-tables.json',{q['qid']:tables[q['metadata']['table_id']] for q in load(POOL/'questions.json')})
    shutil.copyfile(PRIOR/'legacy-initial-config.json',OUT/'legacy-initial-config.json')
    prior=load(PRIOR/'protocol.json')
    proto={k:prior[k] for k in ('model','effort','config','needs_prompt','parameter_prompt','aggregation_prompt','total_paid_budget',
        'metadata_horizon','initial_depths','checkpoint_paid','methods','initial_procedure','feedback_procedure','comparisons','budget')}
    proto.update(questions=qs,max_model_calls=261,max_attempts=261,max_no_output_transport_retries=0,
        request_start_spacing_seconds=15,concurrency=1,selection=load(SAMPLE/'sample-lock.json'),
        authorization='User approved proceeding with common-corpus reconciliation on20261130; up to261 fresh controller calls after the300-question batch, with39 exact needs-request reuses. No answers or LANCER.',
        transport='Same GPT6astra/high, nativeimages, ephemeral requests, disabledtools/memory. Serial andnoautomatic retries; stop ontransportfailure.',
        failure='Keepall100; unchangedsharedinitialfallback andfeedbackfallback. Threeconsecutiveinitialcontractfailurespauseforaudit. Neverresample orretrysemanticoutputs.',
        label_isolation='Allowed inferencequestionfields index/qid/question only. Never sendQAmetadata,answers,supportlabels,goldranks or evaluatoroutput.',
        scoring='Completeofficialtext+image evidencecoverage. Sealours andexternalGME selections for all100 before readinglabels. Nofinalanswergeneration.',
        external_comparison='SameeligibleH36 pool. GMEoriginalquery unitcosine, originalAdaptive-k cap30/no fill andGMEfixedtop30. GMErawpool embeddings may be cached beforeLLM filters; selection usesonlyfinaleligiblecandidates.',
        training=False,parameter_tuning=False)
    pins=[Path(__file__),Path(base.__file__),Path(base.old.__file__),Path(base.old.native.__file__),
        ROOT/'scripts/mmqa_conditional_acquisition_pilot.py',ROOT/'scripts/prepare_mmqa_expansion_validation.py',
        ROOT/'prompts/aggregate-once-v1.txt',ROOT/'configs/need-conditioned-dependencies-v4.json',
        OUT/'common-tables.json',OUT/'legacy-initial-config.json',PRIOR/'protocol.json',
        SAMPLE/'sample-lock.json',SAMPLE/'old131-fixed-calibration.json']
    pins+=list((ROOT/'activeprobe').glob('*.py'))
    pins+=[POOL/n for n in ('questions.json','inference-questions.json','sample-lock.json','rankings.json','rankings-lock.json',
        'image-embeddings.json','image-receipts.json','asset-quality.json','text-catalog.json','image-catalog.json','corpus-lock.json')]
    pins+=[POOL/'cache-reuse-audit.json']
    pins+=[base.old.MATCH_MODEL/n for n in ('model.safetensors','config.json','tokenizer.json')]
    proto['input_hashes']={str(p):sha(p) for p in pins}
    write(OUT/'protocol.json',proto)
    write(OUT/'evaluation-contract.json',dict(questions=100,context_cap=30,metadata_horizon=36,
        methods=['equal_fixed_prefix','best_global_fixed_prefix','llm_initial_fixed_prefix','joint_dynamic','gme_fixed_top30','gme_adaptive_k'],
        internal_variants=list(base.METHODS),calibrated_fixed_target=load(SAMPLE/'old131-fixed-calibration.json')['selected_for_new_test'],
        denominator='Alllocked100, includingfailures andoutofpool supports; nooutcome exclusions.',
        primary_metric='Completeannotatedtext+image supportcoverage withfrozen exactaliases. Sharedtable fixedbackground.',
        secondary_metrics=['macro_evidencerecall','permodalitycoverage','actualselectedcounts','generationcalls/tokens','pairedwins/losses'],
        intervals='Pairedquery andsharedtablecluster bootstrap10000draws,seed20261127;95% descriptiveintervals.',
        table_groups={q['qid']:q['metadata']['table_id'] for q in load(POOL/'questions.json')},
        qualification='Original100 re-evaluated on the frozen300 corpus. No new questions here. Same frozen method; exact request caches reused. Separate fresh300 subgroup retained.',
        generation_calls_cap=261,lancer_calls=0,answers_generated=False))
    status('prepared');print(json.dumps(dict(prepared=100,max_calls=261)),flush=True)


def comparison_inputs(q,protocol):
    target=OUT/'comparator-plans'/f"{q['qid']}.json"
    if target.exists():return
    if (OUT/'initial-failures'/f"{q['qid']}.json").exists():
        timeline={s:[dict(r,action='read') for r in rs] for s,rs in base.old.record_lists(q).items()}
        initial_counts=dict(text=15,image=15)
    else:
        timeline=load(OUT/'timelines'/f"{q['qid']}.json")
        initial_counts=load(OUT/'initial-plans'/f"{q['qid']}.json")['paid_counts']
    eligible={s:[r['id'] for r in rs if r['action']=='read'] for s,rs in timeline.items()}
    capacity={s:len(ids) for s,ids in eligible.items()}
    fixed=quota(capacity,13,True)
    controls={name:pack(timeline,{s:ids[:counts[s]] for s,ids in eligible.items()}) for name,counts in
        [('equal_fixed_prefix',dict(text=15,image=15)),('best_global_fixed_prefix',fixed),('llm_initial_fixed_prefix',initial_counts)]}
    write(target,dict(**q,timeline=timeline,controls=controls))


def run(limit=None):
    protocol=load(OUT/'protocol.json');base.verify(protocol)
    with (OUT/'runner.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        failures=0
        try:
            for q in protocol['questions']:
                if limit is not None and q['index']>limit:break
                t=base.run_question(q,protocol);comparison_inputs(q,protocol)
                failures=failures+1 if t['failure'] and t['failure']['stage']=='initial' else 0
                status('question_complete',active_index=q['index'])
                if failures>=3:raise RuntimeError('Threeconsecutiveinitialcontractfailures;auditrequired')
            count=len(list((OUT/'terminal').glob('*.json')))
            if count==100:
                save(OUT/'ours-selection-lock.json',{str(p.relative_to(OUT)):sha(p) for sub in ('terminal','comparator-plans') for p in (OUT/sub).glob('*.json')})
                status('ours_complete_awaiting_external_selection_seal')
            else:status('bounded_transport_check_complete',limit=limit)
        except BaseException as exc:status('blocked',error=repr(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--limit',type=int);p.add_argument('--wait-for-300',action='store_true');a=p.parse_args()
    install()
    if a.action=='prepare':prepare()
    else:
        if a.wait_for_300:wait_for_prior()
        run(a.limit)
