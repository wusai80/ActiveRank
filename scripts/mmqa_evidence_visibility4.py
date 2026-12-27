"""Four paired fresh visibility probes; eight actual calls, frozen selector.

Same Q/table/metadata/paid ledger; vary only body/pixel visibility. Remove old
needs and quota recommendations from BOTH arms to avoid direct summary leakage.
Upstream candidate generation/checkpoint is still conditioned on cached work.
"""
import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.aggregate_once import validate,continue_selection
from mmqa_conditional_acquisition_pilot import command
import mmqa_gpt_native_transport as native

OUT=ROOT/'outputs/mmqa-evidence-visibility4-20261126'
PROMPT=ROOT/'prompts/aggregate-evidence-visibility-v1.txt'
CASES=[('original64',51,'mmqa-cached19-completion-20261126','C11','visual_city_to_founder'),
       ('aggregate30',12,'mmqa-aggregate30-run-20261126','A12F','scoped_flag_to_participation'),
       ('aggregate30',7,'mmqa-aggregate30-run-20261126','A07F','joint_priority_quota'),
       ('confirmation37',10,'mmqa-aggregate-once8-20261126','A10','generic_alias_explanation_control')]
load=lambda p:json.loads(p.read_text())
write=native.write


def structural_view(data):
    """Both modes may cite visible metadata IDs; semantic entailment audited separately."""
    view=deepcopy(data)
    view['documents']=[d for d in data['documents'] if d['id']=='C01']+data['paid_metadata']
    view['images']=[]
    return view


def stripped_view(data):
    x=deepcopy(data);x.pop('evidence_visibility');x['images']=[]
    for d in x['documents']:
        if d['id']!='C01':d.pop('content',None)
    return x


def status(stage,**extra):
    p=OUT/'status.next.json';p.write_text(json.dumps(dict(status=stage,updated_unix=time.time(),assigned=8,
        completed=len(list((OUT/'terminal').glob('*.json'))),model_returns=len(list((OUT/'calls').glob('*/validated.json'))),**extra),indent=2)+'\n');p.replace(OUT/'status.json')


def prepare():
    assert not OUT.exists();OUT.mkdir()
    mechanism=ROOT/'outputs/mmqa-eight-gain-mechanisms-20261126'
    records={(p['batch'],p['index']):p for p in load(mechanism/'counterfactual-plans.json')}
    pins={Path(__file__),PROMPT,Path(native.__file__),ROOT/'scripts/mmqa_conditional_acquisition_pilot.py',
        mechanism/'counterfactual-plans.json',mechanism/'frozen-method-manifest.json'}
    jobs=[];paired=[]
    for n,(batch,index,folder,oldjob,reason) in enumerate(CASES,1):
        oldroot=ROOT/'outputs'/folder;src=oldroot/'inputs'/oldjob;inp=src/'input.json';pins.add(inp)
        old=load(inp);p=records[batch,index];qid=p['qid']
        fields=('id','library','title','rank')
        paid=[{k:d[k] for k in fields} for d in old['documents']+old['images'] if d['id']!='C01']
        paid.sort(key=lambda r:(r['library'],r['rank'],r['id']))
        assert len(paid)==len({r['id'] for r in paid})==8
        cfgpath=oldroot/'protocol.json';pins.add(cfgpath);cfg=load(cfgpath).get('config')
        if cfg is None:
            cfgpath=oldroot/'prepared'/f'{oldjob}.json';pins.add(cfgpath);cfg=load(cfgpath)['config']
        arm_data={}
        # Counterbalance temporal ordering without selecting on new outputs.
        modes=['full','metadata_only'] if n%2 else ['metadata_only','full']
        for mode in modes:
            job=f'P{n:02}'+('F' if mode=='full' else 'M');dest=OUT/'inputs'/job;dest.mkdir(parents=True)
            data={k:deepcopy(old[k]) for k in ('question','documents','images','remaining_metadata','total_paid_budget',
                'already_paid_counts','remaining_budget','metadata_horizon','common_table_is_fixed_background')}
            data.update(evidence_visibility=mode,paid_metadata=paid,
                ledger='The eight paid_metadata records remain selected and charged in both visibility modes. Only additional source quotas may change. Hidden content is not an observation. C01 is shared fixed background.')
            if mode=='metadata_only':
                for d in data['documents']:
                    if d['id']!='C01':d.pop('content',None)
                data['images']=[]
            else:
                for im in data['images']:
                    pins.add(src/im['file']);shutil.copyfile(src/im['file'],dest/im['file'])
            assert 'initial_requirements' not in data and 'original_total_quotas' not in data
            write(dest/'input.json',data)
            write(OUT/'input-locks'/f'{job}.json',{x.name:native.sha(x) for x in dest.iterdir()})
            spec=dict(job=job,mode=mode,qid=qid,batch=batch,index=index,question=p['question'],
                timeline=p['timeline'],checkpoint=p['checkpoint'],config=cfg,
                fixed_quota=p['original_quota'],fallback=p['methods']['no_feedback_fixed'],
                cached_original_full=p['methods']['full'])
            write(OUT/'prepared'/f'{job}.json',spec)
            jobs.append({k:spec[k] for k in ('job','mode','qid','batch','index','question')});arm_data[mode]=data
        assert stripped_view(arm_data['full'])==stripped_view(arm_data['metadata_only'])
        paired.append(dict(pair=n,qid=qid,batch=batch,index=index,diagnostic_reason=reason))
    pins.update((OUT/'prepared').glob('*.json'));pins.update((OUT/'input-locks').glob('*.json'))
    pins.update(ROOT/'activeprobe'/name for name in ('aggregate_once.py','metadata_jump_probe.py','need_conditioned_online.py'))
    write(OUT/'protocol.json',dict(jobs=jobs,pairs=paired,model=native.MODEL,effort=native.EFFORT,
        max_calls=8,automatic_retries=False,request_spacing_seconds=15,training=False,total_paid_budget=30,metadata_horizon=36,
        authorization='User approved continuing the minimal paid-evidence versus question/table/metadata diagnostic. Four predeclared cases, two fresh calls each, no extra initial calls.',
        design='Same prompt, table, paid IDs/titles/ranks, candidates, cheap cues, ledger, model and selector. Only visibility mode, paid text bodies and actual image attachments vary. No cached initial needs/hypotheses/summaries or original quota recommendations sent in either arm.',
        cache_policy='Reuse frozen packets/assets/selector and upstream initial state. Original full responses are secondary references only, since the new common prompt removes initial needs in both modes; do not substitute them for the fresh full arm.',
        upstream_limitation='Candidate eligibility, ranking, metadata cues and eight-record checkpoint remain those from the evidence-conditioned upstream pipeline. This measures incremental visibility at a fixed checkpoint, not an end-to-end evidence-free retriever.',
        sampling='Four deliberately selected exposed mechanism cases: three substantive/joint probes and one generic-alias control. Not a random sample or generalization estimate. No case replacement after outputs.',
        validation='Same output schema/allocator with structural citation universe extended to visible paid_metadata IDs in both arms. Metadata IDs support labels only; manually audit for fabricated unseen observations. No semantic retry or repair.',
        evaluation='Seal all eight selections before label evaluation. Report full versus metadata-only official support coverage, per-source quotas, candidate decisions and token usage. Also replay each response under original fixed quotas as an ablation. No final answer calls.',
        failures='Transport error stops dispatch; do not repeat a started request. Invalid response falls back to the same frozen no-feedback plan. Preserve all failures.',
        input_hashes={str(p):native.sha(p) for p in sorted(pins)}))
    status('prepared');print(json.dumps(dict(prepared=8,pairs=4,max_calls=8)),flush=True)


def verify(proto):
    for p,h in proto['input_hashes'].items():assert native.sha(p)==h,p
    for j in proto['jobs']:
        folder=OUT/'inputs'/j['job']
        assert load(OUT/'input-locks'/f"{j['job']}.json")=={x.name:native.sha(x) for x in folder.iterdir()}


def run():
    native.OUT=OUT;native.command=command;proto=load(OUT/'protocol.json');verify(proto)
    for j in proto['jobs']:
        job=j['job'];target=OUT/'terminal'/f'{job}.json'
        if target.exists():continue
        call=OUT/'calls'/job
        if (call/'started.json').exists() and not (call/'validated.json').exists():
            receipt=native.validate_trace(call/'stdout.jsonl',OUT/'inputs'/job,False);receipt['wall_seconds']=None
            write(call/'validated.json',receipt)
        if not (call/'validated.json').exists():
            assert len(list((OUT/'calls').glob('*/started.json')))<8
            last=max((load(p)['started_unix'] for p in (OUT/'calls').glob('*/started.json')),default=0)
            while time.time()<last+15:time.sleep(min(5,last+15-time.time()))
        status('model_running',active_job=job)
        try:receipt=native.call(job,OUT/'inputs'/job,PROMPT.read_text())
        except Exception as exc:status('transport_blocked',active_job=job,error=str(exc));raise
        data=load(OUT/'inputs'/job/'input.json');spec=load(OUT/'prepared'/f'{job}.json');failure=None;response=None
        try:response=validate(receipt['response'],structural_view(data))
        except Exception as exc:failure=dict(stage='response_contract',error=repr(exc))
        if response is None:full=fixed=spec['fallback']
        else:
            full=continue_selection(spec['timeline'],spec['checkpoint'],response['additional_quota'],response['candidate_decisions'],spec['config'])
            counts={s:spec['fixed_quota'][s]-len(spec['checkpoint'][s]) for s in spec['checkpoint']}
            fixed=continue_selection(spec['timeline'],spec['checkpoint'],counts,response['candidate_decisions'],spec['config'])
        assert sum(full['paid_counts'].values())<=30
        write(target,dict(**j,failure=failure,stop=response['stop'] if response else None,
            methods=dict(joint=full,fixed_quota_priorities=fixed,cached_original_full=spec['cached_original_full'])))
        print(json.dumps(dict(job=job,failure=failure,stop=response['stop'] if response else None,paid=full['paid_counts'])),flush=True)
        status('running')
    evaluate(proto)


def evaluate(proto):
    verify(proto);paths=[OUT/'terminal'/f"{j['job']}.json" for j in proto['jobs']]
    assert all(p.exists() for p in paths)
    lock={p.name:native.sha(p) for p in paths}
    if (OUT/'inference-lock.json').exists():assert load(OUT/'inference-lock.json')==lock
    else:write(OUT/'inference-lock.json',lock)
    ids={j['qid'] for j in proto['jobs']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    rows=[];usage={mode:Counter() for mode in ('full','metadata_only')}
    for path in paths:
        t=load(path);spec=load(OUT/'prepared'/f"{t['job']}.json")
        support={s:{e['doc_id'] for e in gold[t['qid']] if e['doc_part']==s} for s in ('text','image')}
        scores={}
        for name,sel in t['methods'].items():
            for s in support:
                chosen=sel['details'][s]['read_ids'];byid={r['id']:r for r in spec['timeline'][s]}
                assert len(chosen)==len(set(chosen))==sel['paid_counts'][s]
                assert set(spec['checkpoint'][s])<=set(chosen)
                docs={byid[i]['doc_id'] for i in chosen}
                docs|={r['doc_id'] for r in spec['timeline'][s] if r['action']=='exact_alias' and r['representative'] in chosen}
                assert docs==set(sel['selected_doc_ids'][s])
            scores[name]=dict(covered=all(w<=set(sel['selected_doc_ids'][s]) for s,w in support.items()),
                paid_counts=sel['paid_counts'],missing={s:sorted(w-set(sel['selected_doc_ids'][s])) for s,w in support.items()})
        rec=load(OUT/'calls'/t['job']/'validated.json');usage[t['mode']].update(rec['usage'])
        rows.append(dict(**{k:v for k,v in t.items() if k!='methods'},outcomes=scores))
    bykey={(r['qid'],r['mode']):r for r in rows};summary=dict(cases=4,new_calls=8,failures=[r['job'] for r in rows if r['failure']],
        modes={mode:dict(coverage={m:sum(r['mode']==mode and r['outcomes'][m]['covered'] for r in rows) for m in rows[0]['outcomes']},
            usage=dict(u)) for mode,u in usage.items()},full_wins=[],full_losses=[],answer_accuracy_measured=False)
    for qid in ids:
        f=bykey[qid,'full'];m=bykey[qid,'metadata_only'];ref={k:f[k] for k in ('qid','batch','index')}
        if f['outcomes']['joint']['covered'] and not m['outcomes']['joint']['covered']:summary['full_wins'].append(ref)
        if not f['outcomes']['joint']['covered'] and m['outcomes']['joint']['covered']:summary['full_losses'].append(ref)
    write(OUT/'results.json',rows);write(OUT/'summary.json',summary);status('complete',summary=summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);args=p.parse_args()
    if args.action=='prepare':prepare()
    else:
        with (OUT/'runner.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
