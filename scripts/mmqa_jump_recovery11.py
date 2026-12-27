"""Label-selected recovery diagnostic: actual single-LLM feedback at B40/B50.

No training, no oracle allocation, no outcome-driven retries or replacements.
The same archived paid evidence is supplied independently for both budgets.
"""
import argparse
from collections import Counter
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from PIL import Image, ImageOps
from activeprobe.aggregate_once import continue_selection, pack, validate
from mmqa_conditional_acquisition_pilot import command
import mmqa_gpt_native_transport as native

OUT=ROOT/'outputs/mmqa-jump-recovery11-20261126'
AUDIT=ROOT/'outputs/mmqa-jump-budget131-20261126'
BATCHES={
 'original64':('mmqa-wide64-dynamic-20261124','mmqa-wide64-pool-20261124'),
 'aggregate30':('mmqa-aggregate30-run-20261126','mmqa-aggregate30-pool-20261126'),
}
METHODS=('static_jump','candidate_only','candidate_stop','joint_dynamic')
load=lambda p:json.loads(p.read_text())
write=native.write


def status(stage,**extra):
    p=OUT/'status.next.json'
    p.write_text(json.dumps(dict(status=stage,updated_unix=time.time(),assigned=22,
        completed=len(list((OUT/'terminal').glob('*.json'))),
        model_returns=len(list((OUT/'calls').glob('*/validated.json'))),**extra),indent=2)+'\n')
    p.replace(OUT/'status.json')


def prepare():
    assert not OUT.exists();OUT.mkdir()
    audit=load(AUDIT/'interpretation.json');cases=audit['candidate_cases']
    assert len(cases)==11
    plans={p['qid']:p for p in load(AUDIT/'plans.json')}
    prompt=(ROOT/'prompts/aggregate-once-v1.txt').read_text()
    assert 'exactly eight already-paid text/image records' in prompt
    prompt=prompt.replace('exactly eight already-paid text/image records','already-paid text/image records counted in already_paid_counts')
    (OUT/'prompt.txt').write_text(prompt)
    pins={Path(__file__),Path(native.__file__),ROOT/'scripts/mmqa_conditional_acquisition_pilot.py',
          ROOT/'activeprobe/aggregate_once.py',ROOT/'activeprobe/metadata_jump_probe.py',
          ROOT/'prompts/aggregate-once-v1.txt',AUDIT/'plans.json',AUDIT/'interpretation.json'}
    resources={};jobs=[]
    for pos,c in enumerate(cases,1):
        batch=c['batch'];p=plans[c['qid']];qid=p['qid']
        if batch not in resources:
            rn,pn=BATCHES[batch];run=ROOT/'outputs'/rn;pool=ROOT/'outputs'/pn
            resources[batch]=(run,pool,{s:{x['id']:x for x in load(pool/f'{s}-catalog.json')} for s in ('text','image')},
                              load(pool/'image-receipts.json')['files'],load(run/'common-tables.json'),load(run/'protocol.json')['config'])
            pins.update([pool/'text-catalog.json',pool/'image-catalog.json',pool/'image-receipts.json',run/'common-tables.json',run/'protocol.json'])
        run,pool,cats,receipts,tables,cfg=resources[batch]
        ip=run/'initial'/f'{qid}.json';initial=load(ip);pins.add(ip)
        documents=[];images=[];files={}
        byid={s:{r['id']:r for r in p['timeline'][s]} for s in ('text','image')}
        for s in ('text','image'):
            for rid in p['paid'][s]:
                r=byid[s][rid];common=dict(id=rid,library=s,title=r['title'],rank=r['rank'])
                if s=='text':documents.append(dict(common,content=cats[s][r['doc_id']]['text']))
                else:
                    name=rid+'.png';receipt=receipts[r['doc_id']]
                    src=Path(receipt['path']);assert native.sha(src)==receipt['sha256'];pins.add(src)
                    target=OUT/'canonical-images'/f"{r['doc_id']}.png";target.parent.mkdir(exist_ok=True)
                    if not target.exists():
                        with Image.open(src) as im:
                            rgba=ImageOps.exif_transpose(im).convert('RGBA')
                            Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB').save(target)
                    images.append(dict(common,file=name));files[name]=target
        table=tables[qid]
        content='\n'.join([table['title'],table['table_name'],' | '.join(table['header'])]+[' | '.join(row) for row in table['rows']])
        documents.append(dict(id='C01',library='table',title=table['title'],content=content))
        fields=('id','title','rank','scope_match','question_match','cross_source_match')
        remaining={s:[{k:r[k] for k in fields if k in r} for r in rows if r['action']=='read' and r['id'] not in p['paid'][s]] for s,rows in p['timeline'].items()}
        for budget in ([40,50] if pos%2 else [50,40]):
            job=f'R{pos:02}B{budget}';folder=OUT/'inputs'/job;folder.mkdir(parents=True)
            paid={s:len(ids) for s,ids in p['paid'].items()}
            data=dict(question=p['question'],documents=documents,images=images,
                initial_requirements=initial['state']['requirements'],remaining_metadata=remaining,
                total_paid_budget=budget,already_paid_counts=paid,remaining_budget=budget-sum(paid.values()),
                metadata_horizon=36,common_table_is_fixed_background=True,original_total_quotas=paid,
                ledger='Every supplied original text/image record is already charged once and irrevocable. C01 is fixed background. Unread candidates expose only native title/rank/cheap cues. No unseen contents or pixels are supplied.')
            write(folder/'input.json',data)
            for name,src in files.items():shutil.copyfile(src,folder/name)
            write(OUT/'input-locks'/f'{job}.json',{x.name:native.sha(x) for x in folder.iterdir()})
            control=p['plans'][str(budget)]['resume_jump_initial_share']
            spec=dict(job=job,budget=budget,index=c['index'],batch=batch,qid=qid,question=p['question'],
                paid=p['paid'],timeline=p['timeline'],config=cfg,control=control)
            write(OUT/'prepared'/f'{job}.json',spec)
            jobs.append({k:spec[k] for k in ('job','budget','index','batch','qid','question')})
    pins.add(OUT/'prompt.txt')
    pins.update((OUT/'prepared').glob('*.json'));pins.update((OUT/'input-locks').glob('*.json'))
    write(OUT/'protocol.json',dict(jobs=jobs,model=native.MODEL,effort=native.EFFORT,max_calls=22,
        new_initial_calls=0,max_feedback_calls=22,automatic_retries=False,request_spacing_seconds=15,
        training=False,metadata_horizon=36,
        authorization='User asked to verify whether the current method reaches the diagnosed recoverable questions; 11 paired B40/B50 same-model feedbacks, public evidence only.',
        selection='All11 label-selected recovery cases from the preceding131 audit. Diagnostic sample, not held-out efficacy. No replacement or case-specific tuning.',
        checkpoint='All records selected by the latest archived B30 plan, now actually supplied to the feedback model and irrevocably charged. Same evidence for both budgets. Most have30 records; case new30/10 has8. This is recovery from a historical checkpoint, not a fresh end-to-end rollout.',
        prompt_change='Only replace the literal exactly-eight input count by the supplied already_paid_counts; algorithmic instructions and schema unchanged.',
        arms={'static_jump':'Frozen no-new-feedback initial-share continuation from preceding audit.',
              'candidate_only':'Fresh candidate priorities, control source counts, ignore stop.',
              'candidate_stop':'Same control counts and priorities, honor fresh stop.',
              'joint_dynamic':'Fresh priorities, stop and source counts from actual model response.'},
        costs='Count every supplied evidence record once per arm. Model input/output tokens reported separately; B40/B50 selected tails are offline plans, no final reader or repeated feedback calls.',
        failures='Semantic invalid output: retain shared control in all arms, no resampling. Transport error: stop dispatch; never silently repeat a started call.',
        evaluation='Freeze all22 terminals before loading official support labels. Primary full official support-ID coverage; no answer accuracy or semantic sufficiency claim.',
        input_hashes={str(x):native.sha(x) for x in sorted(pins)}))
    status('prepared');print(json.dumps(dict(prepared=22,questions=11,max_calls=22)),flush=True)


def verify(proto):
    for p,h in proto['input_hashes'].items():assert native.sha(p)==h,p
    for j in proto['jobs']:
        folder=OUT/'inputs'/j['job']
        assert load(OUT/'input-locks'/f"{j['job']}.json")=={p.name:native.sha(p) for p in folder.iterdir()}


def run():
    native.OUT=OUT;native.command=command
    proto=load(OUT/'protocol.json');verify(proto)
    for j in proto['jobs']:
        job=j['job'];target=OUT/'terminal'/f'{job}.json'
        if target.exists():continue
        call=OUT/'calls'/job
        if (call/'started.json').exists() and not (call/'validated.json').exists():
            receipt=native.validate_trace(call/'stdout.jsonl',OUT/'inputs'/job,False)
            receipt['wall_seconds']=None;write(call/'validated.json',receipt)
        if not (call/'validated.json').exists():
            assert len(list((OUT/'calls').glob('*/started.json')))<22
            last=max((load(p)['started_unix'] for p in (OUT/'calls').glob('*/started.json')),default=0)
            while time.time()<last+15:time.sleep(min(5,last+15-time.time()))
        status('model_running',active_job=job)
        try:receipt=native.call(job,OUT/'inputs'/job,(OUT/'prompt.txt').read_text())
        except Exception as exc:
            status('transport_blocked',active_job=job,error=str(exc));raise
        data=load(OUT/'inputs'/job/'input.json');spec=load(OUT/'prepared'/f'{job}.json')
        failure=None;response=None
        try:response=validate(receipt['response'],data)
        except Exception as exc:failure=dict(stage='feedback_contract',error=repr(exc))
        control=spec['control'];cp=spec['paid'];tl=spec['timeline'];cfg=spec['config']
        if response is None:methods={m:control for m in METHODS}
        else:
            fixed={s:control['paid_counts'][s]-len(cp[s]) for s in cp}
            candidate=continue_selection(tl,cp,fixed,response['candidate_decisions'],cfg)
            stopped=pack(tl,cp) if response['stop'] else candidate
            joint=continue_selection(tl,cp,response['additional_quota'],response['candidate_decisions'],cfg)
            methods=dict(static_jump=control,candidate_only=candidate,candidate_stop=stopped,joint_dynamic=joint)
        for m in methods.values():
            assert sum(m['paid_counts'].values())<=j['budget']
            assert all(set(cp[s])<=set(m['details'][s]['read_ids']) for s in cp)
        write(target,dict(**j,methods=methods,failure=failure,stop=response['stop'] if response else None))
        print(json.dumps(dict(job=job,stop=response['stop'] if response else None,failure=failure,
            paid={m:x['paid_counts'] for m,x in methods.items()})),flush=True)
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
    rows=[];usage=Counter();checks=0
    for path in paths:
        t=load(path);spec=load(OUT/'prepared'/f"{t['job']}.json")
        supports={s:{e['doc_id'] for e in gold[t['qid']] if e['doc_part']==s} for s in ('text','image')}
        outcomes={}
        for method,selection in t['methods'].items():
            for s in supports:
                chosen=selection['details'][s]['read_ids'];byid={r['id']:r for r in spec['timeline'][s]}
                assert len(set(chosen))==len(chosen)==selection['paid_counts'][s]
                assert set(spec['paid'][s])<=set(chosen)
                docs={byid[i]['doc_id'] for i in chosen}
                docs|={r['doc_id'] for r in spec['timeline'][s] if r['action']=='exact_alias' and r['representative'] in chosen}
                assert docs==set(selection['selected_doc_ids'][s]);checks+=1
            outcomes[method]=dict(covered=all(w<=set(selection['selected_doc_ids'][s]) for s,w in supports.items()),
                paid_counts=selection['paid_counts'],missing={s:sorted(w-set(selection['selected_doc_ids'][s])) for s,w in supports.items()})
        receipt=load(OUT/'calls'/t['job']/'validated.json');usage.update(receipt['usage'])
        assert receipt['tools_used']==0
        rows.append(dict(**{k:v for k,v in t.items() if k!='methods'},outcomes=outcomes))
    summary=dict(questions=11,model_calls=len(rows),failures=[r['job'] for r in rows if r['failure']],
        usage=dict(usage),source_checks=checks,by_budget={})
    for b in (40,50):
        rr=[r for r in rows if r['budget']==b]
        summary['by_budget'][str(b)]=dict(methods={m:dict(covered=sum(r['outcomes'][m]['covered'] for r in rr),
            paid=sum(sum(r['outcomes'][m]['paid_counts'].values()) for r in rr)) for m in METHODS},
            stops=[r['job'] for r in rr if r['stop']],
            source_quota_gains=[r['job'] for r in rr if r['outcomes']['joint_dynamic']['covered'] and not r['outcomes']['candidate_stop']['covered']],
            source_quota_losses=[r['job'] for r in rr if not r['outcomes']['joint_dynamic']['covered'] and r['outcomes']['candidate_stop']['covered']])
    write(OUT/'results.json',rows);write(OUT/'summary.json',summary);status('complete',summary=summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:
        with (OUT/'runner.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
