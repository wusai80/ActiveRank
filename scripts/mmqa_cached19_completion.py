"""Complete current B30 support coverage over131 cached queries with19 calls.

Only unresolved scores get one actual aggregation feedback. Other scores are
archived or evaluator proofs; never invent their decisions or inference costs.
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
from PIL import Image,ImageOps
from activeprobe.aggregate_comparison import compare,prepare_selection
from activeprobe.aggregate_once import validate
from mmqa_conditional_acquisition_pilot import command
import mmqa_gpt_native_transport as native

OUT=ROOT/'outputs/mmqa-cached19-completion-20261126'
SOURCE=ROOT/'outputs/mmqa-cache-reuse131-20261126'
PROMPT=ROOT/'prompts/aggregate-once-v1.txt'
RUNS={'original64':('mmqa-wide64-dynamic-20261124','mmqa-wide64-pool-20261124'),
      'confirmation37':('mmqa-confirmation37-run-20261125','mmqa-confirmation37-preparation-20261125')}
load=lambda p:json.loads(p.read_text())
write=native.write


def status(stage,**extra):
    target=OUT/'status.next.json'
    target.write_text(json.dumps(dict(status=stage,updated_unix=time.time(),assigned=19,
        completed=len(list((OUT/'terminal').glob('*.json'))),
        model_returns=len(list((OUT/'calls').glob('*/validated.json'))),**extra),indent=2)+'\n')
    target.replace(OUT/'status.json')


def prepare():
    assert not OUT.exists();OUT.mkdir()
    qs=load(SOURCE/'pending-current-B30.json');assert len(qs)==19
    pins={Path(__file__),Path(native.__file__),ROOT/'scripts/mmqa_conditional_acquisition_pilot.py',PROMPT,
        SOURCE/'pending-current-B30.json',SOURCE/'protocol.json',SOURCE/'results.json',SOURCE/'plans.json'}
    resources={};jobs=[]
    for n,q in enumerate(qs,1):
        job=f'C{n:02}';qid=q['qid'];batch=q['batch']
        if batch not in resources:
            rn,pn=RUNS[batch];run=ROOT/'outputs'/rn;pool=ROOT/'outputs'/pn
            resources[batch]=(run,pool,{s:{r['id']:r for r in load(pool/f'{s}-catalog.json')} for s in ('text','image')},
                load(pool/'image-receipts.json')['files'],load(run/'common-tables.json'),load(run/'protocol.json')['config'])
            pins.update([pool/'text-catalog.json',pool/'image-catalog.json',pool/'image-receipts.json',run/'common-tables.json',run/'protocol.json'])
        run,pool,cats,receipts,tables,cfg=resources[batch]
        paths=[run/sub/f'{qid}.json' for sub in ('initial','timelines','terminal')]
        initial,tl,old=map(load,paths);pins.update(paths)
        baseline,cp=prepare_selection(tl,old['methods']['static']['paid_counts'],cfg)
        assert cp==q['checkpoint_ids'] and sum(map(len,cp.values()))==8
        folder=OUT/'inputs'/job;folder.mkdir(parents=True)
        docs=[];images=[]
        # Same source/rank ordering as the frozen aggregate30 packet adapter.
        for s,rows in tl.items():
            for r in rows:
                if r['id'] not in cp[s]:continue
                common=dict(id=r['id'],library=s,title=r['title'],rank=r['rank'])
                if s=='text':docs.append(dict(common,content=cats[s][r['doc_id']]['text']))
                else:
                    rec=receipts[r['doc_id']];src=Path(rec['path']);assert native.sha(src)==rec['sha256'];pins.add(src)
                    name=r['id']+'.png'
                    with Image.open(src) as im:
                        rgba=ImageOps.exif_transpose(im).convert('RGBA')
                        Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB').save(folder/name)
                    images.append(dict(common,file=name))
        table=tables[qid]
        content='\n'.join([table['title'],table['table_name'],' | '.join(table['header'])]+[' | '.join(row) for row in table['rows']])
        docs.append(dict(id='C01',library='table',title=table['title'],content=content))
        fields=('id','title','rank','scope_match','question_match','cross_source_match')
        remaining={s:[{k:r[k] for k in fields if k in r} for r in rows if r['action']=='read' and r['id'] not in cp[s]] for s,rows in tl.items()}
        data=dict(question=q['question'],documents=docs,images=images,
            initial_requirements=initial['state']['requirements'],remaining_metadata=remaining,
            total_paid_budget=30,already_paid_counts={s:len(cp[s]) for s in cp},remaining_budget=22,
            metadata_horizon=36,common_table_is_fixed_background=True,original_total_quotas=baseline['paid_counts'],
            ledger='All supplied text/image candidates already charged once. Only unread titles/ranks are free metadata. No unseen bodies/pixels exposed.')
        assert len(docs)+len(images)-1==8
        write(folder/'input.json',data)
        write(OUT/'input-locks'/f'{job}.json',{p.name:native.sha(p) for p in folder.iterdir()})
        spec=dict(job=job,qid=qid,index=q['index'],batch=batch,question=q['question'],timeline=tl,config=cfg,
            checkpoint=cp,baseline=baseline)
        write(OUT/'prepared'/f'{job}.json',spec)
        jobs.append({k:spec[k] for k in ('job','qid','index','batch','question')})
    pins.update(ROOT/'activeprobe'/n for n in ('aggregate_once.py','aggregate_comparison.py','metadata_jump_probe.py','need_conditioned_online.py'))
    pins.update((OUT/'prepared').glob('*.json'));pins.update((OUT/'input-locks').glob('*.json'))
    write(OUT/'protocol.json',dict(jobs=jobs,model=native.MODEL,effort=native.EFFORT,
        max_calls=19,automatic_retries=False,request_start_spacing_seconds=15,
        authorization='User approved completing19 unresolved current-method B30 queries using cached initial judgments after the131-question reuse audit.',
        total_paid_budget=30,metadata_horizon=36,checkpoint_paid=8,new_initial_calls=0,training=False,
        selection='Exactly the19 unresolved coverage scores in the frozen131-query evaluator audit. No replacement or output-based prompt change. All131 remain in the main denominator.',
        semantics='Same frozen aggregate-once-v1 prompt, validator, initial quota/candidate selector and four-arm ablation comparator. Shared checkpoint contains eight actually supplied records. Final selected tail evaluated without reader calls.',
        main_comparison=['equal_fixed_prefix','llm_initial_fixed_prefix','ours_dynamic_jump'],
        auxiliary_comparison=['equal_fixed_jump','llm_initial_fixed_jump'],
        score_provenance='38current-method cached results+11deterministic initial stops/fallbacks+63label-proof invariant scores+19new feedbacks. Proofs determine only coverage, not hypothetical actions, costs, or answers.',
        failure='Semantic invalid response retains shared static-jump fallback, no retry. Transport failure stops dispatch; no repeat of started requests.',
        labels='No support IDs, official answers, ideal allocations, or score-proof class sent to model. Evaluate newly completed selections only after all19 terminals sealed.',
        input_hashes={str(p):native.sha(p) for p in sorted(pins)}))
    status('prepared');print(json.dumps(dict(prepared=19,max_calls=19,new_initial_calls=0)),flush=True)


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
            rec=native.validate_trace(call/'stdout.jsonl',OUT/'inputs'/job,False)
            rec['wall_seconds']=None;write(call/'validated.json',rec)
        if not (call/'validated.json').exists():
            assert len(list((OUT/'calls').glob('*/started.json')))<19
            last=max((load(p)['started_unix'] for p in (OUT/'calls').glob('*/started.json')),default=0)
            while time.time()<last+15:time.sleep(min(5,last+15-time.time()))
        status('model_running',active_job=job)
        try:receipt=native.call(job,OUT/'inputs'/job,PROMPT.read_text())
        except Exception as exc:
            status('transport_blocked',active_job=job,error=str(exc));raise
        data=load(OUT/'inputs'/job/'input.json');spec=load(OUT/'prepared'/f'{job}.json')
        response=None;failure=None
        try:response=validate(receipt['response'],data)
        except Exception as exc:failure=dict(stage='feedback_contract',error=repr(exc))
        methods=compare(spec['timeline'],spec['checkpoint'],spec['baseline'],response,spec['config'])
        write(target,dict(**j,methods=methods,failure=failure,stop=response['stop'] if response else None))
        print(json.dumps(dict(job=job,failure=failure,stop=response['stop'] if response else None,
            paid={m:v['paid_counts'] for m,v in methods.items()})),flush=True)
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
        support={s:{e['doc_id'] for e in gold[t['qid']] if e['doc_part']==s} for s in ('text','image')}
        outcomes={}
        for name,sel in t['methods'].items():
            for s in support:
                ids=sel['details'][s]['read_ids'];byid={r['id']:r for r in spec['timeline'][s]}
                assert len(ids)==len(set(ids))==sel['paid_counts'][s]
                assert set(spec['checkpoint'][s])<=set(ids)
                docs={byid[i]['doc_id'] for i in ids}
                docs|={r['doc_id'] for r in spec['timeline'][s] if r['action']=='exact_alias' and r['representative'] in ids}
                assert docs==set(sel['selected_doc_ids'][s]);checks+=1
            outcomes[name]=dict(covered=all(w<=set(sel['selected_doc_ids'][s]) for s,w in support.items()),paid_counts=sel['paid_counts'])
        receipt=load(OUT/'calls'/t['job']/'validated.json');usage.update(receipt['usage'])
        rows.append(dict(**{k:v for k,v in t.items() if k!='methods'},outcomes=outcomes))
    new={r['qid']:r for r in rows};combined=[]
    for prior in load(SOURCE/'results.json'):
        c=prior['current_B30'];outcomes={m:v['covered'] for m,v in prior['baselines']['30'].items()}
        if c['classification']=='unresolved':
            result=new[prior['qid']];ours=result['outcomes']['joint_dynamic']['covered'];provenance='new_actual_feedback'
        else:ours=c['covered'];provenance=c['classification']
        assert type(ours)is bool
        outcomes['ours_dynamic_jump']=ours
        combined.append(dict(**{k:prior[k] for k in ('qid','index','batch','question')},ours_provenance=provenance,outcomes=outcomes))
    assert len(combined)==len({r['qid'] for r in combined})==131
    names=list(combined[0]['outcomes']);summary=dict(questions=131,new_model_calls=19,new_initial_calls=0,
        failures=[r['job'] for r in rows if r['failure']],new_usage=dict(usage),independent_new_source_checks=checks,
        coverage={m:sum(r['outcomes'][m] for r in combined) for m in names},
        paired_vs_ours={m:dict(wins=[dict(batch=r['batch'],index=r['index']) for r in combined if r['outcomes']['ours_dynamic_jump'] and not r['outcomes'][m]],
            losses=[dict(batch=r['batch'],index=r['index']) for r in combined if not r['outcomes']['ours_dynamic_jump'] and r['outcomes'][m]]) for m in names if m!='ours_dynamic_jump'},
        new19_coverage={m:sum(r['outcomes'][m]['covered'] for r in rows) for m in rows[0]['outcomes']},
        provenance=dict(Counter(r['ours_provenance'] for r in combined)),
        total_method_tokens_known=False,answer_accuracy_measured=False,training=False)
    write(OUT/'results19.json',rows);write(OUT/'results131.json',combined);write(OUT/'summary.json',summary)
    status('complete',summary=summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);args=p.parse_args()
    if args.action=='prepare':prepare()
    else:
        with (OUT/'runner.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
