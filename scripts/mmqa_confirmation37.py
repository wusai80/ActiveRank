"""Frozen v4 three-arm confirmation adapter; no changes to archived runner.

Original initial/static/dynamic calls and validation are reused verbatim.
The simple gate is evaluated from the identical archived initial state, with
no extra model calls. Original terminals stay immutable; gate has its own log.
"""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/private/tmp/activerank-wide-eval-deps-20261124')
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import mmqa_wide64_dynamic as old
from activeprobe.source_importance_probe import importance
from activeprobe.source_depth_probe import quotas

POOL=ROOT/'outputs/mmqa-confirmation37-preparation-20261125'
OUT=ROOT/'outputs/mmqa-confirmation37-run-20261125'
PREVIOUS=ROOT/'outputs/mmqa-wide64-dynamic-20261124'
BASE_RUN_QUESTION=old.run_question
load,sha,write,save=old.load,old.sha,old.write,old.save


def status(stage,**extra):
    obj=dict(status=stage,updated_unix=time.time(),questions=37,
        completed=len(list((OUT/'terminal').glob('*.json'))),
        completed_gate=len(list((OUT/'gate-terminal').glob('*.json'))),
        valid_model_returns=len(list((OUT/'calls').glob('*/validated.json'))),attempts=len(old.attempts()),**extra)
    tmp=OUT/'status.next.json';tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(OUT/'status.json')


def gate_selection(a,timeline,cfg):
    signal=importance(a['state'],a['parameters'],a['priorities'],cfg)
    caps={s:sum(r['action']=='read' for r in rows) for s,rows in timeline.items()}
    target=quotas({s:31 if signal['weights'][s]>0 else 2 for s in caps},caps)
    picked={};scan={};paid={}
    for s,rows in timeline.items():
        picked[s]=[];scan[s]=0;paid[s]=0
        for row in rows:
            if paid[s]>=target[s]:break
            scan[s]=row['rank']
            if row['action']=='read':paid[s]+=1
            if row['action'] in ('read','exact_alias'):picked[s].append(row['doc_id'])
        assert paid[s]==target[s]
    return dict(selection=dict(paid_counts=paid,scan_depths=scan,selected_doc_ids=picked),
        open_source_gate={s:bool(w>0) for s,w in signal['weights'].items()},
        no_open_need_fallback=signal['neutral_fallback'],additional_model_calls=0)


def run_question(q,protocol):
    result=BASE_RUN_QUESTION(q,protocol)
    path=OUT/'gate-terminal'/f"{q['qid']}.json"
    if not path.exists():
        if result['failure'] and result['failure']['stage']=='initial':
            gate=dict(selection=result['methods']['uniform'],fallback='shared initial failure raw15+15',additional_model_calls=0)
        else:
            gate=gate_selection(load(OUT/'initial'/f"{q['qid']}.json"),load(OUT/'timelines'/f"{q['qid']}.json"),protocol['config'])
        write(path,dict(index=q['index'],qid=q['qid'],**gate))
    return result


def evaluate(protocol):
    paths=[OUT/sub/f"{q['qid']}.json" for q in protocol['questions'] for sub in ('terminal','gate-terminal')]
    assert all(p.exists() for p in paths)
    save(OUT/'inference-lock.json',{str(p.relative_to(OUT)):sha(p) for p in paths})
    ids={q['qid'] for q in protocol['questions']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    rows=[];failure=[]
    for q in protocol['questions']:
        result=load(OUT/'terminal'/f"{q['qid']}.json")
        gate=load(OUT/'gate-terminal'/f"{q['qid']}.json")
        methods={**result['methods'],'gate':gate['selection']}
        if result['failure']:failure.append(dict(index=q['index'],**result['failure']))
        for name,p in methods.items():
            parts={s:{e['doc_id'] for e in gold[q['qid']] if e['doc_part']==s} for s in ('text','image')}
            covered=all(wanted<=set(p['selected_doc_ids'][s]) for s,wanted in parts.items())
            rows.append(dict(index=q['index'],qid=q['qid'],method=name,covered=covered,paid_counts=p['paid_counts'],
                failure=result['failure'],feedback_calls=result['feedback_calls']))
    usage=Counter()
    for p in (OUT/'calls').glob('*/validated.json'):usage.update(load(p)['usage'])
    by={(r['qid'],r['method']):r for r in rows}
    summary=dict(assigned=37,methods={m:dict(covered=sum(r['covered'] for r in rows if r['method']==m),
        paid=sum(sum(r['paid_counts'].values()) for r in rows if r['method']==m)) for m in ('static','dynamic','gate','uniform')},
        dynamic_wins=[q['index'] for q in protocol['questions'] if by[q['qid'],'dynamic']['covered'] and not by[q['qid'],'static']['covered']],
        dynamic_losses=[q['index'] for q in protocol['questions'] if not by[q['qid'],'dynamic']['covered'] and by[q['qid'],'static']['covered']],
        failures=failure,valid_model_returns=len(list((OUT/'calls').glob('*/validated.json'))),attempts=len(old.attempts()),
        usage=dict(usage),answer_accuracy_measured=False,labels_read_after_inference_lock=True)
    for name,digest in protocol['input_hashes'].items():assert sha(name)==digest,name
    save(OUT/'results.json',rows);save(OUT/'summary.json',summary);status('complete',summary=summary)
    print(json.dumps(summary),flush=True)


def install():
    old.OUT=OUT;old.POOL=POOL
    old.status=status;old.run_question=run_question;old.evaluate=evaluate


def prepare():
    assert not OUT.exists()
    for name,h in load(POOL/'preparation-lock.json')['hashes'].items():assert sha(POOL/name)==h
    for name,h in load(POOL/'corpus-lock.json')['hashes'].items():assert sha(POOL/name)==h
    assert sha(POOL/'rankings.json')==load(POOL/'rankings-lock.json')['rankings_sha256']
    qs=load(POOL/'inference-questions.json');assert len(qs)==37 and all(set(q)=={'index','qid','question'} for q in qs)
    OUT.mkdir()
    table_map={t['id']:dict(title=t['title'],table_name=t['table']['table_name'],
        header=[c['column_name'] for c in t['table']['header']],
        rows=[[c['text'] for c in row] for row in t['table']['table_rows']]) for t in load(POOL/'common-tables.json')}
    write(OUT/'common-tables.json',{q['qid']:table_map[q['metadata']['table_id']] for q in load(POOL/'questions.json')})
    shutil.copyfile(PREVIOUS/'legacy-initial-config.json',OUT/'legacy-initial-config.json')
    proto=deepcopy(load(PREVIOUS/'protocol.json'))
    proto.update(questions=qs,max_model_calls=148,max_attempts=152,
        comparison='Original frozen v4 initial-only versus original actual2feedback versus simple open-source gate. Shared initial state, source rankings, filters and cap30. Equal15+15 reference; no new learned predictors.',
        selection='All37 prospectively frozen previously unregistered questions with no direct native-resource overlap to registered prior train questions. No support-depth/outcome inspection or replacement. Not a claim of global transitive-component isolation.',
        gate_definition=load(POOL/'protocol.json')['methods']['simple_open_source_gate'])
    pins=[Path(__file__),Path(old.__file__),ROOT/'scripts/mmqa_gpt_native_transport.py',
        ROOT/'scripts/mmqa_conditional_acquisition_pilot.py',POOL/'protocol.json',POOL/'sample-lock.json',
        POOL/'questions.json',POOL/'rankings.json',POOL/'rankings-lock.json',POOL/'image-embeddings.json',
        POOL/'image-receipts.json',POOL/'asset-quality.json',POOL/'text-catalog.json',POOL/'image-catalog.json',
        OUT/'common-tables.json',OUT/'legacy-initial-config.json',ROOT/'configs/need-conditioned-dependencies-v4.json']
    pins+=list((ROOT/'activeprobe').glob('*.py'))
    pins+=[old.MATCH_MODEL/n for n in ('model.safetensors','config.json','tokenizer.json')]
    proto['input_hashes']={str(p):sha(p) for p in pins}
    write(OUT/'protocol.json',proto);status('prepared');print('Prepared37; no model calls.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);args=p.parse_args();install()
    prepare() if args.action=='prepare' else old.run()
