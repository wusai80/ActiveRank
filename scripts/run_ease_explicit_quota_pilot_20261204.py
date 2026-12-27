"""Twelve deterministic development cases; explicit numeric quotas, no readers."""
import argparse,fcntl,gzip,hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import mmqa_gpt_native_transport as native
from mmqa_conditional_acquisition_pilot import command
OUT=ROOT/'outputs/ease-explicit-quota-pilot12-20261204'
RUN=ROOT/'outputs/mmqa-best400-run-20261203'
GRID=ROOT/'outputs/ease-quota-opportunity400-20261204'
ATTR=ROOT/'outputs/ease-attribution400-20261204'
PROMPT=ROOT/'prompts/explicit-source-quota-v1.txt'
SEED='ease-explicit-quota-v1-20261204'
load=lambda p:json.loads(Path(p).read_text())
sha=native.sha

def save(p,d):
    p=Path(p)
    if p.exists():assert load(p)==d,p
    else:native.write(p,d)

def status(stage,**kw):
    d=dict(stage=stage,completed=len(list((OUT/'terminal').glob('*.json'))),total=12,
        attempts=len(list((OUT/'calls').glob('*/started.json'))),updated_unix=time.time(),**kw)
    (OUT/'status.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d),flush=True)

def validate(obj,data):
    assert set(obj)=={'quotas','source_basis','reason'}
    q=obj['quotas'];assert set(q)=={'text','image'}
    assert all(type(v) is int and 2<=v<=28 for v in q.values()) and sum(q.values())==30
    assert set(obj['source_basis'])==set(q)
    ids={r['id'] for r in data['initial_state']['requirements']}
    for b in obj['source_basis'].values():
        assert set(b)=={'remaining_need_ids','demand','uncertainty'}
        assert isinstance(b['remaining_need_ids'],list) and all(isinstance(v,str) for v in b['remaining_need_ids'])
        assert set(b['remaining_need_ids'])<=ids
        assert isinstance(b['demand'],str) and b['demand'].strip()
        assert b['uncertainty'] in ('low','medium','high')
    assert isinstance(obj['reason'],str) and obj['reason'].strip()
    return q

def prepare():
    assert not OUT.exists()
    eligible=[]
    for f in (RUN/'plans').glob('*.json'):
        p=load(f);old=ROOT/f"outputs/mmqa-{p['cohort']}-run-20261130"
        if (old/'initial'/f"{p['qid']}.json").exists():eligible.append(p)
    assert len(eligible)==394
    eligible.sort(key=lambda p:hashlib.sha256((SEED+':'+p['qid']).encode()).hexdigest())
    chosen=eligible[:12];OUT.mkdir();jobs=[];pins={str(PROMPT):sha(PROMPT),str(Path(__file__)):sha(__file__),
        str(Path(native.__file__)):sha(native.__file__),str(ROOT/'scripts/mmqa_conditional_acquisition_pilot.py'):sha(ROOT/'scripts/mmqa_conditional_acquisition_pilot.py'),
        str(GRID/'selection-lock.json'):sha(GRID/'selection-lock.json')}
    for n,p in enumerate(chosen,1):
        qid=p['qid'];job=f'Q{n:02}';old=ROOT/f"outputs/mmqa-{p['cohort']}-run-20261130"
        ip=old/'initial'/f'{qid}.json';a=load(ip)
        receipt=Path(p['initial_receipts'][-1]);req=load(receipt/'request.json');original=json.loads(req['input_text'])
        assert original['question']==p['question']
        assert {d['id'] for d in original['documents']}=={'T01','T02','C01'}
        assert {d['id'] for d in original['images']}=={'I01','I02'}
        source=receipt.parents[1]/'inputs'/receipt.name
        data={k:original[k] for k in ('question','documents','images')}
        data.update(initial_state=a['state'],initial_parameters=a['parameters'],
            initial_hypothesis_priorities=a['priorities'],initial_acquisition=a['acquisition'],
            observed_paid_counts={'text':2,'image':2},budget_records=30,executor_scan_limit_per_source=800,
            metadata_preview_limit=36,metadata_preview={s:[{k:r[k] for k in ('id','rank','title','action','scope_match','question_match','cross_source_match') if k in r} for r in rows] for s,rows in p['timeline'].items()})
        assert all(len(v)<=36 for v in data['metadata_preview'].values())
        w=OUT/'inputs'/job;w.mkdir(parents=True)
        save(w/'input.json',data)
        for im in data['images']:
            f=source/im['file'];assert sha(f)==req['image_hashes'][im['file']]
            shutil.copyfile(f,w/im['file'])
        pins.update({str(f):sha(f) for f in (ip,RUN/'plans'/f'{qid}.json',receipt/'request.json')})
        jobs.append(dict(job=job,qid=qid,index=p['index'],cohort=p['cohort'],
            input_hashes={f.name:sha(f) for f in w.iterdir()}))
    proto=dict(sample_seed=SEED,eligible_initial_valid=394,n=12,jobs=jobs,model=native.MODEL,effort=native.EFFORT,
        max_calls=12,budget=30,horizon=800,metadata_preview=36,initial_paid={'text':2,'image':2},
        sampling='First12 SHA256(seed:qid) over394 cached-valid initial states; no support, outcome, oracle or quota-based stratification. Six pre-existing initial failures excluded explicitly. All cases previously exposed development data.',
        arms=['equal15_15','cached_local_mapper','explicit_llm'],features='identical frozen needs-feature cue_defer selector',
        information='Same initial2+2 pixels/text, C01 and cached initial semantics. At most36 native metadata rows available to both original mapper and numerical predictor. No previous quotas, outcomes, oracle, feedback or gold transmitted.',
        cost='One EXTRA explicit allocation call per case, beyond cached initial planning. Not a cost-matched inference ablation and not a one-call end-to-end method.',
        evaluation='Seal12 terminal plans before gold. Strict complete support coverage primary, paired wins/losses, all cases including invalid response fallback. No answer generation or accuracy claim.',
        failures='No retries or repair. Invalid response uses frozen mapper quota and remains in denominator. Transport failure stops dispatch; preserve trace and resume only after resolving failure.',
        baseline='Equal15/15 and cached mapper. No tuned18/12 baseline: it was selected on the same exposed400 and would not be an independent fixed prior.',
        prompt=PROMPT.read_text(),input_hashes=pins,new_answer_calls=0)
    save(OUT/'protocol.json',proto)
    status('prepared',indices=[j['index'] for j in jobs])

def verify(proto):
    for p,h in proto['input_hashes'].items():assert sha(p)==h,p
    for j in proto['jobs']:
        assert {p.name:sha(p) for p in (OUT/'inputs'/j['job']).iterdir()}==j['input_hashes']

def run():
    proto=load(OUT/'protocol.json');verify(proto);native.OUT=OUT;native.command=command
    with (OUT/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for j in proto['jobs']:
            dest=OUT/'terminal'/f"{j['qid']}.json"
            if dest.exists():continue
            assert len(list((OUT/'calls').glob('*/started.json')))<12 or (OUT/'calls'/j['job']/'validated.json').exists()
            status('model_running',job=j['job'],index=j['index'])
            try:r=native.call(j['job'],OUT/'inputs'/j['job'],proto['prompt'])
            except Exception as e:
                status('transport_blocked',job=j['job'],error=str(e));raise
            data=load(OUT/'inputs'/j['job']/'input.json');failure=None
            try:q=validate(r['response'],data)
            except (AssertionError,TypeError,KeyError) as e:
                failure=type(e).__name__+':'+str(e);q=load(ATTR/'selections'/f"{j['qid']}.json")['quotas']['llm']
            grid=load(GRID/'selections'/f"{j['qid']}.json")
            assert sha(GRID/'selections'/f"{j['qid']}.json")==load(GRID/'selection-lock.json')['files'][f"{j['qid']}.json"]
            quotas={'equal15_15':{'text':15,'image':15},'cached_local_mapper':grid['quotas']['llm'],'explicit_llm':q}
            arms={name:dict(quotas=qq,docs={s:grid['grid']['needs'][s][str(k)]['docs'] for s,k in qq.items()}) for name,qq in quotas.items()}
            save(dest,dict(**j,arms=arms,response=r['response'],usage=r['usage'],wall_seconds=r['wall_seconds'],schema_failure=failure))
            status('running',last_completed=j['job'])
        fs=list((OUT/'terminal').glob('*.json'));assert len(fs)==12
        save(OUT/'selection-lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),files={f.name:sha(f) for f in fs}))
        status('selections_sealed')

def evaluate():
    lock=load(OUT/'selection-lock.json');assert sha(OUT/'protocol.json')==lock['protocol_sha256']
    rs=[]
    for n,h in lock['files'].items():
        p=OUT/'terminal'/n;assert sha(p)==h;rs.append(load(p))
    ids={r['qid'] for r in rs}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ('text','image')} for line in f if (q:=json.loads(line))['qid'] in ids}
    for r in rs:
        g=gold[r['qid']]
        for arm,a in r['arms'].items():
            a['complete']=all(g[s]<=set(a['docs'][s]) for s in g)
            a['recall']=sum(len(g[s]&set(a['docs'][s])) for s in g)/sum(map(len,g.values()))
    names=list(rs[0]['arms']);stats={n:dict(complete=sum(r['arms'][n]['complete'] for r in rs),n=12) for n in names}
    contrasts={n:dict(wins=sum(r['arms']['explicit_llm']['complete'] and not r['arms'][n]['complete'] for r in rs),losses=sum(r['arms'][n]['complete'] and not r['arms']['explicit_llm']['complete'] for r in rs)) for n in names if n!='explicit_llm'}
    usage={k:sum(r['usage'].get(k,0) for r in rs) for k in {k for r in rs for k in r['usage']}}
    summary=dict(n=12,methods=stats,explicit_vs=contrasts,quota_changed_from_mapper=sum(r['arms']['explicit_llm']['quotas']!=r['arms']['cached_local_mapper']['quotas'] for r in rs),schema_failures=sum(r['schema_failure'] is not None for r in rs),new_calls=12,new_usage=usage,
        qualification='Previously exposed development pilot; no significance/generalization claim. Extra allocation inference is charged separately. Strict document support coverage, not answer accuracy.')
    save(OUT/'results.json',sorted(rs,key=lambda r:r['job']));save(OUT/'summary.json',summary);status('complete',summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','evaluate']);globals()[p.parse_args().action]()
