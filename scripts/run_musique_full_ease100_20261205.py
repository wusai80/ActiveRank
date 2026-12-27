"""Frozen expansion: reuse 30 full EASE runs; infer 70 new hash-sampled queries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import time
import run_musique_full_ease30_20261204 as base
from musique_runtime_20261205 import repair_optional_dependency_path
from ease_text_shards_selector import select

repair_optional_dependency_path()
ROOT=base.ROOT
OLD=base.OUT
CONTROL=base.PRIOR
OUT=ROOT/'outputs/musique-full-ease100-20261205'
NEW=OUT/'new70'
load,save,sha=base.load,base.save,base.sha


def prepare():
    assert not OUT.exists()
    old=base.verify()
    assert load(OLD/'verification.json')['passed']
    eligible=load(CONTROL/'eligible-ids.json')
    seed=load(CONTROL/'sample-lock.json')['seed']
    ids=sorted(eligible,key=lambda q:hashlib.sha256((seed+':'+q).encode()).hexdigest())[:100]
    _,questions,_=base.prior.resources()
    byid={q['id']:i for i,q in enumerate(questions)}
    sample=[dict(index=i+1,qid=q,question=questions[byid[q]]['question'],corpus_query_index=byid[q]) for i,q in enumerate(ids)]
    assert sample[:30]==load(OLD/'sample.json')
    save(OUT/'sample.json',sample)
    save(NEW/'sample.json',sample[30:])
    pins=dict(old['input_hashes'])
    for f in [Path(__file__),ROOT/'scripts/musique_runtime_20261205.py',OLD/'protocol.json',OLD/'verification.json',OLD/'selection-lock.json',CONTROL/'eligible-ids.json',CONTROL/'sample-lock.json',OUT/'sample.json',NEW/'sample.json']:
        pins[str(f)]=sha(f)
    for f,h in load(OLD/'selection-lock.json')['files'].items():
        assert sha(f)==h
        pins[f]=h
    p=dict(old)
    p.update(sample_size=70,pooled_size=100,sample_sha256=sha(NEW/'sample.json'),max_calls=210,max_attempts=210,
      input_hashes=pins,reuse='Unchanged first30 full EASE terminal outputs; 70 fresh questions. No repeat inference for old30.',
      exposure='First30 previously exposed; next70 selected by extending the original SHA256 ordering, without rank/outcome selection. Report old30, new70 and pooled100 separately.',
      evaluation='Seal all new70 selections before gold scoring; pooled100 also requires independent baseline selection locks.',
      baseline_plan=dict(pool='Same original-query BM25 top800/source union, three sources, B30 cap',
        methods=['GME Top30','Adaptive-k on GME','MMR on GME'],
        adaptive_k=dict(revision='fc86f12d7786cc68e7bd21885457c06e07c7a38c',strategy='largest_gap',buffer=5,ignored_tail=.1,cap=30,fill=False),
        mmr=dict(primary_lambda=.5,sensitivity_lambdas=[.75,.9],cap=30),
        generation_calls=0,needs_inputs=False),
      incremental_inference='At most210 new no-tool calls, same model/effort and full pipeline. No final answer generation. Transport failures pause, no silent retries.')
    save(NEW/'protocol.json',p)
    save(OUT/'protocol.json',dict(new_protocol_sha256=sha(NEW/'protocol.json'),sample_sha256=sha(OUT/'sample.json'),old_run=str(OLD),new_run=str(NEW),seed=seed,eligible_count=len(eligible),n=100,budget=30,baseline_plan=p['baseline_plan']))
    print(json.dumps(dict(stage='prepared',reused=30,new=70,max_new_calls=210)),flush=True)


OriginalMatcher=base.Matcher
class CachedMatcher(OriginalMatcher):
    def encode(self,text):
        key=hashlib.sha256(text.encode()).hexdigest()+'.npy'
        # Existing immutable body/notes caches from either pilot remain valid.
        for root in (OLD,CONTROL):
            f=root/'local-embedding-cache'/key
            if f.exists():return base.np.load(f,allow_pickle=False)
        return super().encode(text)


def configure():
    base.OUT=NEW
    base.PRIOR=NEW/'query-controls'
    base.Matcher=CachedMatcher
    base.native.OUT=NEW
    base.native.command=base.prior.command
    def status(stage,**kw):
        d=dict(stage=stage,completed=len(list((NEW/'terminal').glob('*.json'))),total=70,reused=30,
          calls_started=len(list((NEW/'calls').glob('*/started.json'))),calls_valid=len(list((NEW/'calls').glob('*/validated.json'))),updated_unix=time.time(),**kw)
        temp=NEW/'status.next.json'
        with base.STATUS_LOCK:
            temp.write_text(json.dumps(d,indent=2)+'\n');temp.replace(NEW/'status.json')
            print(json.dumps(d),flush=True)
    base.status=status


def run(workers,limit):
    configure();p=base.verify()
    assert 1<=workers<=p['max_concurrency']
    corpus,_,ranks=base.prior.resources()
    sample=load(NEW/'sample.json')
    if limit:sample=sample[:limit]
    def process(q):
        if base.STOP.is_set():return
        try:
            control=base.PRIOR/'selections'/f"M{q['index']:02}.json"
            if not control.exists():
                base.status('query_control',index=q['index'])
                queues={s:ranks[s][q['corpus_query_index']].tolist() for s in base.SOURCES}
                arm=select(q['question'],queues,corpus,[q['question']],set(),{s:10 for s in base.SOURCES},p['config'],base.local_matcher())
                save(control,dict(qid=q['qid'],methods=dict(equal_jump_query=arm)))
            return base.process(q,p,corpus,ranks)
        except BaseException:
            base.STOP.set();raise
    with (NEW/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(process,q) for q in sample]
            for f in futures:f.result()
    files=sorted((NEW/'terminal').glob('*.json'))
    if len(files)==70:
        save(NEW/'selection-lock.json',dict(protocol_sha256=sha(NEW/'protocol.json'),files={str(f):sha(f) for f in files},
          calls={str(f):sha(f) for f in (NEW/'calls').glob('*/validated.json')},
          inputs={str(f):sha(f) for f in (NEW/'inputs').glob('*/input.json')},
          controls={str(f):sha(f) for f in (base.PRIOR/'selections').glob('*.json')}))
        base.status('selections_sealed')
    else:base.status('partial_run_complete')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['prepare','run']);a.add_argument('--workers',type=int,default=2);a.add_argument('--limit',type=int)
    args=a.parse_args()
    try:
        if args.phase=='prepare':prepare()
        else:run(args.workers,args.limit)
    except Exception as e:
        if (NEW/'protocol.json').exists():
            configure();base.status('blocked',error=repr(e))
        raise
