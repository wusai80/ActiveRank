"""Full EASE on the unchanged MuSiQue30 cohort; at most90 new no-tool calls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib,json,sys,threading,time,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/private/tmp/activerank-wide-eval-deps-20261124']
import numpy as np
import mmqa_gpt_native_transport as native
import run_musique_quota30_20261204 as prior
import musique_full_ease_engine as engine
from activeprobe.mmqa_parameter_contract_v2 import binding_catalog
from activeprobe.local_need_match import MODEL

OUT=ROOT/'outputs/musique-full-ease30-20261204'
PRIOR=prior.OUT;AUDIT=prior.AUDIT;SOURCES=engine.SOURCES
load=prior.load;sha=native.sha;save=prior.save
PROMPTS={s:ROOT/f'prompts/musique-full-ease-{s}-v1.txt' for s in ('needs','parameters','feedback')}
START_LOCK=threading.Lock();STATUS_LOCK=threading.Lock()
STOP=threading.Event()
LOCAL=threading.local()


def status(stage,**kw):
    with STATUS_LOCK:
        d=dict(stage=stage,completed=len(list((OUT/'terminal').glob('*.json'))),total=30,
               calls_started=len(list((OUT/'calls').glob('*/started.json'))),
               calls_valid=len(list((OUT/'calls').glob('*/validated.json'))),updated_unix=time.time(),**kw)
        (OUT/'status.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d),flush=True)


def prepare():
    assert not OUT.exists();OUT.mkdir()
    sample=load(PRIOR/'sample.json');save(OUT/'sample.json',sample)
    old=load(ROOT/'outputs/mmqa-best400-run-20261203/protocol.json')
    legacy=load(ROOT/'outputs/mmqa-validation300-run-20261130/legacy-initial-config.json')
    pins=[Path(__file__),Path(engine.__file__),ROOT/'scripts/ease_nsource_contracts.py',Path(native.__file__),
        Path(prior.__file__),PRIOR/'sample.json',PRIOR/'sample-lock.json',AUDIT/'public_corpus.jsonl',AUDIT/'public_questions.json',
        ROOT/'outputs/mmqa-best400-run-20261203/protocol.json',
        ROOT/'outputs/mmqa-validation300-run-20261130/legacy-initial-config.json']
    pins+=list(PROMPTS.values())+list((ROOT/'activeprobe').glob('*.py'))
    pins+=[AUDIT/f'ranks-s3-seed0-source{i}.npy' for i in range(3)]
    pins+=[PRIOR/'selections'/f"M{q['index']:02}.json" for q in sample]
    pins+=[MODEL/n for n in ('model.safetensors','config.json','tokenizer.json')]
    p=dict(sample_size=30,sample_sha256=sha(OUT/'sample.json'),budget=30,scan_horizon=800,
        local_planning_horizon=36,checkpoint=8,initial_paid_per_source=2,config=old['config'],legacy_config=legacy,
        model=native.MODEL,effort=native.EFFORT,prompts={s:f.read_text() for s,f in PROMPTS.items()},
        max_calls=90,max_attempts=90,retries=0,max_concurrency=2,request_start_spacing_seconds=15,
        pipeline='Fresh legacy B8 needs (quota discarded), fresh B12/H12 semantic parameters, original local B30/H36 block allocator and reserves, original H36 non-prefix checkpoint scheduler at8, fresh fixed-quota aggregate feedback, original H800 causal cue_defer continuation or supported stop.',
        full_variant='Final paper streaming configuration: initial quotas remain fixed after aggregate feedback. No new dynamic-quota algorithm.',
        reuse='Same30 questions, title-hash shards, BM25 rankings, and label-independent local embeddings. Prior joint one-call LLM judgments are NOT initializer inputs.',
        adaptations=['S0/S1/S2 text shards instead of text/image. No shared table.',
          'Three paid heads pairs (six initial records), same checkpoint8 and B30.',
          'Source-enumeration-only copies of original validation contracts; original generic allocation/select/stream kernels imported unchanged.',
          'Fresh local scores computed for all lazily screened records; no missing-score fail-open artifact inherited from old MMQA caches.',
          'Prompts translated to generic text sources while preserving separate needs, parameter and fixed-quota feedback schemas.',
          'At most two independent questions in flight; stages within a question remain sequential. Transport-only concurrency change.'],
        failures='Invalid initial contract: retain question, full method and initialization ablations use raw equal10/10/10 fallback. Invalid feedback: preserve original H36 static plan. No semantic repair or retries. Transport failure pauses. First full question is checked before batch continuation.',
        evaluation='Seal all30 terminal selections before gold access. Strict support-ID coverage primary, exact-body alias coverage secondary; report actual record counts, recalls, stops, failures and all tokens. Not answer accuracy.',
        exposure='Same30 previously exposed by incomplete quota-component study. Full pipeline adapter frozen before new calls; no outcome-based resampling or threshold changes. This is not an independent held-out confirmation.',
        methods=['equal_raw_prefix','equal_jump_query','initial_prefix','static_jump_h36','static_jump_h800','full_ease'],
        input_hashes={str(f):sha(f) for f in pins})
    save(OUT/'protocol.json',p);status('prepared')


def verify():
    p=load(OUT/'protocol.json');assert sha(OUT/'sample.json')==p['sample_sha256']
    for f,h in p['input_hashes'].items():assert sha(f)==h,f
    return p


class Matcher:
    def __init__(self):self.model=None
    @lru_cache(maxsize=24000)
    def encode(self,text):
        key=hashlib.sha256(text.encode()).hexdigest()+'.npy'
        for root in (PRIOR,OUT):
            f=root/'local-embedding-cache'/key
            if f.exists():return np.load(f,allow_pickle=False)
        if self.model is None:
            from activeprobe.local_need_match import LocalNeedMatcher
            self.model=LocalNeedMatcher()
        a=self.model.encode(text);f=OUT/'local-embedding-cache'/key;f.parent.mkdir(exist_ok=True)
        # Threads may encode identical notes; replace complete temporary arrays atomically.
        t=f.with_name(f.name+f'.{threading.get_ident()}.tmp')
        with t.open('wb') as stream:np.save(stream,a,allow_pickle=False)
        t.replace(f);return a
    def score(self,text,notes):
        a=self.encode(text);return max(float((a@self.encode(n).T).max()) for n in notes)


def local_matcher():
    if not hasattr(LOCAL,'matcher'):LOCAL.matcher=Matcher()
    return LOCAL.matcher


def invoke(job,data,stage,p):
    if STOP.is_set():raise RuntimeError('Dispatch paused after another task failed')
    folder=OUT/'inputs'/job;save(folder/'input.json',data)
    save(OUT/'input-locks'/f'{job}.json',dict(input_sha256=sha(folder/'input.json'),stage=stage))
    call=OUT/'calls'/job
    if (call/'started.json').exists() and not (call/'validated.json').exists():
        receipt=native.validate_trace(call/'stdout.jsonl',folder,False);receipt['wall_seconds']=None
        save(call/'validated.json',receipt)
    if not (call/'started.json').exists():
        # Serialize starts, but release the lock as soon as request is recorded.
        with START_LOCK:
            if STOP.is_set():raise RuntimeError('Dispatch paused after another task failed')
            starts=list((OUT/'calls').glob('*/started.json'))
            assert len(starts)<p['max_calls']
            wait=max([load(f)['started_unix'] for f in starts]+[0])+p['request_start_spacing_seconds']-time.time()
            if wait>0:time.sleep(wait)
            status('model_running',job=job,model_stage=stage)
            # Native call writes started.json synchronously before waiting on subprocess.
            # A short helper thread lets the global start guard protect only that write.
            result=[];errors=[]
            def execute():
                try:result.append(native.call(job,folder,p['prompts'][stage],False))
                except BaseException as e:errors.append(e)
            worker=threading.Thread(target=execute);worker.start()
            while worker.is_alive() and not (call/'started.json').exists():time.sleep(.05)
        worker.join()
        if errors:raise errors[0]
        receipt=result[0]
    else:receipt=native.call(job,folder,p['prompts'][stage],False)
    assert sha(folder/'input.json')==load(OUT/'input-locks'/f'{job}.json')['input_sha256']
    assert load(call/'request.json')['core_prompt']==p['prompts'][stage]
    return receipt['response']


def process(q,p,corpus,rankings):
    dest=OUT/'terminal'/f"M{q['index']:02}.json"
    if dest.exists():return load(dest)
    job=f"M{q['index']:02}";queues={s:rankings[s][q['corpus_query_index']].tolist() for s in SOURCES}
    rows=engine.records(q['question'],queues,corpus);heads={s:[r['id'] for r in rows[s][:2]] for s in SOURCES}
    raw=engine.materialize(rows,{s:[r['id'] for r in rows[s][:10]] for s in SOURCES},{s:10 for s in SOURCES},{s:10 for s in SOURCES})
    prior_control=load(PRIOR/'selections'/f'{job}.json')['methods']['equal_jump_query']
    ids={s:{r['doc_id']:r['id'] for r in rows[s]} for s in SOURCES}
    query=engine.materialize(rows,{s:[ids[s][d] for d in prior_control['docs'][s]] for s in SOURCES},prior_control['quotas'],prior_control['scans'])
    methods=dict(equal_raw_prefix=raw,equal_jump_query=query);initial=None;fb=None;failure=None;local=None
    if (OUT/'initial'/f'{job}.json').exists():initial=load(OUT/'initial'/f'{job}.json')
    else:
        data=engine.payload(q['question'],rows,heads)
        data.update(reader_candidate_budget=8,observed_candidate_depths={s:2 for s in SOURCES},statistical_reference=dict(available=False))
        nr=invoke(job+'N',data,'needs',p)
        try:engine.validate_needs(nr,data)
        except (ValueError,AssertionError,KeyError,TypeError) as e:failure=dict(stage='needs',error=repr(e))
        if failure is None:
            save(OUT/'needs'/f'{job}.json',nr)
            data=engine.payload(q['question'],rows,heads)
            pub,features=engine.preview(rows,nr['requirements'])
            data.update(frozen_requirements=nr['requirements'],observed_prefix_depths={s:2 for s in SOURCES},
                queue_lengths={s:len(rows[s]) for s in SOURCES},total_candidate_budget=12,cheap_metadata_preview=pub)
            data['native_title_catalog']=binding_catalog(data)
            pr=invoke(job+'P',data,'parameters',p)
            try:initial=engine.parameters(data,pr,features,p['legacy_config'])
            except (ValueError,AssertionError,KeyError,TypeError) as e:failure=dict(stage='parameters',error=repr(e))
            if initial is not None:save(OUT/'initial'/f'{job}.json',initial)
    if initial is None:
        methods.update({name:raw for name in ('initial_prefix','static_jump_h36','static_jump_h800','full_ease')})
    else:
        matcher=local_matcher();lp=OUT/'plans'/f'{job}.json'
        if lp.exists():local=load(lp)
        else:
            local=engine.local_plan(q['question'],rows,initial,p['config'],matcher);save(lp,local)
        quotas=local['quotas'];tl=local['timelines']
        prefix={s:[r['id'] for r in tl[s] if r['action']=='read'][:quotas[s]] for s in SOURCES}
        methods['initial_prefix']=engine.materialize(rows,prefix,quotas)
        methods['static_jump_h36']=engine.materialize(rows,local['static'],quotas)
        stream=engine.continuation(rows,local,p['config'],matcher,checkpoint=heads)
        methods['static_jump_h800']=engine.materialize(rows,stream['selected'],quotas,stream['scans'])
        if sum(map(len,local['checkpoint'].values()))<8:
            methods['full_ease']=methods['static_jump_h36']
        else:
            data=engine.feedback_payload(q['question'],rows,initial,local)
            fr=invoke(job+'F',data,'feedback',p)
            try:fb=engine.validate_feedback(fr,data)
            except (ValueError,AssertionError,KeyError,TypeError) as e:failure=dict(stage='feedback',error=repr(e))
            if fb is None:methods['full_ease']=methods['static_jump_h36']
            elif fb['stop']:methods['full_ease']=engine.materialize(rows,local['checkpoint'],quotas)
            else:
                positive=[d['id'] for d in fb['candidate_decisions'] if d['decision']=='prioritize']
                stream=engine.continuation(rows,local,p['config'],matcher,positive)
                methods['full_ease']=engine.materialize(rows,stream['selected'],quotas,stream['scans'])
                save(OUT/'stream-traces'/f'{job}.json',stream)
    for m in methods.values():
        assert m['paid']<=30 and m['paid']==sum(map(len,m['docs'].values()))
        for s in SOURCES:
            assert len(m['selected'][s])==len(set(m['selected'][s]))
            assert set(heads[s])<=set(m['selected'][s])
    if local is not None and sum(map(len,local['checkpoint'].values()))>=8:
        assert all(set(local['checkpoint'][s])<=set(methods['full_ease']['selected'][s]) for s in SOURCES)
    result=dict(**q,methods=methods,initial_valid=initial is not None,feedback_valid=fb is not None,
        feedback_stop=fb['stop'] if fb else None,initial_quotas=local['quotas'] if local else None,
        checkpoint=local['checkpoint'] if local else None,feedback_response=fb,failure=failure)
    save(dest,result);status('question_complete',index=q['index'],failure=failure);return result


def run(limit=None,workers=1):
    p=verify();native.OUT=OUT;native.command=prior.command
    corpus,_,rankings=prior.resources();sample=load(OUT/'sample.json')
    if limit:sample=sample[:limit]
    assert 1<=workers<=p['max_concurrency']
    def guarded(q):
        if STOP.is_set():return None
        try:return process(q,p,corpus,rankings)
        except BaseException:
            STOP.set();raise
    with (OUT/'runner.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fs=[pool.submit(guarded,q) for q in sample]
            for f in fs:f.result()
    if len(sample)==30:
        files=sorted((OUT/'terminal').glob('*.json'));assert len(files)==30
        save(OUT/'selection-lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),files={str(f):sha(f) for f in files},
            calls={str(f):sha(f) for f in (OUT/'calls').glob('*/validated.json')},
            inputs={str(f):sha(f) for f in (OUT/'inputs').glob('*/input.json')}))
        status('selections_sealed')
    else:status('first_question_complete')


def evaluate():
    p=verify();lock=load(OUT/'selection-lock.json');assert sha(OUT/'protocol.json')==lock['protocol_sha256']
    for group in ('files','calls','inputs'):
        for f,h in lock[group].items():assert sha(f)==h
    rows=sorted([load(f) for f in lock['files']],key=lambda r:r['index']);assert len(rows)==30
    corpus,_,_=prior.resources();lookup={(d['title'],d['text']):i for i,d in enumerate(corpus)};wanted={r['qid'] for r in rows}
    source=ROOT/'data/musique-official-v1/musique_ans_v1.0_dev.jsonl'
    assert sha(source)==load(AUDIT/'protocol.json')['data_sha256'];gold={}
    for line in source.open():
        r=json.loads(line)
        if r['id'] in wanted:gold[r['id']]={lookup[(d['title'],d['paragraph_text'])] for d in r['paragraphs'] if d['is_supporting']}
    for r in rows:
        g=gold[r['qid']]
        for m in r['methods'].values():
            ds=set().union(*(set(v) for v in m['docs'].values()));aliases=set().union(*(set(v) for v in m['uniform_docs'].values()))
            m.update(complete=g<=ds,uniform_complete=g<=aliases,recall=len(g&ds)/len(g))
    from scipy.stats import binomtest
    comparisons={}
    for name in p['methods'][:-1]:
        wins=sum(r['methods']['full_ease']['complete'] and not r['methods'][name]['complete'] for r in rows)
        losses=sum(r['methods'][name]['complete'] and not r['methods']['full_ease']['complete'] for r in rows)
        comparisons[name]=dict(wins=wins,losses=losses,delta_pp=(wins-losses)/30*100,
            mcnemar_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)
    usage=Counter();stages=Counter()
    for f in lock['calls']:
        x=load(f);assert x['tools_used']==0;usage.update(x['usage']);stages[Path(f).parent.name[-1]]+=1
    summary=dict(n=30,methods={name:dict(complete=sum(r['methods'][name]['complete'] for r in rows),
        uniform_complete=sum(r['methods'][name]['uniform_complete'] for r in rows),
        mean_recall=float(np.mean([r['methods'][name]['recall'] for r in rows])),
        mean_paid=float(np.mean([r['methods'][name]['paid'] for r in rows]))) for name in p['methods']},
        comparisons=comparisons,initial_valid=sum(r['initial_valid'] for r in rows),feedback_valid=sum(r['feedback_valid'] for r in rows),
        feedback_stops=sum(r['feedback_stop'] is True for r in rows),initial_below_checkpoint=sum(r['checkpoint'] is not None and sum(map(len,r['checkpoint'].values()))<8 for r in rows),
        failures=[dict(index=r['index'],failure=r['failure']) for r in rows if r['failure']],model_calls=sum(stages.values()),stages=dict(stages),usage=dict(usage))
    save(OUT/'results.json',rows);save(OUT/'summary.json',summary)
    report=['# Full EASE on MuSiQue30','',p['pipeline'],'',
        '| Method | Strict complete | Exact-alias complete | Mean support recall | Mean selected records |',
        '|---|---:|---:|---:|---:|']
    for name,m in summary['methods'].items():report.append(f"| {name} | {m['complete']}/30 | {m['uniform_complete']}/30 | {m['mean_recall']:.3f} | {m['mean_paid']:.2f} |")
    report+=['',f'Model calls by stage: {dict(stages)}; usage: {dict(usage)}.',
             '',f'Valid initializations: {summary["initial_valid"]}; valid feedback: {summary["feedback_valid"]}; feedback stops: {summary["feedback_stops"]}; failures: {summary["failures"]}.',
             '', 'Primary comparisons (full EASE minus baseline): '+json.dumps(comparisons),
             '',p['exposure'],'',p['evaluation'],'', 'Adapters:']+['- '+v for v in p['adaptations']]
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n');status('complete',summary=summary)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['prepare','run','evaluate']);a.add_argument('--limit',type=int);a.add_argument('--workers',type=int,default=1);args=a.parse_args()
    try:
        if args.phase=='prepare':prepare()
        elif args.phase=='run':run(args.limit,args.workers)
        else:evaluate()
    except Exception as e:
        if OUT.exists():status('blocked',error=repr(e))
        raise
