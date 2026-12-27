"""Frozen explicit numerical-quota confirmation on30 project-unexposed questions."""
import argparse,fcntl,gzip,json,shutil,sys,time
from collections import Counter
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/private/tmp/activerank-wide-eval-deps-20261124']
import mmqa_aggregate30 as base
import run_ease_attribution_20261204 as attr
from run_ease_explicit_quota_pilot_20261204 import validate
from ease_frozen_stream_selector import select
from activeprobe.cheap_queue_metadata import title_key
OUT=ROOT/'outputs/ease-quota-fresh30-run-20261204'
POOL=ROOT/'outputs/ease-quota-fresh30-pool-20261204'
PROMPT=ROOT/'prompts/explicit-source-quota-v1.txt'
PRIOR=ROOT/'outputs/mmqa-validation300-run-20261130'
load,sha,save,write=base.load,base.sha,base.save,base.write
NAMES=['equal15_15','development_fixed18_12','local_mapper','explicit_llm']


def status(stage,**kw):
    d=dict(stage=stage,completed=len(list((OUT/'terminal').glob('*.json'))),total=30,
        attempts=len(list((OUT/'calls').glob('*/started.json'))),valid_calls=len(list((OUT/'calls').glob('*/validated.json'))),updated_unix=time.time(),**kw)
    (OUT/'status.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d),flush=True)


@lru_cache(maxsize=1)
def matcher():return attr.Matcher()


class ProfileMatcher:
    def score(self,text,notes):
        v=matcher().encode(text)
        return {n['id']:float((v@matcher().encode(n['text']).T).max()) for n in notes}


def initial_failure(q,job,exc):
    f=dict(stage='initial',job=job,error=repr(exc),fallback='shared query-only equal15/15 jump for all arms',repaired=False)
    save(OUT/'failures'/f'{job}.json',f);save(OUT/'initial-failures'/f"{q['qid']}.json",f)
    return None


def install():
    base.OUT=OUT;base.POOL=POOL;base.status=status;base.install()
    base.old.initial_failure=initial_failure
    base.old.matcher=lambda:ProfileMatcher()
    attr.OUT=OUT
    # All encoder caches are keyed by literal text, not outcomes or identifiers.


def prepare():
    assert not OUT.exists();OUT.mkdir()
    for f in ('preparation-lock.json','corpus-lock.json'):
        for n,h in load(POOL/f)['hashes'].items():assert sha(POOL/n)==h
    assert sha(POOL/'rankings.json')==load(POOL/'rankings-lock.json')['rankings_sha256']
    qs=load(POOL/'inference-questions.json');assert len(qs)==30
    p=load(PRIOR/'protocol.json')
    tmap={t['id']:dict(title=t['title'],table_name=t['table']['table_name'],header=[c['column_name'] for c in t['table']['header']],rows=[[c['text'] for c in row] for row in t['table']['table_rows']]) for t in load(POOL/'common-tables.json')}
    save(OUT/'common-tables.json',{q['qid']:tmap[q['metadata']['table_id']] for q in load(POOL/'questions.json')})
    shutil.copyfile(PRIOR/'legacy-initial-config.json',OUT/'legacy-initial-config.json')
    proto=dict(questions=qs,model=base.old.native.MODEL,effort=base.old.native.EFFORT,
        config=dict(p['config'],image_similarity=None),needs_prompt=p['needs_prompt'],parameter_prompt=p['parameter_prompt'],
        explicit_prompt=PROMPT.read_text(),explicit_prompt_sha256=sha(PROMPT),
        max_model_calls=90,max_attempts=90,max_no_output_transport_retries=0,request_start_spacing_seconds=15,concurrency=1,
        budget=30,executor_horizon=800,mapper_metadata_horizon=36,initial_paid={'text':2,'image':2},methods=NAMES,
        sampling=load(POOL/'sample-lock.json'),
        initial='Unchanged two-call historical initializer, including its legacy B8 needs/B12 parameter interfaces, then B30 state rebase and H36 local planning. Same initial state shared across all arms.',
        explicit='Frozen12-pilot prompt, unchanged. One additional GPT call with initial2+2 and cached state plus sameH36 metadata available to local mapper; no feedback or reader call.',
        quota='Normalize local quotas toB30 using frozen proportional deficit rule. Equal15/15 and development-fixed18/12 declared before new results. All selectors use frozen needs-conditioned cue_defer atH800.',
        fixed_prior='18/12 was selected on the earlier400-question development set, disjoint inqid and normalized query from this sample. It is no longer tuned on confirmation outcomes.',
        failure='Retain all30; invalid initial state gives all four arms shared query-only15/15 jump fallback and omits numeric call. Invalid numeric schema uses local mapper quota. No semantic repairs/repeats. Transport failure pauses. Three consecutive initial failures pause for audit.',
        scoring='Seal all30 four-arm selections before accessing support labels. Strict complete text+image annotation coverage primary; recall secondary; paired query/table cluster bootstrap and exactMcNemar with Holm adjustment over three predeclared contrasts.',
        limitations='Project-unexposed official-train questions; not official-test, pretraining-clean or resource-disjoint. No answers generated. Extra numerical-call cost is reported separately; not inference-cost matched.',
        new_reader_calls=0,training=False,parameter_tuning=False)
    pins=[Path(__file__),ROOT/'scripts/ease_frozen_stream_selector.py',ROOT/'scripts/run_ease_explicit_quota_pilot_20261204.py',
        Path(base.__file__),Path(base.old.__file__),Path(base.old.native.__file__),Path(attr.__file__),ROOT/'scripts/mmqa_conditional_acquisition_pilot.py',PROMPT,
        OUT/'common-tables.json',OUT/'legacy-initial-config.json',PRIOR/'protocol.json',
        ROOT/'outputs/ease-quota-opportunity400-20261204/summary.json',ROOT/'outputs/ease-explicit-quota-pilot12-20261204/protocol.json',
        ROOT/'outputs/ease-quota-fresh30-selector-verification-20261204/verification.json']
    pins+=list((ROOT/'activeprobe').glob('*.py'))
    pins += [POOL/n for n in ('questions.json','inference-questions.json','sample-lock.json','rankings.json','rankings-lock.json','image-embeddings.json','image-receipts.json','asset-quality.json','text-catalog.json','image-catalog.json','corpus-lock.json')]
    proto['input_hashes']={str(f):sha(f) for f in pins}
    save(OUT/'protocol.json',proto);status('prepared')


def run_question(q,p):
    dest=OUT/'terminal'/f"{q['qid']}.json"
    if dest.exists():return load(dest)
    fp=OUT/'initial-failures'/f"{q['qid']}.json"
    a=None if fp.exists() else base.old.initial(q,p)
    ranks,cats,_,tables,_=base.old.resources();order={'text':ranks[q['qid']]['text'],'image':ranks[q['qid']]['image_clip']}
    response=None;failure=None;oldq=None
    if a is None:
        quotas={n:{'text':15,'image':15} for n in NAMES};texts=[q['question']];bindings=set();failure=load(fp)
    else:
        tl=base.old.timelines(q,a,p['config'])
        allocation=base.old.plan(a['state'],a['parameters'],tl,p['config'],a['acquisition'],a['priorities'])
        save(OUT/'initial-plans'/f"{q['qid']}.json",allocation)
        oldq=allocation['paid_counts'];mapped=attr.full_budget_quota(oldq)
        data,files=base.old.evidence(q,{'text':['T01','T02'],'image':['I01','I02']})
        fields=('id','rank','title','action','scope_match','question_match','cross_source_match')
        data.update(initial_state=a['state'],initial_parameters=a['parameters'],initial_hypothesis_priorities=a['priorities'],initial_acquisition=a['acquisition'],
            observed_paid_counts={'text':2,'image':2},budget_records=30,executor_scan_limit_per_source=800,
            metadata_preview_limit=36,metadata_preview={s:[{k:r[k] for k in fields if k in r} for r in rows] for s,rows in tl.items()})
        receipt=base.invoke(f"Q{q['index']:02d}",data,files,p['explicit_prompt'],p);response=receipt['response']
        try:numeric=validate(response,data)
        except (AssertionError,TypeError,KeyError) as e:
            numeric=mapped;failure=dict(stage='numeric_schema',error=repr(e),fallback='local_mapper',repaired=False)
        quotas=dict(equal15_15={'text':15,'image':15},development_fixed18_12={'text':18,'image':12},local_mapper=mapped,explicit_llm=numeric)
        notes=load(OUT/'profiles'/f"{q['qid']}.json")['notes'];texts=[n['text'] for n in notes]
        bindings={title_key(t) for hh in a['parameters']['hypotheses'].values() for r in hh.values() for t in r['entity_titles']}
    methods=select(q['question'],order,cats,tables[q['qid']],texts,bindings,quotas,p['config'],matcher(),lambda did:sha(base.old.canonical(did)))
    result=dict(**q,initial_valid=a is not None,original_local_quota=oldq,quota_normalized=oldq is not None and sum(oldq.values())!=30,
        methods=methods,response=response,failure=failure)
    save(dest,result);status('question_complete',index=q['index']);return result


def run():
    install();p=load(OUT/'protocol.json');base.verify(p)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);failed=0
        try:
            for q in p['questions']:
                r=run_question(q,p);failed=failed+1 if not r['initial_valid'] else 0
                if failed>=3:raise RuntimeError('Three consecutive initial failures; audit required')
            fs=list((OUT/'terminal').glob('*.json'));assert len(fs)==30
            save(OUT/'selection-lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),files={f.name:sha(f) for f in fs}))
            status('selections_sealed',new_local_encodings=matcher().new,embedding_cache_hits=matcher().cache_hits)
        except Exception as e:status('blocked',error=repr(e));raise


def evaluate():
    from finalize_ease_results_20261204 import paired
    lock=load(OUT/'selection-lock.json');assert sha(OUT/'protocol.json')==lock['protocol_sha256']
    rs=[]
    for n,h in lock['files'].items():
        f=OUT/'terminal'/n;assert sha(f)==h;rs.append(load(f))
    rs.sort(key=lambda r:r['index']);ids={r['qid'] for r in rs}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ('text','image')} for line in f if (q:=json.loads(line))['qid'] in ids}
    for r in rs:
        g=gold[r['qid']]
        for m in r['methods'].values():
            m['complete']=all(g[s]<=set(m['docs'][s]) for s in g)
            m['recall']=sum(len(g[s]&set(m['docs'][s])) for s in g)/sum(map(len,g.values()))
    tables={q['qid']:q['metadata']['table_id'] for q in load(POOL/'questions.json')}
    comparisons={n:paired([r['methods']['explicit_llm']['complete'] for r in rs],[r['methods'][n]['complete'] for r in rs],[tables[r['qid']] for r in rs]) for n in NAMES if n!='explicit_llm'}
    previous=0
    for i,n in enumerate(sorted(comparisons,key=lambda n:comparisons[n]['mcnemar_exact_two_sided_p'])):
        previous=max(previous,min(1,(3-i)*comparisons[n]['mcnemar_exact_two_sided_p']));comparisons[n]['holm_p']=previous
    usage={};counts=Counter()
    for f in (OUT/'calls').glob('*/validated.json'):
        stage='explicit' if f.parent.name.startswith('Q') else 'initial';counts[stage]+=1
        c=usage.setdefault(stage,Counter());c.update(load(f)['usage'])
    summary=dict(n=30,methods={n:dict(complete=sum(r['methods'][n]['complete'] for r in rs),recall=sum(r['methods'][n]['recall'] for r in rs)/30,mean_records=sum(r['methods'][n]['paid'] for r in rs)/30) for n in NAMES},
        explicit_vs=comparisons,call_counts=dict(counts),usage={k:dict(v) for k,v in usage.items()},
        initial_failures=sum(not r['initial_valid'] for r in rs),numeric_failures=sum(bool(r['failure'] and r['failure']['stage']=='numeric_schema') for r in rs),
        quota_normalized=sum(r['quota_normalized'] for r in rs),quota_changed=sum(r['methods']['local_mapper']['quotas']!=r['methods']['explicit_llm']['quotas'] for r in rs),
        valid_initial_subset={n:dict(n=sum(r['initial_valid'] for r in rs),complete=sum(r['methods'][n]['complete'] for r in rs if r['initial_valid'])) for n in NAMES},
        qualification='Project-unexposed official-train30; reused corpus resources possible. Strict document coverage, not QA accuracy. Same frozen selector and needs features; explicit method adds a third initial call. All sampled cases retained.')
    save(OUT/'results.json',rs);save(OUT/'summary.json',summary);status('complete',summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','evaluate']);globals()[p.parse_args().action]()
