"""Prospective three-library quota pilot. One no-tool GPT inference per question.

All arms use the same frozen BM25 queues. No gold access between prepare and
selections seal. Labels in prepare are used only to define the cross-source cohort.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), '/private/tmp/activerank-wide-eval-deps-20261124']
import numpy as np
import mmqa_gpt_native_transport as native
from activeprobe.cheap_queue_metadata import title_key
from ease_text_shards_selector import select

AUDIT = ROOT/'outputs/musique-multisource-feasibility-20261204'
OUT = ROOT/'outputs/musique-three-source-quota30-20261204'
PROMPT = ROOT/'prompts/musique-three-source-needs-quota-v1.txt'
SOURCES = ['S0', 'S1', 'S2']
EQUAL = {s:10 for s in SOURCES}
load = lambda p: json.loads(Path(p).read_text())
sha = native.sha


def save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert load(p) == obj, str(p)
    else:
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')


def status(stage, **kw):
    obj = dict(stage=stage, completed_inferences=len(list((OUT/'judgments').glob('*.json'))),
               completed_selections=len(list((OUT/'selections').glob('*.json'))), total=30,
               started_calls=len(list((OUT/'calls').glob('*/started.json'))), updated_unix=time.time(), **kw)
    (OUT/'status.json').write_text(json.dumps(obj, indent=2)+'\n')
    print(json.dumps(obj), flush=True)


def resources():
    corpus = [json.loads(x) for x in (AUDIT/'public_corpus.jsonl').open()]
    questions = load(AUDIT/'public_questions.json')
    ranks = {s:np.load(AUDIT/f'ranks-s3-seed0-source{i}.npy') for i,s in enumerate(SOURCES)}
    return corpus, questions, ranks


def prepare():
    assert not OUT.exists()
    OUT.mkdir()
    for lock in ('preparation-lock.json','ranking-lock.json'):
        for name,h in load(AUDIT/lock).items():
            assert sha(AUDIT/name)==h
    # Eligibility only; no outcome, rank, hop count, or oracle statistic affects sampling.
    eligible = sorted(r['id'] for line in (AUDIT/'per-query-diagnostics.jsonl').open()
                      if (r:=json.loads(line))['sources']==3 and r['seed_index']==0
                      and r['support_source_count']>=2)
    assert len(eligible)==1879
    seed='ease-musique-prospective30-v1-20261204'
    selected=sorted(eligible,key=lambda q:hashlib.sha256((seed+':'+q).encode()).hexdigest())[:30]
    corpus,questions,ranks=resources(); byid={q['id']:i for i,q in enumerate(questions)}
    sample=[dict(index=i+1,qid=q,question=questions[byid[q]]['question'],corpus_query_index=byid[q])
            for i,q in enumerate(selected)]
    save(OUT/'eligible-ids.json',eligible)
    save(OUT/'sample.json',sample)
    sample_lock=dict(seed=seed,eligible=1879,selected=30,eligible_sha256=sha(OUT/'eligible-ids.json'),
                     sample_sha256=sha(OUT/'sample.json'),
                     rule='30 smallest SHA256(seed:qid) among seed0 cross-source-support questions; no outcomes used')
    save(OUT/'sample-lock.json',sample_lock)
    inputs=[]
    for q in sample:
        qi=q['corpus_query_index']; docs=[]; preview={}
        for s in SOURCES:
            for rank,did in enumerate(ranks[s][qi][:2],1):
                d=corpus[int(did)]
                docs.append(dict(id=f'{s}R{rank:03}',source=s,rank=rank,title=d['title'],text=d['text']))
            preview[s]=[dict(id=f'{s}R{rank:03}',rank=rank,title=corpus[int(did)]['title'])
                        for rank,did in enumerate(ranks[s][qi][:36],1)]
        data=dict(question=q['question'],sources=SOURCES,documents=docs,images=[],metadata_preview=preview,
                  budget=30,initial_paid_counts={s:2 for s in SOURCES},scan_limit_per_source=800)
        p=OUT/'inputs'/f"M{q['index']:02}"/'input.json';save(p,data);inputs.append(p)
    from activeprobe.local_need_match import MODEL
    pins=[Path(__file__),ROOT/'scripts/ease_text_shards_selector.py',Path(native.__file__),PROMPT,
          ROOT/'activeprobe/streaming_skip_probe.py',ROOT/'activeprobe/text_read_filter.py',
          ROOT/'activeprobe/cheap_queue_metadata.py',ROOT/'activeprobe/local_need_match.py',
          AUDIT/'public_corpus.jsonl',AUDIT/'public_questions.json',
          OUT/'sample.json',OUT/'sample-lock.json',OUT/'eligible-ids.json']
    pins += [AUDIT/f'ranks-s3-seed0-source{i}.npy' for i in range(3)]
    pins += [MODEL/n for n in ['model.safetensors','config.json','tokenizer.json']]
    pins += inputs
    protocol=dict(sample=sample_lock,budget=30,source_count=3,partition_seed=0,horizon=800,
        metadata_preview_per_source=36,initial_paid_per_source=2,
        config=dict(text_low=0.2,text_near=0.95),model=native.MODEL,effort=native.EFFORT,
        prompt=PROMPT.read_text(),max_calls=30,max_attempts=30,retries=0,concurrency=1,
        call_spacing_seconds=15,answer_generation_calls=0,feedback_calls=0,
        initializer='One joint needs+explicit-quota call per query; new n-source adaptation, not legacy MMQA two-stage interface.',
        methods=['equal_raw_prefix','equal_jump_query','equal_jump_needs','llm_jump_needs'],
        primary_comparison='llm_jump_needs minus equal_jump_needs; only quota changes, shared needs and selector',
        comparator_cost='equal_jump_needs is a shared-LLM-needs ablation, not a zero-LLM baseline; query-only arms use no model notes',
        controller='One ex-ante quota vector only; no online feedback or answer reader; no training or tuning',
        selector='Original stream_source cue_defer, text filters0.20/0.95, initial2 per source irrevocable; no table context exists; body scoring by frozen local MiniLM is cheap screening, not LLM reading.',
        failure='Invalid contract: retain query; all needs arms revert to shared query-only equal jump. No semantic repair/retry. Three consecutive contract failures pause. Transport failure or unparseable JSON pauses for audit; never silently replay started requests.',
        shortfall='If source has fewer eligible records than its quota, report underfill without gold-guided reallocation; B30 is a cap.',
        evaluation='Seal all30 selections before opening gold. Strict original support-document coverage primary, support recall secondary, exact paired McNemar, query bootstrap. Overlapping documents mean bootstrap is descriptive, not component independence.',
        limits='Artificial title-hash shards; cross-source annotation cohort, not whole dev; feasibility aggregate exposed but no question-outcome sampling; no answer-accuracy claim.',
        input_hashes={str(p):sha(p) for p in pins})
    save(OUT/'protocol.json',protocol);status('prepared')


def verify():
    p=load(OUT/'protocol.json')
    for name,h in p['input_hashes'].items():assert sha(name)==h,name
    return p


def validate(obj,data):
    assert set(obj)=={'needs_plan','quotas','source_basis','reason'}
    quotas=obj['quotas'];assert set(quotas)==set(SOURCES)
    assert all(type(v) is int and 2<=v<=26 for v in quotas.values()) and sum(quotas.values())==30
    plan=obj['needs_plan']
    assert set(plan)=={'answer_type','abstract_steps','requirements','bindings','alternatives','optional_checks','reader_contract_risks','source_need_ids'}
    assert isinstance(plan['answer_type'],str) and isinstance(obj['reason'],str)
    assert isinstance(plan['abstract_steps'],list) and all(isinstance(x,str) for x in plan['abstract_steps'])
    requirements=plan['requirements'];assert isinstance(requirements,list) and 1<=len(requirements)<=8
    heads={d['id']:d for d in data['documents']}; ids=set()
    def strings(x):return isinstance(x,list) and all(isinstance(i,str) for i in x)
    for r in requirements:
        assert set(r)=={'id','question_span','kind','relation','sources','status','evidence_ids'}
        assert isinstance(r['id'],str) and r['id'] and r['id'] not in ids; ids.add(r['id'])
        assert isinstance(r['question_span'],str) and r['question_span'] and r['question_span'] in data['question']
        assert r['kind'] in ('explicit_constraint','given_scope')
        assert isinstance(r['relation'],str) and r['relation'].strip()
        assert strings(r['sources']) and set(r['sources'])<=set(SOURCES)
        assert r['status'] in ('open','supported','conflicted','given')
        assert strings(r['evidence_ids']) and set(r['evidence_ids'])<=set(heads)
        if r['status'] in ('supported','conflicted'):assert r['evidence_ids']
        if r['status']=='given':assert r['kind']=='given_scope'
    assert isinstance(plan['bindings'],list)
    for b in plan['bindings']:
        assert set(b)=={'requirement_id','candidate','status','evidence_ids'}
        assert b['requirement_id'] in ids and b['status'] in ('tentative','supported','conflicted')
        assert strings(b['evidence_ids']) and b['evidence_ids'] and set(b['evidence_ids'])<=set(heads)
        assert any(heads[e]['title']==b['candidate'] for e in b['evidence_ids'])
    assert isinstance(plan['alternatives'],list)
    for a in plan['alternatives']:
        assert set(a)=={'reading','requirement_ids','evidence_ids'} and isinstance(a['reading'],str)
        assert strings(a['requirement_ids']) and set(a['requirement_ids'])<=ids
        assert strings(a['evidence_ids']) and set(a['evidence_ids'])<=set(heads)
    assert isinstance(plan['optional_checks'],list)
    for a in plan['optional_checks']:
        assert set(a)=={'check','why_optional'} and all(isinstance(v,str) for v in a.values())
    assert strings(plan['reader_contract_risks'])
    assert set(plan['source_need_ids'])==set(SOURCES) and set(obj['source_basis'])==set(SOURCES)
    for s in SOURCES:
        assert strings(plan['source_need_ids'][s]) and set(plan['source_need_ids'][s])<=ids
        b=obj['source_basis'][s]
        assert set(b)=={'remaining_need_ids','demand','uncertainty'}
        assert strings(b['remaining_need_ids']) and set(b['remaining_need_ids'])<=ids
        assert isinstance(b['demand'],str) and b['uncertainty'] in ('low','medium','high')
    return obj


def command(workspace,images):
    args=BASE_COMMAND(workspace,images)
    flags={'model_provider':'openai_https','model_providers.openai_https.name':'OpenAI HTTPS',
      'model_providers.openai_https.base_url':'https://chatgpt.com/backend-api/codex',
      'model_providers.openai_https.wire_api':'responses','model_providers.openai_https.supports_websockets':False,
      'model_providers.openai_https.request_max_retries':0,'model_providers.openai_https.stream_max_retries':0,
      'model_providers.openai_https.requires_openai_auth':True}
    extras=[]
    for k,v in flags.items():extras+=['-c',k+'='+json.dumps(v)]
    return args[:-1]+extras+args[-1:]


BASE_COMMAND=native.command


def infer():
    p=verify();native.OUT=OUT;native.command=command;consecutive=0
    for q in load(OUT/'sample.json'):
        job=f"M{q['index']:02}";dest=OUT/'judgments'/f'{job}.json'
        if dest.exists():
            consecutive=0 if load(dest)['valid'] else consecutive+1
            continue
        calls=list((OUT/'calls').glob('*/started.json')); folder=OUT/'calls'/job
        workspace=OUT/'inputs'/job
        if (folder/'started.json').exists() and not (folder/'validated.json').exists():
            receipt=native.validate_trace(folder/'stdout.jsonl',workspace,False)
            receipt['wall_seconds']=None;save(folder/'validated.json',receipt)
        if not (folder/'started.json').exists():
            assert len(calls)<p['max_calls']
            wait=max([load(f)['started_unix'] for f in calls]+[0])+p['call_spacing_seconds']-time.time()
            if wait>0:time.sleep(wait)
        status('model_running',job=job)
        receipt=native.call(job,workspace,p['prompt'],False)
        try:
            obj=validate(receipt['response'],load(workspace/'input.json'));failure=None;consecutive=0
        except (AssertionError,TypeError,KeyError,ValueError) as e:
            obj=None;failure=repr(e);consecutive+=1
        save(dest,dict(index=q['index'],qid=q['qid'],valid=obj is not None,response=obj,
                       failure=failure,trace_sha256=receipt['trace_sha256']))
        status('inference_complete',job=job,valid=obj is not None)
        if consecutive>=3:raise RuntimeError('Three consecutive contract failures; audit required')
    status('all_inferences_complete')


class Matcher:
    def __init__(self):self.model=None;self.new=0;self.hits=0
    @lru_cache(maxsize=24000)
    def encode(self,text):
        path=OUT/'local-embedding-cache'/(hashlib.sha256(text.encode()).hexdigest()+'.npy')
        if path.exists():self.hits+=1;return np.load(path,allow_pickle=False)
        if self.model is None:
            from activeprobe.local_need_match import LocalNeedMatcher
            self.model=LocalNeedMatcher()
        array=self.model.encode(text);path.parent.mkdir(exist_ok=True);np.save(path,array,allow_pickle=False);self.new+=1
        return array
    def score(self,text,needs):
        array=self.encode(text)
        return max(float((array@self.encode(n).T).max()) for n in needs)


def precache():
    verify();corpus,_,ranks=resources();matcher=Matcher();docs=set()
    for q in load(OUT/'sample.json'):
        for s in SOURCES:docs.update(ranks[s][q['corpus_query_index']].tolist())
    for i,did in enumerate(sorted(docs),1):
        matcher.encode(corpus[did]['text'])
        if i%250==0 or i==len(docs):
            progress=dict(completed=i,total=len(docs),new_encodings=matcher.new,cache_hits=matcher.hits,llm_calls=0)
            (OUT/'precache-status.json').write_text(json.dumps(progress,indent=2)+'\n')
            print(json.dumps(progress),flush=True)


def selection():
    p=verify();corpus,_,ranks=resources();matcher=Matcher()
    for q in load(OUT/'sample.json'):
        job=f"M{q['index']:02}";dest=OUT/'selections'/f'{job}.json'
        if dest.exists():continue
        status('selecting',job=job,local_new_encodings=matcher.new)
        judgment=load(OUT/'judgments'/f'{job}.json');qi=q['corpus_query_index']
        queues={s:ranks[s][qi].tolist() for s in SOURCES}
        query=select(q['question'],queues,corpus,[q['question']],set(),EQUAL,p['config'],matcher)
        if judgment['valid']:
            obj=judgment['response'];plan=obj['needs_plan']
            needs=[q['question']]+[r['relation'] for r in plan['requirements']]
            bindings={title_key(b['candidate']) for b in plan['bindings']}
            equal=select(q['question'],queues,corpus,needs,bindings,EQUAL,p['config'],matcher)
            model=select(q['question'],queues,corpus,needs,bindings,obj['quotas'],p['config'],matcher)
        else:equal=model=query
        raw=dict(quotas=EQUAL,docs={s:order[:10] for s,order in queues.items()},paid=30)
        methods=dict(equal_raw_prefix=raw,equal_jump_query=query,equal_jump_needs=equal,llm_jump_needs=model)
        for m in methods.values():
            assert m['paid']<=30 and m['paid']==sum(map(len,m['docs'].values()))
            for s,ds in m['docs'].items():
                assert len(ds)==len(set(ds)) and set(queues[s][:2])<=set(ds)
                assert set(ds)<=set(queues[s]) and len(ds)<=m['quotas'][s]
        save(dest,dict(**q,initial_valid=judgment['valid'],methods=methods))
        status('selection_complete',job=job,local_new_encodings=matcher.new)
    files=list((OUT/'selections').glob('*.json'));assert len(files)==30
    save(OUT/'selection-lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),
         files={str(f):sha(f) for f in files},judgments={str(f):sha(f) for f in (OUT/'judgments').glob('*.json')}))
    status('selections_sealed')


def evaluate():
    p=verify();lock=load(OUT/'selection-lock.json');assert lock['protocol_sha256']==sha(OUT/'protocol.json')
    for name,h in {**lock['files'],**lock['judgments']}.items():assert sha(name)==h
    rows=sorted([load(f) for f in lock['files']],key=lambda x:x['index']);assert len(rows)==30
    corpus,_,_=resources();lookup={(d['title'],d['text']):i for i,d in enumerate(corpus)}
    ids={q['qid'] for q in rows};gold={}
    for line in (ROOT/'data/musique-official-v1/musique_ans_v1.0_dev.jsonl').open():
        q=json.loads(line)
        if q['id'] in ids:gold[q['id']]={lookup[(d['title'],d['paragraph_text'])] for d in q['paragraphs'] if d['is_supporting']}
    for row in rows:
        g=gold[row['qid']]
        for m in row['methods'].values():
            ds=set().union(*(set(x) for x in m['docs'].values()))
            m.update(complete=g<=ds,recall=len(g&ds)/len(g))
    from scipy.stats import binomtest
    gain=sum(r['methods']['llm_jump_needs']['complete'] and not r['methods']['equal_jump_needs']['complete'] for r in rows)
    loss=sum(r['methods']['equal_jump_needs']['complete'] and not r['methods']['llm_jump_needs']['complete'] for r in rows)
    delta=np.array([int(r['methods']['llm_jump_needs']['complete'])-int(r['methods']['equal_jump_needs']['complete']) for r in rows])
    rng=np.random.default_rng(20261204);boots=delta[rng.integers(0,30,size=(10000,30))].mean(axis=1)
    usage=Counter();receipts=list((OUT/'calls').glob('*/validated.json'))
    for f in receipts:
        receipt=load(f);assert receipt['tools_used']==0;usage.update(receipt['usage'])
    summary=dict(n=30,methods={name:dict(complete=sum(r['methods'][name]['complete'] for r in rows),
         mean_recall=float(np.mean([r['methods'][name]['recall'] for r in rows])),
         mean_paid=float(np.mean([r['methods'][name]['paid'] for r in rows]))) for name in p['methods']},
         paired=dict(gains=gain,losses=loss,delta_pp=float(delta.mean()*100),
                     mcnemar_exact_p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.0,
                     descriptive_bootstrap95_pp=(np.quantile(boots,[.025,.975])*100).tolist()),
         valid_initial=sum(r['initial_valid'] for r in rows),model_calls=len(receipts),usage=dict(usage),
         quota_changed=sum(r['methods']['llm_jump_needs']['quotas']!=EQUAL for r in rows),
         underfilled={n:sum(r['methods'][n]['paid']<30 for r in rows) for n in p['methods']},
         caveats=p['limits'])
    save(OUT/'results.json',rows);save(OUT/'summary.json',summary)
    text=['# MuSiQue three-library quota pilot','',
          '30 hash-random questions from the predeclared seed0 cross-source cohort. B30, H800, initial two per library, H36 title previews. No answer generation.',
          '', '| Method | Complete coverage | Mean support recall | Mean selected records |',
          '|---|---:|---:|---:|']
    for name,s in summary['methods'].items():text.append(f"| {name} | {s['complete']}/30 | {s['mean_recall']:.3f} | {s['mean_paid']:.2f} |")
    text += ['',f'Paired LLM quota versus equal quota with shared needs: {gain} gains, {loss} losses. Exact McNemar p={summary["paired"]["mcnemar_exact_p"]:.4g}.',
             '',f'Valid initial contracts: {summary["valid_initial"]}/30; observed model calls: {len(receipts)}; usage: {dict(usage)}.',
             '', 'The needs-conditioned equal arm shares the LLM plan; it is not a zero-LLM baseline. The query-only and raw-prefix baselines use no model judgments. Native transport traces must contain no tool calls.',
             '', 'This is an n-text-source adaptation with a joint one-call initializer, not an exact replication of the MMQA two-stage initializer. Original stream engine and text filters are unchanged; no model training or outcome-based tuning.',
             '',p['limits'],'','Per-query bootstrap is descriptive and does not account for shared-document dependence. Degenerate intervals are not evidence of population equivalence.','']
    (OUT/'REPORT.md').write_text('\n'.join(text));status('complete',summary=summary)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['prepare','infer','precache','select','evaluate'])
    action=a.parse_args().phase
    try:{'prepare':prepare,'infer':infer,'precache':precache,'select':selection,'evaluate':evaluate}[action]()
    except Exception as e:
        if OUT.exists():status('blocked',phase=action,error=repr(e))
        raise
