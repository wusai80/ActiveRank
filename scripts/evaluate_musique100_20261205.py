"""Seal public baseline selections, then score old30/new70/pooled100 identically."""
import argparse
from collections import Counter
import json,sys
from pathlib import Path
import numpy as np
import run_musique_full_ease100_20261205 as exp
from activeprobe.rag_baseline_adapters import Upstream,adaptive_k
ROOT=exp.ROOT;OUT=exp.OUT;NEW=exp.NEW;OLD=exp.OLD
GME=ROOT/'outputs/musique-gme100-20261205'
load,save,sha=exp.load,exp.save,exp.sha

def baselines():
    payload=GME/'payload';remote=GME/'remote-results'
    summary=load(remote/'encoder-summary.json');assert summary['questions']==100
    assert summary['protocol_sha256']==sha(payload/'protocol.json')
    p=load(payload/'protocol.json')
    for f,h in p['inputs'].items():assert sha(payload/f)==h
    upstream=Upstream(ROOT/'upstream/rag-baseline-sources-20261126')
    corpus,_,ranks=exp.base.prior.resources()
    sample=load(OUT/'sample.json');doc_lookup={d['doc_id']:i for i,d in enumerate(corpus)}
    for q in sample:
        f=remote/'terminal'/f"M{q['index']:03}.json";assert sha(f)==summary['terminal_hashes'][f.name]
        r=load(f);assert r['qid']==q['qid'] and r['protocol_sha256']==summary['protocol_sha256']
        scores=[dict(v,score_space=p['model']+'@'+p['revision']) for v in r['scores']]
        ak=adaptive_k(upstream,scores,score_space=scores[0]['score_space'],cap=30)
        methods=dict(r['methods']);methods['adaptive_k']=ak['selected_ids']
        queues={s:ranks[s][q['corpus_query_index']].tolist() for s in exp.base.SOURCES}
        rows=exp.base.engine.records(q['question'],queues,corpus)
        native={v['doc_id']:(s,v['id']) for s,rs in rows.items() for v in rs}
        assert {doc_lookup[v['id']] for v in scores}==set(native)
        final={}
        for name,ids in methods.items():
            selected={s:[] for s in exp.base.SOURCES}
            assert len(ids)==len(set(ids)) and len(ids)<=30
            for d in ids:
                source,eid=native[doc_lookup[d]];selected[source].append(eid)
            final[name]=exp.base.engine.materialize(rows,selected,scans={s:800 for s in exp.base.SOURCES})
        save(OUT/'baselines'/f"M{q['index']:03}.json",dict(index=q['index'],qid=q['qid'],methods=final,adaptive_k=ak))
    files=sorted((OUT/'baselines').glob('*.json'));assert len(files)==100
    save(OUT/'baseline-lock.json',dict(protocol_sha256=sha(payload/'protocol.json'),encoder_summary_sha256=sha(remote/'encoder-summary.json'),
      files={str(f):sha(f) for f in files},selector_sha256=sha(ROOT/'activeprobe/rag_baseline_adapters.py'),
      upstream_manifest_sha256=sha(ROOT/'upstream/rag-baseline-sources-20261126/manifest.json'),script_sha256=sha(__file__)))
    print(json.dumps(dict(stage='baselines_sealed',n=100,new_llm_calls=0)),flush=True)

def evaluate():
    from scipy.stats import binomtest
    exp.configure();exp.base.verify()
    assert load(NEW/'verification.json')['passed'] and load(OLD/'verification.json')['passed']
    for run in (OLD,NEW):
        lock=load(run/'selection-lock.json');assert lock['protocol_sha256']==sha(run/'protocol.json')
        for group in ('files','calls','inputs'):
            for f,h in lock[group].items():assert sha(f)==h
    bl=load(OUT/'baseline-lock.json')
    assert bl['protocol_sha256']==sha(GME/'payload/protocol.json')
    for f,h in bl['files'].items():assert sha(f)==h
    sample=load(OUT/'sample.json');rows=[];pins={}
    for q in sample:
        run=OLD if q['index']<=30 else NEW
        f=run/'terminal'/f"M{q['index']:02}.json";r=load(f);pins[str(f)]=sha(f)
        assert r['qid']==q['qid']
        b=load(OUT/'baselines'/f"M{q['index']:03}.json");assert b['qid']==q['qid']
        r['methods'].update(b['methods']);r['cohort']='old30' if q['index']<=30 else 'new70';rows.append(r)
    save(OUT/'combined-selection-lock.json',dict(files=pins,baseline_lock_sha256=sha(OUT/'baseline-lock.json'),sample_sha256=sha(OUT/'sample.json')))
    # Gold access begins only after every method's selected records are sealed.
    corpus,_,_=exp.base.prior.resources();lookup={(d['title'],d['text']):i for i,d in enumerate(corpus)}
    source=ROOT/'data/musique-official-v1/musique_ans_v1.0_dev.jsonl'
    assert sha(source)==load(exp.base.AUDIT/'protocol.json')['data_sha256']
    wanted={r['qid'] for r in rows};gold={}
    for line in source.open():
        r=json.loads(line)
        if r['id'] in wanted:gold[r['id']]={lookup[(d['title'],d['paragraph_text'])] for d in r['paragraphs'] if d['is_supporting']}
    for r in rows:
        g=gold[r['qid']]
        for m in r['methods'].values():
            ds=set().union(*(set(v) for v in m['docs'].values()));aliases=set().union(*(set(v) for v in m['uniform_docs'].values()))
            m.update(complete=g<=ds,uniform_complete=g<=aliases,recall=len(g&ds)/len(g))
    methods=list(rows[0]['methods']);summaries={}
    for cohort,rr in [('old30',rows[:30]),('new70',rows[30:]),('pooled100',rows)]:
        n=len(rr);stats={};comparisons={}
        for name in methods:
            ms=[r['methods'][name] for r in rr]
            stats[name]=dict(n=n,complete=sum(m['complete'] for m in ms),coverage_pct=100*np.mean([m['complete'] for m in ms]),
              mean_recall=float(np.mean([m['recall'] for m in ms])),mean_paid=float(np.mean([m['paid'] for m in ms])),
              uniform_complete=sum(m['uniform_complete'] for m in ms))
            if name=='full_ease':continue
            deltas=np.array([int(r['methods']['full_ease']['complete'])-int(r['methods'][name]['complete']) for r in rr])
            wins=int((deltas==1).sum());losses=int((deltas==-1).sum())
            rng=np.random.default_rng(20261205)
            ci=np.quantile(deltas[rng.integers(0,n,(10000,n))].mean(axis=1)*100,[.025,.975]).tolist()
            comparisons[name]=dict(wins=wins,losses=losses,delta_pp=float(deltas.mean()*100),bootstrap95_pp=ci,
              exact_mcnemar_p=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.)
        summaries[cohort]=dict(n=n,methods=stats,comparisons=comparisons)
    costs={}
    for label,run in [('reused30',OLD),('new70',NEW)]:
        usage=Counter();stages=Counter();lock=load(run/'selection-lock.json')
        for f in lock['calls']:
            r=load(f);assert r['tools_used']==0;usage.update(r['usage']);stages[Path(f).parent.name[-1]]+=1
        costs[label]=dict(successful_calls=sum(stages.values()),stages=dict(stages),usage=dict(usage),
          attempts=len(list((run/'calls').glob('*/started.json')))+(2 if run==OLD else 0))
    result=dict(cohorts=summaries,costs=costs,semantic_failures=[dict(index=r['index'],failure=r['failure']) for r in rows if r['failure']],
      initial_stops=[r['index'] for r in rows if r['checkpoint'] and sum(map(len,r['checkpoint'].values()))<8],feedback_stops=[r['index'] for r in rows if r['feedback_stop']])
    save(OUT/'results.json',rows);save(OUT/'summary.json',result)
    report=['# Full EASE: 100 MuSiQue cross-source questions','',
      'B30 cap; original-query BM25 top800 per source; three title-hash text shards. Same frozen full EASE needs → parameters → local allocator → checkpoint8 aggregate feedback → H800 cue-defer continuation. Final evaluated variant preserves initial numerical source quotas after feedback.',
      '', 'Reuse30 previously exposed questions; add70 from the next original hash-sampling positions without outcome selection. No model training or threshold tuning. No answer-generation calls; these are support-evidence coverage results, not answer accuracy.',
      '', '| Method | Old30 full coverage | New70 full coverage | All100 full coverage | All100 mean recall | Mean records |',
      '|---|---:|---:|---:|---:|---:|']
    for name in methods:
        m=summaries['pooled100']['methods'][name]
        report.append(f"| {name} | {summaries['old30']['methods'][name]['complete']}/30 | {summaries['new70']['methods'][name]['complete']}/70 | {m['complete']}/100 | {m['mean_recall']:.3f} | {m['mean_paid']:.2f} |")
    report+=['','Independent selectors: GME global Top30, original pinned Adaptive-k largest-gap+5 buffer (10% tail ignored), MMR primary λ=.5 and predeclared sensitivities .75/.9. Each uses the same 3×800 raw candidate union, original question only, and one shared pinned GME encoder pass. No baseline receives EASE needs. Adaptive-k may use fewer than30 records.',
      '', 'Equal query jump is a local no-LLM control. Initial prefix/static H36/static H800 are EASE ablations sharing initialization cost, not independent methods.',
      '', '## Paired full-EASE coverage comparisons (pooled100)','',
      '| Comparator | Gains | Losses | Difference (pp) | Paired bootstrap95 (pp) | Exact McNemar p |','|---|---:|---:|---:|---:|---:|']
    for name,c in summaries['pooled100']['comparisons'].items():report.append(f"| {name} | {c['wins']} | {c['losses']} | {c['delta_pp']:.1f} | {c['bootstrap95_pp']} | {c['exact_mcnemar_p']:.4f} |")
    report+=['','## Cost and limitations','',json.dumps(costs,indent=2),
      '', 'Cached input/reasoning token counters are subsets of input/output, respectively. Reused30 cost is reported separately, not erased; the two old transport failures had unknown provider-side usage. Local encoder work is separate from generative token usage.',
      '', f"Semantic fallback cases: {result['semantic_failures']}. Initial stops: {result['initial_stops']}. Feedback stops: {result['feedback_stops']}.",
      '', 'This is a derived retrieval setting over the shared MuSiQue dev-context corpus, not native MuSiQue QA or natural semantic domains. Source split is title-hash-based; cross-source support annotations do not rule out alternate single-source evidence. Per-query bootstrap is descriptive because documents overlap. No end-to-end QA or efficiency superiority follows from coverage alone.',
      '', '[Adaptive-k official implementation](https://github.com/megagonlabs/adaptive-k-retrieval); [MMR original paper](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf).']
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n')
    print(json.dumps(result),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['baselines','evaluate']);args=a.parse_args()
    baselines() if args.phase=='baselines' else evaluate()
