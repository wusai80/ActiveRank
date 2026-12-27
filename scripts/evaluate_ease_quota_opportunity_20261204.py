"""Retrospective B30 allocation envelope; gold used only after decision seal."""
import gzip,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from diagnose_ease_quota_opportunity_20261204 import OUT,BASE,RUN,GME,load,sha,SOURCES
from activeprobe.need_conditioned_online import plan


def main():
    lock=load(OUT/'selection-lock.json')
    assert lock['protocol_sha256']==sha(OUT/'protocol.json')
    rows=[]
    for name,h in lock['files'].items():
        p=OUT/'selections'/name;assert sha(p)==h;rows.append(load(p))
    rows.sort(key=lambda r:r['index']);assert len(rows)==400
    public={q['qid']:q for q in load(GME/'payload/questions.json')}
    baseline={r['qid']:r for r in load(BASE/'results400.json')}
    cfg=load(RUN/'protocol.json')['config']
    allocator={}
    for r in rows:
        qid=r['qid'];p=load(RUN/'plans'/f'{qid}.json')
        ip=ROOT/f"outputs/mmqa-{r['cohort']}-run-20261130/initial/{qid}.json"
        if not ip.exists():allocator[qid]=dict(initial_valid=False);continue
        a=load(ip)
        v=plan(a['state'],a['parameters'],p['timeline'],cfg,a['acquisition'],a['priorities'])
        assert v['paid_counts']==p['initial_quotas'],(qid,v['paid_counts'],p['initial_quotas'])
        allocator[qid]=dict(initial_valid=True,reason=v['reason'],reserves=v['exclusive_need_reserves'],
            paid_counts=v['paid_counts'],steps=len(v['steps']),
            open_requirements=[dict(hypothesis=h['id'],requirement=c['requirement_id'],
                status=c['status'],affinity=a['parameters']['hypotheses'][h['id']][c['requirement_id']]['source_affinity'])
                for h in a['state']['hypotheses'] for c in h['conditions'] if c['status'] in ('open','conflicted')])
    # Labels loaded only after every grid selection is sealed and verified.
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in SOURCES}
            for line in f if (q:=json.loads(line))['qid'] in public}
    results=[]
    for r in rows:
        qid=r['qid'];g=gold[qid];pool=public[qid]['candidates'];detail={}
        for mode in ('needs','query'):
            good={s:[k for k in range(2,29) if g[s]<=set(r['grid'][mode][s][str(k)]['docs'])] for s in SOURCES}
            successful=[k for k in range(2,29) if k in good['text'] and 30-k in good['image']]
            eq=15 in successful;llm=r['quotas']['llm']['text'] in successful
            for method,value in [('equal',eq),('llm',llm)]:
                assert value==baseline[qid]['metrics'][f'{method}_jump_{mode}']['complete']
            nested={s:all(set(r['grid'][mode][s][str(k)]['docs'])<=set(r['grid'][mode][s][str(k+1)]['docs']) for k in range(2,28)) for s in SOURCES}
            raw_available=all(g[s]<=set(pool[s]) for s in SOURCES)
            reason=('feasible' if successful else 'gold_outside_H800' if not raw_available else
                    'source_cannot_cover_with_28' if any(not good[s] for s in SOURCES) else 'combined_cost_exceeds_B30')
            detail[mode]=dict(equal_complete=eq,llm_complete=llm,oracle_feasible=bool(successful),successful_text_quotas=successful,
                source_successful_quotas=good,minimum_source_quota={s:min(good[s]) if good[s] else None for s in SOURCES},
                selected_sets_nested=nested,failure_reason=reason,
                llm_short_of_minimum={s:max(0,min(good[s])-r['quotas']['llm'][s]) if good[s] else None for s in SOURCES})
        results.append(dict(qid=qid,index=r['index'],question=r['question'],cohort=r['cohort'],quotas=r['quotas'],
            quota_normalized=r['quota_normalized'],support_counts={s:len(g[s]) for s in SOURCES},
            support_raw_ranks={s:[pool[s].index(d)+1 if d in pool[s] else None for d in sorted(g[s])] for s in SOURCES},
            allocator=allocator[qid],modes=detail))
    def aggregate(rs,mode):
        ds=[r['modes'][mode] for r in rs]
        return dict(n=len(rs),equal=sum(d['equal_complete'] for d in ds),llm=sum(d['llm_complete'] for d in ds),
            diagnostic_oracle=sum(d['oracle_feasible'] for d in ds),
            equal_misses_rescuable=sum(d['oracle_feasible'] and not d['equal_complete'] for d in ds),
            llm_misses_rescuable=sum(d['oracle_feasible'] and not d['llm_complete'] for d in ds),
            llm_gains=sum(d['llm_complete'] and not d['equal_complete'] for d in ds),
            llm_losses=sum(d['equal_complete'] and not d['llm_complete'] for d in ds),
            missed_by_both_but_rescuable=sum(d['oracle_feasible'] and not d['equal_complete'] and not d['llm_complete'] for d in ds),
            failures=dict(Counter(d['failure_reason'] for d in ds)),
            nonnested_source_queries=sum(not v for d in ds for v in d['selected_sets_nested'].values()),
            fixed_quota_curve={str(k):sum(k in d['successful_text_quotas'] for d in ds) for k in range(2,29)})
    subsets={'all':results,'original_total30':[r for r in results if not r['quota_normalized']],
        'non_equal_quota':[r for r in results if r['quotas']['llm']!=r['quotas']['equal']],
        'equal_quota':[r for r in results if r['quotas']['llm']==r['quotas']['equal']],
        'extreme_quota':[r for r in results if min(r['quotas']['llm'].values())==2]}
    cases={}
    for mode in ('needs','query'):
        cases[mode]={}
        for name,predicate in {
            'gains':lambda d:d['llm_complete'] and not d['equal_complete'],
            'losses':lambda d:d['equal_complete'] and not d['llm_complete'],
            'missed_opportunities':lambda d:d['oracle_feasible'] and not d['equal_complete'] and not d['llm_complete']
        }.items():cases[mode][name]=[r['index'] for r in results if predicate(r['modes'][mode])]
    valid=[r for r in results if r['allocator']['initial_valid']]
    forced=[r for r in valid if r['allocator']['reserves']==dict(text=15,image=15)]
    summary=dict(n=400,budget=30,horizon=800,new_llm_calls=0,
        subsets={name:{mode:aggregate(rs,mode) for mode in ('needs','query')} for name,rs in subsets.items()},
        allocator_audit=dict(reproduced=len(valid),missing_initial=400-len(valid),
            reasons=dict(Counter(r['allocator']['reason'] for r in valid)),
            original_15_15=sum(r['allocator']['paid_counts']==dict(text=15,image=15) for r in valid),
            both_reserves15=len(forced),
            forced_equal_rescuable_misses=sum(r['modes']['needs']['oracle_feasible'] and not r['modes']['needs']['equal_complete'] for r in forced),
            reserve_pairs=dict(Counter(str(tuple(r['allocator']['reserves'][s] for s in SOURCES)) for r in valid)),
            quota_pairs=dict(Counter(str(tuple(r['quotas']['llm'][s] for s in SOURCES)) for r in results))),
        cases=cases,qualification='Oracle allocations use labels retrospectively, are not deployable results, and do not prove LLM can predict them. Fixed quota curve is exploratory; never choose a production quota on this exposed set.',
        verification=dict(selection_lock_sha256=sha(OUT/'selection-lock.json'),existing_jump_arms_reproduced=1600,
            allocator_plans_reproduced=len(valid),selector_source_quota_runs=400*2*2*27))
    for name,data in [('results400.json',results),('summary.json',summary)]:
        (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('subsets','cases')},indent=2))
    print(json.dumps(summary['subsets']['all'],indent=2))
if __name__=='__main__':main()
