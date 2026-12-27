"""B30/B40 offline allocation replay with cached initial LLM semantics, H200."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.need_conditioned_online import plan
from activeprobe.metadata_jump_probe import select
from activeprobe.aggregate_once import pack
from activeprobe.conditional_acquisition import state_hash

SOURCE=ROOT/'outputs/mmqa-common400-deeper-initial-20261202'
OUT=ROOT/'outputs/mmqa-common400-h200-b40-20261202'
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'selection-lock.json').exists()
    (OUT/'selections').mkdir(exist_ok=True)
    protocol=load(SOURCE/'protocol.json')
    cfg=dict(protocol['config'],metadata_horizon=200)
    pins=[Path(__file__),SOURCE/'protocol.json',SOURCE/'selection-lock.json',SOURCE/'summary.json']
    pins+=list((ROOT/'activeprobe').glob('*.py'))
    source_lock=load(SOURCE/'selection-lock.json')
    quota_changes=0;exact_replays=0
    for filename,digest in source_lock.items():
        p=SOURCE/'selections'/filename;assert sha(p)==digest;pins.append(p)
        old=load(p);run=ROOT/f"outputs/mmqa-{old['stem']}-run-20261130"
        timeline=old['timeline'];results={}
        a=None
        if not old['initial_failure']:
            ap=run/'initial'/filename;ip=run/'initial-plans'/filename
            a=load(ap);frozen=load(ip);pins.extend([ap,ip])
            original=plan(a['state'],a['parameters'],{s:rs[:36] for s,rs in timeline.items()},protocol['config'],a['acquisition'],a['priorities'])
            assert original==frozen,(filename,'H36 allocation mismatch')
            exact_replays+=1
        for b in (30,40):
            if a is None:
                quotas=dict(text=b//2,image=b//2);reason='shared_initial_failure_equal_fallback'
            else:
                state=deepcopy(a['state']);state['total_candidate_budget']=b
                assert a['acquisition'] is None
                assert {k:v for k,v in state.items() if k!='total_candidate_budget'}=={k:v for k,v in a['state'].items() if k!='total_candidate_budget'}
                priorities=deepcopy(a['priorities'])
                if priorities is not None:
                    assert priorities['checkpoint_hash']==state_hash(a['state'],a['parameters'])
                    priorities['checkpoint_hash']=state_hash(state,a['parameters'])
                    priorities['provenance']='offline_budget_replay_original_semantic_priorities_unchanged'
                allocation=plan(state,a['parameters'],timeline,cfg,None,priorities)
                quotas=allocation['paid_counts'];reason=allocation['reason']
            eligible={s:[r['id'] for r in rs if r['action']=='read'] for s,rs in timeline.items()}
            if a is None:jump=pack(timeline,{s:ids[:quotas[s]] for s,ids in eligible.items()})
            else:
                chosen=select(timeline,quotas,cfg)
                jump=pack(timeline,{s:r['read_ids'] for s,r in chosen.items()})
            methods=dict(initial_jump=jump,
                initial_filtered_prefix=pack(timeline,{s:ids[:quotas[s]] for s,ids in eligible.items()}),
                equal_filtered_prefix=pack(timeline,{s:ids[:b//2] for s,ids in eligible.items()}))
            for m in methods.values():
                assert sum(m['paid_counts'].values())<=b
                for s,d in m['details'].items():
                    assert len(d['read_ids'])==len(set(d['read_ids']))==m['paid_counts'][s]
                    assert set(r['id'] for r in timeline[s][:2])<=set(d['read_ids'])
            results[str(b)]=dict(quotas=quotas,reason=reason,methods=methods)
        quota_changes+=results['30']['quotas']!=old['quotas']
        write(OUT/'selections'/filename,dict(qid=old['qid'],cohort=old['cohort'],index=old['index'],
            previous_b30_quotas=old['quotas'],budgets=results))
    assert len(source_lock)==400 and exact_replays==394
    write(OUT/'selection-lock.json',{p.name:sha(p) for p in sorted((OUT/'selections').glob('*.json'))})
    write(OUT/'protocol.json',dict(budgets=[30,40],horizon=200,llm_calls=0,
        input_hashes={str(p):sha(p) for p in pins},
        h36_original_allocator_exact_replays=exact_replays,
        b30_quota_changes_from_planning_at_h200=quota_changes,
        description='Rerun unchanged local allocator and selector using cached initial requirements, affinities, bindings and priorities; budget changes30->40. Same H200 timelines/filters. Two initial records/source irrevocable. No historical feedback reused.',
        qualifications=['Cached LLM judgments were not elicited under B40; this is an offline local-policy budget sensitivity experiment.',
            'Priority annotation hash is validated against the original state then rebound to a copy differing ONLY in total_candidate_budget; semantic values are unchanged and replay provenance is explicit.',
            'Initial failure fallback changes15+15 to20+20 under B40; original sufficient-state stops retained.',
            'B30 is recomputed with H200 allocator to detect any confound with prior H36-derived quotas.',
            'All400 selections sealed before support annotations accessed; questions previously evaluated.',
            'No final reader or new dynamic feedback. Selected plans and evidence coverage, not answer accuracy.']))
    evaluate()


def evaluate():
    lock=load(OUT/'selection-lock.json');rows=[]
    assert len(lock)==400
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ('text','image')}
              for line in f if (q:=json.loads(line))['qid']+'.json' in lock}
    prior={r['qid']:r for r in load(SOURCE/'results400.json')}
    for filename,h in lock.items():
        assert sha(OUT/'selections'/filename)==h
        r=load(OUT/'selections'/filename);g=gold[r['qid']];budgets={}
        for b,result in r['budgets'].items():
            ms={}
            for method,m in result['methods'].items():
                hit=sum(len(g[s]&set(m['selected_doc_ids'][s])) for s in g)
                ms[method]=dict(complete=all(g[s]<=set(m['selected_doc_ids'][s]) for s in g),
                    recall=hit/sum(map(len,g.values())),selected=sum(m['paid_counts'].values()))
            budgets[b]=ms
        rows.append(dict(qid=r['qid'],cohort=r['cohort'],budgets=budgets,
            previous_h200_b30_complete=prior[r['qid']]['horizons']['200']['methods']['initial_jump']['complete']))
    def aggregate(rs):
        stats={}
        for b in ('30','40'):
            stats[b]={}
            for m in ('initial_jump','initial_filtered_prefix','equal_filtered_prefix'):
                ds=[r['budgets'][b][m] for r in rs]
                stats[b][m]=dict(complete=sum(d['complete'] for d in ds),
                    coverage_percent=100*sum(d['complete'] for d in ds)/len(rs),
                    mean_selected=sum(d['selected'] for d in ds)/len(rs),
                    macro_recall_percent=100*sum(d['recall'] for d in ds)/len(rs))
        pairs={m:dict(wins=sum(r['budgets']['40'][m]['complete'] and not r['budgets']['30'][m]['complete'] for r in rs),
                     losses=sum(not r['budgets']['40'][m]['complete'] and r['budgets']['30'][m]['complete'] for r in rs))
               for m in stats['30']}
        return dict(questions=len(rs),stats=stats,b40_vs_b30=pairs)
    summary=dict(overall=aggregate(rows),cohorts={c:aggregate([r for r in rows if r['cohort']==c]) for c in ('original100_reconciled','fresh300')},
        previous_h200_b30_complete=sum(r['previous_h200_b30_complete'] for r in rows),
        b30_replan_outcome_changes=sum(r['previous_h200_b30_complete']!=r['budgets']['30']['initial_jump']['complete'] for r in rows),
        llm_calls=0,answer_accuracy_measured=False)
    write(OUT/'results400.json',rows);write(OUT/'summary.json',summary)
    lines=['H200 B30/B40: offline cached-initial-semantics replay; 400 questions.',
        'B counts selected records across both sources, including initial2+2. No new LLM calls.',
        'All selectors/thresholds/semantic parameters unchanged. Local allocator rerun at each budget.',
        'Method | B30 coverage | B40 coverage | mean records B30/B40 | paired wins/losses']
    for m in summary['overall']['stats']['30']:
        a=summary['overall']['stats']['30'][m];b=summary['overall']['stats']['40'][m];pair=summary['overall']['b40_vs_b30'][m]
        lines.append(f"{m} | {a['complete']}/400 ({a['coverage_percent']:.2f}%) | {b['complete']}/400 ({b['coverage_percent']:.2f}%) | {a['mean_selected']:.4f}/{b['mean_selected']:.4f} | {pair['wins']}/{pair['losses']}")
    lines+=['','B30 replan outcome changes versus previous179: '+str(summary['b30_replan_outcome_changes']),
        'This does not test freshly elicited B40 LLM decisions, changed feedback, answer accuracy, or final-reader token cost.']
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    print((OUT/'report.txt').read_text())


if __name__=='__main__':main()
