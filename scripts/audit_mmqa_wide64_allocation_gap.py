"""Read-only allocation audit on the same executed64/filter/B30 conditions."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/mmqa-wide64-dynamic-20261124'
POOL=ROOT/'outputs/mmqa-wide64-pool-20261124'
OUT=ROOT/'outputs/mmqa-wide64-allocation-gap-20261125'


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    assert not OUT.exists();OUT.mkdir()
    protocol=load(SOURCE/'protocol.json');qs=protocol['questions'];ids={q['qid'] for q in qs}
    for name,digest in load(SOURCE/'inference-lock.json').items():assert sha(SOURCE/name)==digest
    rankings=load(POOL/'rankings.json')
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    rows=[];pins=[SOURCE/'inference-lock.json',SOURCE/'protocol.json',POOL/'rankings.json']
    for q in qs:
        terminal=load(SOURCE/'terminal'/(q['qid']+'.json'))
        tf=SOURCE/'timelines'/(q['qid']+'.json')
        valid_initial=tf.exists()
        if valid_initial:timeline=load(tf);pins.append(tf)
        else:
            timeline={s:[dict(doc_id=d,rank=i,action='read') for i,d in enumerate(
                rankings[q['qid']]['image_clip' if s=='image' else s][:36],1)] for s in ('text','image')}
        required={};source_details={};obstacles=[]
        for s,queue in timeline.items():
            support={e['doc_id'] for e in gold[q['qid']] if e['doc_part']==s}
            order=rankings[q['qid']]['image_clip' if s=='image' else s]
            positions={did:i for i,did in enumerate(order,1)}
            lookup={r['doc_id']:r for r in queue};details=[]
            for did in sorted(support):
                r=lookup.get(did);rank=positions.get(did)
                action=r['action'] if r else 'outside_horizon'
                # There are no gold exact-alias records in this frozen batch;
                # don't assume free trailing metadata can be reached at cap.
                assert action!='exact_alias'
                cost=sum(x['action']=='read' for x in queue[:r['rank']]) if r and action=='read' else None
                details.append(dict(doc_id=did,rank=rank,action=action,paid_to_reach=cost))
                if cost is None:obstacles.append(dict(source=s,rank=rank,reason=action))
            costs=[x['paid_to_reach'] for x in details]
            required[s]=None if None in costs else max([2]+costs)
            source_details[s]=details
        minimum=None if None in required.values() else sum(required.values())
        oracle=minimum is not None and minimum<=30
        methods={}
        for method,selection in terminal['methods'].items():
            covered=all({e['doc_id'] for e in gold[q['qid']] if e['doc_part']==s}<=set(selection['selected_doc_ids'][s]) for s in timeline)
            methods[method]=dict(covered=covered,paid=selection['paid_counts'],scan=selection['scan_depths'])
            assert not covered or oracle
        checkpoints=[]
        for n in (1,2):
            job=f"W{q['index']:02d}F{n}";inputfile=SOURCE/'inputs'/job/'input.json';cp=SOURCE/'checkpoints'/(job+'.json')
            if not inputfile.exists():continue
            d=load(inputfile);paid=d['observed_paid_counts']
            floor=None if minimum is None else sum(max(paid[s],required[s]) for s in required)
            entry=dict(job=job,already_paid=paid,best_possible_final_cost=floor,
                still_feasible=floor is not None and floor<=30,accepted=cp.exists())
            if cp.exists():
                a=load(cp);entry.update(planned=a['plan']['paid_counts'],stop_reason=a['plan']['reason'])
            checkpoints.append(entry)
        if methods['dynamic']['covered']:category='covered'
        elif not valid_initial:category='initial_contract_failure'
        elif obstacles:category='unreachable_under_frozen_queue_filter'
        elif minimum>30:category='total_budget_insufficient'
        elif terminal['failure']:category='recoverable_but_feedback_failed'
        else:category='recoverable_allocation_or_stop_miss'
        rows.append(dict(**q,valid_initial=valid_initial,methods=methods,minimum_paid=required,
            ideal_minimum_total=minimum,oracle_covered=oracle,supports=source_details,
            obstacles=obstacles,checkpoints=checkpoints,failure=terminal['failure'],category=category))
    summaries={}
    for name,subset in [('all64_with_declared_fallbacks',rows),('valid_initial61',[r for r in rows if r['valid_initial']]),
                        ('no_contract_failure58',[r for r in rows if r['failure'] is None])]:
        summaries[name]=dict(n=len(subset),coverage={m:sum(r['methods'][m]['covered'] for r in subset) for m in ('uniform','static','dynamic')},
            oracle_coverage=sum(r['oracle_covered'] for r in subset),categories=dict(Counter(r['category'] for r in subset)),
            recoverable_dynamic_misses=[r['index'] for r in subset if r['oracle_covered'] and not r['methods']['dynamic']['covered']],
            opportunities_beyond_static=[r['index'] for r in subset if r['oracle_covered'] and not r['methods']['static']['covered']])
    write('protocol.json',dict(new_llm_calls=0,budget=30,horizon=36,posthoc_diagnostic=True,
        inputs={str(p):sha(p) for p in pins},
        scope='Same executed64, same rankings and fixed per-question filters. Three failed initials have no learned filters; report them as their declared raw-prefix fallback and separately report valid61/clean58. Gold used only for diagnostic lower bounds, never fed to an allocator.',
        oracle='Minimum paid source prefixes containing all retained annotated supports with first2 each charged; discarded or beyond-horizon supports cannot be restored by allocation. Checkpoint floor also includes irrevocably consumed reads.',
        answer_accuracy_measured=False))
    write('per-question.json',rows);write('summary.json',summaries)
    print(json.dumps(summaries,ensure_ascii=False,indent=2))
    for r in rows:
        if r['oracle_covered'] and not r['methods']['dynamic']['covered']:
            print(json.dumps({k:r[k] for k in ('index','question','minimum_paid','methods','category','checkpoints')},ensure_ascii=False))


if __name__=='__main__':main()
