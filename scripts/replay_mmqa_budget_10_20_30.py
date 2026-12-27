"""Post-hoc, label-independent truncation of frozen B30 selection policies.

No inference/transport modules are imported. Native observations are irrevocable.
The continuation has per-source order only; define a proportional, nested merge
before evaluation, rather than inventing a historical global acquisition order.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/mmqa-validation100-run-20261127'
GME = ROOT / 'outputs/mmqa-validation100-gme-20261127'
OUT = ROOT / 'outputs/mmqa-budget-replay-20261129'
SOURCES = ('text', 'image')
BUDGETS = (10, 20, 30)
METHODS = ('equal_fixed_prefix', 'llm_initial_fixed_prefix', 'joint_dynamic', 'gme_raw_fixed_top30')
LABELS = ('Equal quotas', 'Initial-LLM replay', 'EASE replay', 'GME Top-B (raw)')


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, indent=2) + '\n')


def proportional_prefix(full, anchors, budget):
    """Preserve anchors, source-local order, and B30 endpoint; nested across B.

    At continuation step j, choose the source with maximum deficit from its
    target share: (j+1)*remaining_quota[s] - assigned[s]*total_remaining.
    Source-order ties go to text. No labels or candidate utility outcomes enter.
    """
    chosen = {s:list(anchors[s]) for s in SOURCES}
    assert sum(map(len, chosen.values())) <= budget
    tails = {}
    for s in SOURCES:
        assert full[s][:len(chosen[s])] == chosen[s]
        tails[s] = full[s][len(chosen[s]):]
    weights = {s:len(tails[s]) for s in SOURCES}
    total = sum(weights.values())
    taken = {s:0 for s in SOURCES}
    steps = min(budget-sum(map(len, chosen.values())), total)
    for j in range(steps):
        available = [s for s in SOURCES if taken[s] < weights[s]]
        source = max(available, key=lambda s:((j+1)*weights[s]-taken[s]*total, -SOURCES.index(s)))
        chosen[source].append(tails[source][taken[source]])
        taken[source] += 1
    return chosen


def credited_docs(timeline, selected, raw=False):
    result = {}
    for s in SOURCES:
        ids = set(selected[s])
        rows = timeline[s]
        if not raw:
            assert all(r['action']=='read' for r in rows if r['id'] in ids)
            ids |= {r['id'] for r in rows if r['action']=='exact_alias' and r['representative'] in ids}
        else:
            # Same exact-payload equivalence as the original raw GME evaluator.
            for r in rows:
                if r['action']=='exact_alias' and ({r['id'],r['representative']}&ids):
                    ids |= {r['id'],r['representative']}
            for r in rows:
                if r['action']=='exact_alias' and r['representative'] in ids:
                    ids.add(r['id'])
        result[s] = sorted({r['doc_id'] for r in rows if r['id'] in ids})
    return result


def main():
    OUT.mkdir(exist_ok=True)
    proto = load(RUN/'protocol.json')
    hashes = {}
    def checked(p, expected=None):
        digest=sha(p)
        if expected is not None: assert digest==expected,str(p)
        hashes[str(p.relative_to(ROOT))]=digest
        return load(p)
    sel_lock = checked(RUN/'all-selection-lock.json')
    terminal_lock = checked(RUN/'ours-selection-lock.json')
    gme_lock = checked(GME/'remote-results/encoder-summary.json')['terminal_hashes']
    checked(RUN/'protocol.json')
    policy = dict(status='post-hoc cached-policy replay, not new budget-conditioned LLM inference',
        questions=100,budgets=list(BUDGETS),candidate_horizon=36,feedback_checkpoint=8,
        methods=dict(zip(METHODS,LABELS)),incremental_llm_calls=0,incremental_llm_tokens=0,
        merge='Preserve anchors and within-source order. Greedy largest proportional deficit; text breaks exact ties. Cached B30 residual counts define shares. No new candidates or reassignment beyond cached B30 selections.',
        equal='First B/2 eligible records per source; retain original pool and exact aliases.',
        initial='Preserve the first two records per source; proportionally truncate cached B30 residual source quotas.',
        ease='Preserve original checkpoint, cached stop, and all acquired records. Proportionally truncate cached B30 continuation; plans shorter than B remain short.',
        gme='Sort cached raw-pool cosine scores by descending score then ID, select top B. No LLM filters or generation.',
        selection_budget='Selected records, not token-equivalent or equal controller information/cost.',
        historical_cost='Original B30 controller usage is unchanged by replay; zero incremental calls does not imply zero policy-generation cost.',
        limitation='Post-hoc analysis of already evaluated questions. B10 leaves only two continuation slots after the unchanged eight-record checkpoint. Not a prospective B10/B20 policy.',
        script_sha256=sha(Path(__file__)))
    write(OUT/'protocol.json',policy)
    selections=[]
    for q in proto['questions']:
        qid=q['qid']; filename=qid+'.json'
        archived=checked(RUN/'all-selections'/filename,sel_lock[filename])
        terminal=checked(RUN/'terminal'/filename,terminal_lock['terminal/'+filename])
        comp=checked(RUN/'comparator-plans'/filename,terminal_lock['comparator-plans/'+filename])
        timeline=comp['timeline']
        scored=checked(GME/'remote-results/terminal'/f"P{q['index']:03}.json",gme_lock[f"P{q['index']:03}.json"])
        assert scored['qid']==qid and terminal['failure'] is None
        assert all(math.isfinite(r['score']) for r in scored['scores'])
        ordered=sorted(scored['scores'],key=lambda r:(-r['score'],r['id']))
        initial={s:archived['methods']['llm_initial_fixed_prefix']['details'][s]['read_ids'] for s in SOURCES}
        joint={s:archived['methods']['joint_dynamic']['details'][s]['read_ids'] for s in SOURCES}
        anchors={s:initial[s][:2] for s in SOURCES}
        cp=terminal['checkpoint_paid']
        assert cp is not None and sum(map(len,cp.values()))<=8
        per_budget={}
        for budget in BUDGETS:
            plans={
                'equal_fixed_prefix':{s:[r['id'] for r in timeline[s] if r['action']=='read'][:budget//2] for s in SOURCES},
                'llm_initial_fixed_prefix':proportional_prefix(initial,anchors,budget),
                'joint_dynamic':proportional_prefix(joint,cp,budget),
                'gme_raw_fixed_top30':{s:[r['id'] for r in ordered[:budget] if r['library']==s] for s in SOURCES}}
            packed={}
            for name, selected in plans.items():
                assert sum(map(len,selected.values()))<=budget
                assert all(len(ids)==len(set(ids)) for ids in selected.values())
                if name in METHODS[:3]:
                    assert all(set(anchors[s])<=set(selected[s]) for s in SOURCES)
                if name=='joint_dynamic':
                    assert all(set(cp[s])<=set(selected[s]) for s in SOURCES)
                docs=credited_docs(timeline,selected,raw=name.startswith('gme_raw_'))
                if budget==30:
                    old=archived['methods'][name]
                    assert all(selected[s]==old['details'][s]['read_ids'] for s in SOURCES),(qid,name,'B30 IDs')
                    assert all(set(docs[s])==set(old['selected_doc_ids'][s]) for s in SOURCES),(qid,name,'B30 aliases')
                packed[name]=dict(selected_ids=selected,selected_doc_ids=docs,selected_count=sum(map(len,selected.values())))
            per_budget[str(budget)]=packed
        for low,high in zip(BUDGETS,BUDGETS[1:]):
            for name in METHODS:
                for s in SOURCES:assert set(per_budget[str(low)][name]['selected_ids'][s])<=set(per_budget[str(high)][name]['selected_ids'][s])
        selections.append(dict(qid=qid,index=q['index'],checkpoint=cp,budgets=per_budget))
    assert len(selections)==100
    write(OUT/'selections.json',selections)
    write(OUT/'selection-lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),selections_sha256=sha(OUT/'selections.json'),source_hashes=hashes))
    # Selection is complete; only the evaluator below accesses official labels.
    ids={r['qid'] for r in selections}
    gold_path=ROOT/'data/mmqa/MMQA_train.jsonl.gz'
    with gzip.open(gold_path,'rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    assert set(gold)==ids
    archived_metrics={r['qid']:r for r in checked(RUN/'results100.json')}
    results=[]
    for row in selections:
        support={s:{d['doc_id'] for d in gold[row['qid']] if d['doc_part']==s} for s in SOURCES}
        assert all(support.values())
        for budget in BUDGETS:
            for name,sel in row['budgets'][str(budget)].items():
                docs={s:set(sel['selected_doc_ids'][s]) for s in SOURCES}
                covered=all(support[s]<=docs[s] for s in SOURCES)
                recall=sum(len(support[s]&docs[s]) for s in SOURCES)/sum(map(len,support.values()))
                record=dict(qid=row['qid'],index=row['index'],budget=budget,method=name,covered=covered,recall=recall,
                    selected_count=sel['selected_count'],source_counts={s:len(sel['selected_ids'][s]) for s in SOURCES})
                if budget==30:
                    old=archived_metrics[row['qid']]['details'][name]
                    assert covered==old['covered'] and abs(recall-old['recall'])<1e-12 and sel['selected_count']==old['selected_count']
                results.append(record)
    write(OUT/'results.json',results)
    stats=[]
    for budget in BUDGETS:
        for name,label in zip(METHODS,LABELS):
            rows=[r for r in results if r['budget']==budget and r['method']==name]
            n=len(rows);assert n==100
            stats.append(dict(budget=budget,method=name,label=label,questions=n,covered=sum(r['covered'] for r in rows),
                coverage_percent=100*sum(r['covered'] for r in rows)/n,
                macro_recall_percent=100*sum(r['recall'] for r in rows)/n,
                mean_selected=sum(r['selected_count'] for r in rows)/n))
    for name in METHODS:
        values=[s['coverage_percent'] for s in stats if s['method']==name];assert values==sorted(values)
    historical=checked(RUN/'summary.json')
    summary=dict(questions=100,budgets=list(BUDGETS),stats=stats,incremental_llm_calls=0,incremental_llm_tokens=0,
        historical_valid_controller_calls=historical['valid_model_calls'],historical_controller_usage=historical['usage'],
        b30_exact_per_question_reproduction=True,all_checkpoint_evidence_retained=True,nested_selections=True,
        official_labels_sha256=sha(gold_path),selection_lock_sha256=sha(OUT/'selection-lock.json'),
        source_hashes=hashes,qualification=policy['limitation'])
    write(OUT/'summary.json',summary)
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
    for r in stats:print(f"B{r['budget']:2} {r['label']:20} coverage={r['covered']:2}/100 recall={r['macro_recall_percent']:.2f}% selected={r['mean_selected']:.2f}")
    render(stats)


def render(stats):
    import sys
    sys.path.insert(0, str(ROOT / 'paper/sigir'))
    from render_budget_replay import render as plot
    plot(stats, OUT)


if __name__=='__main__':main()
