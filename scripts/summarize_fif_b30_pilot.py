"""Seal completed FiF-B30 runs before computing annotated evidence coverage."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fif_b30_adapter import ROOT,OUT,OLD,load
from mmqa_gpt_native_transport import sha,write


def main():
    protocol=load(OUT/'protocol.json')
    for p,h in protocol['hashes'].items():assert sha(ROOT/p)==h,p
    terminals=sorted((OUT/'terminal').glob('*.json'))
    runs=[load(p) for p in terminals]
    assert len(runs)==2 and [r['qid'] for r in runs]==protocol['qids']
    assert all(r['status']=='complete' and r['paid']<=30 for r in runs)
    calls=sorted((OUT/'calls').glob('*/validated.json'))
    assert not list((OUT/'calls').glob('*/failed.json'))
    for r in runs:
        paid=[]
        for p in sorted((OUT/'ledger'/r['qid']).glob('*.json')):
            d=load(p)
            assert not set(d['new'])&set(paid)
            assert set(d['repeated'])<=set(paid)
            paid+=d['new']
            assert len(paid)==d['cumulative']<=30
            assert set(d['shown'])<=set(paid)
        assert paid==r['acquired']
        native=load(OUT/'native/details'/f"{r['index']}.json")
        selected={('text:' if cid.startswith('text_') else 'image:')+cid.split('_',1)[1] for (fn,cid),score in native['retrieved_nids']}
        assert selected<=set(paid),'Final context contains an unread record'
    lock=dict(protocol_sha256=sha(OUT/'protocol.json'),
        terminal_hashes={p.name:sha(p) for p in terminals},
        native_hashes={str(p.relative_to(OUT)):sha(p) for p in (OUT/'native').rglob('*') if p.is_file()},
        call_hashes={str(p.relative_to(OUT)):sha(p) for p in calls},
        ledger_hashes={str(p.relative_to(OUT)):sha(p) for p in (OUT/'ledger').glob('*/*.json')})
    if (OUT/'selection-lock.json').exists():assert load(OUT/'selection-lock.json')==lock
    else:write(OUT/'selection-lock.json',lock)
    # Labels become visible only after both runs are sealed.
    priors={r['qid']:r for r in load(ROOT/'outputs/ease-independent100-evaluation-20261206/results100.json')}
    initial={r['qid']:r for r in load(OLD/'initial-diagnostic-summary.json')['rows']}
    totals=Counter();rows=[]
    for r in runs:
        old=priors[r['qid']]
        gold={s+':'+i for s,ids in old['support_ids'].items() for i in ids}
        paid=set(r['acquired']);native=load(OUT/'native/details'/f"{r['index']}.json")
        final={('text:' if cid.startswith('text_') else 'image:')+cid.split('_',1)[1] for (fn,cid),score in native['retrieved_nids']}
        usage=Counter()
        question_calls=[p for p in calls if p.parent.name.startswith(f"P{r['index']:03}-")]
        assert len(question_calls)==r['new_calls']
        for p in question_calls:usage.update(load(p)['usage'])
        planner=load(OLD/'calls'/f"P{r['index']:03}-plan"/'validated.json')
        usage.update(planner['usage'])
        totals.update(usage)
        ledger=[load(p) for p in sorted((OUT/'ledger'/r['qid']).glob('*.json'))]
        rows.append(dict(index=r['index'],qid=r['qid'],paid=r['paid'],
            source_counts={s:sum(k.startswith(s+':') for k in paid) for s in ['text','image']},
            gold_count=len(gold),acquired_gold_count=len(gold&paid),complete_coverage=gold<=paid,
            final_retained=len(final),final_complete_coverage=gold<=final,
            new_calls=r['new_calls'],cached_planner_calls=1,usage_including_cached_planner=dict(usage),
            acquisition_steps=[len(e['new']) for e in ledger if e['new']],
            repeat_record_exposures=sum(len(e['repeated']) for e in ledger),
            native_tasks=native['retrieval_tasks'],
            original_initial30_complete=initial[r['qid']]['complete_coverage'],
            ease_complete=old['outcomes']['E_ease'],gme_raw_complete=old['outcomes']['GME_raw_top30']))
    summary=dict(status='complete',experiment='FiF-B30 author-code adaptation; two exposed engineering-pilot questions',
        questions=2,budget=30,initial_batch=10,new_llm_calls=len(calls),reused_planner_calls=2,
        acquisition_complete=sum(r['complete_coverage'] for r in rows),
        final_retained_complete=sum(r['final_complete_coverage'] for r in rows),
        prior_initial30_complete=sum(r['original_initial30_complete'] for r in rows),
        ease_complete=sum(r['ease_complete'] for r in rows),gme_raw_complete=sum(r['gme_raw_complete'] for r in rows),
        usage_including_cached_planner=dict(totals),rows=rows,
        scope='Complete adaptive controller loop with B30 acquisition gate, final reranker included; no final QA generation.',
        limitations=['Metadata graph has no external hyperlinks or subcomponents; not native FiF benchmark.',
            'GME and GPT replace native paper backends; first two outcomes were already exposed.',
            'Two examples cannot establish baseline superiority or general effectiveness.'])
    write(OUT/'summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
