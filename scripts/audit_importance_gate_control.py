"""Post-hoc attribution control: open-source gating versus graded need shares."""
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.source_importance_probe import allocate
from evaluate_source_importance_probe import SOURCE,load,sha

BASE=ROOT/'outputs/mmqa-source-importance-probe-20261125'
SHAPE=ROOT/'outputs/mmqa-importance-response-shape-20261125'
OUT=ROOT/'outputs/mmqa-importance-gate-control-20261125'


def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    assert not OUT.exists();OUT.mkdir()
    cfg=deepcopy(load(SOURCE/'protocol.json')['config']);cfg['exposure_exponent']=1.0
    originals=load(BASE/'plans.json');pins=[Path(__file__),BASE/'plans.json',SHAPE/'results.json',
        ROOT/'activeprobe/source_importance_probe.py',SOURCE/'protocol.json']
    plans=[]
    for q in originals:
        ap=SOURCE/'initial'/f"{q['qid']}.json";tp=SOURCE/'timelines'/f"{q['qid']}.json"
        pins.extend([ap,tp]);a=load(ap);timeline=load(tp)
        # With two sources, this erases all graded differences when both have
        # open demand; no outcome-derived cutoffs or fitted coefficients.
        gate={s:float(w>0) for s,w in q['importance']['weights'].items()}
        plans.append(dict(index=q['index'],qid=q['qid'],gate=gate,
            both_sources_open=all(gate.values()),
            neutral_fallback=q['importance']['neutral_fallback'],
            arms={name:allocate(a['state'],timeline,cfg,gate,ordinary)
                  for name,ordinary in [('gate_only',False),('ordinary_plus_gate',True)]}))
    write('protocol.json',dict(posthoc_attribution_control=True,new_llm_calls=0,
        intervention='Replace positive need-share weights by1; leave exact zeros0. Same proportional-response head, fixed filters, all61 initial states and B30.',
        zero_meaning='No open explicit requirement assigned positive affinity to this source in the frozen LLM state. This is not gold proof of sufficiency.',
        caution='Added after seeing previous ablation. Isolates gating from graded demand counts; not held-out confirmation or an activated replacement method.',
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in pins}))
    write('plans.json',plans);write('inference-lock.json',dict(plans_sha256=sha(OUT/'plans.json')))
    labels={r['qid']:r for r in load(ROOT/'outputs/mmqa-wide64-allocation-gap-20261125/per-question.json')}
    comparison={r['qid']:r for r in load(SHAPE/'results.json')};results=[]
    for q in plans:
        label=labels[q['qid']];needs=label['minimum_paid'];timeline=load(SOURCE/'timelines'/f"{q['qid']}.json")
        byid={r['id']:r for rows in timeline.values() for r in rows}
        methods=deepcopy(comparison[q['qid']]['arms'])
        for name,p in q['arms'].items():
            assert sum(p['paid_counts'].values())==30
            covered=all(needs[s] is not None and p['paid_counts'][s]>=needs[s] for s in needs)
            actual=all(all(any(byid[e]['doc_id']==x['doc_id'] for e in p['selected_evidence_ids'][s])
                           for x in supports) for s,supports in label['supports'].items())
            assert covered==actual
            methods[name]=dict(covered=covered,paid=p['paid_counts'])
        stratum='neutral_no_open_need' if q['neutral_fallback'] else 'both_sources_open' if q['both_sources_open'] else 'one_source_open'
        results.append(dict(index=q['index'],qid=q['qid'],stratum=stratum,arms=methods))
    names=list(results[0]['arms'])
    strata={s:dict(n=sum(r['stratum']==s for r in results),
        covered={m:sum(r['stratum']==s and r['arms'][m]['covered'] for r in results) for m in names})
        for s in sorted({r['stratum'] for r in results})}
    def cmp(a,b):return dict(gains=[r['index'] for r in results if r['arms'][a]['covered'] and not r['arms'][b]['covered']],
                            losses=[r['index'] for r in results if not r['arms'][a]['covered'] and r['arms'][b]['covered']])
    summary=dict(valid61={m:sum(r['arms'][m]['covered'] for r in results) for m in names},
        all64_with_same_initial_failure_fallback={m:1+sum(r['arms'][m]['covered'] for r in results) for m in names},
        strata=strata,gate_vs_balanced=cmp('gate_only','balanced'),
        graded_vs_gate=cmp('need_share_only','gate_only'),
        combined_graded_vs_combined_gate=cmp('ordinary_plus_need_share','ordinary_plus_gate'),
        new_llm_calls=0,answer_accuracy_measured=False,
        conclusion='Any gains shared by gating and graded need shares are not evidence that relative source importance is predicted correctly. Existing signals mainly test which sources still have missing needs. Do not equate need count with required retrieval depth.')
    write('results.json',results);write('summary.json',summary)
    assert all(sha(ROOT/p)==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    write('verification.json',dict(input_hashes_unchanged=True,independent_support_checks=122,all_passed=True,paid_per_arm=1830))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
