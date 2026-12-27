"""Post-hoc, analytically motivated response-shape sensitivity; no fitting.

For row-independent proxy and score w/(1+n)^a, equal marginal scores imply
(1+n_s)/(1+n_t)=(w_s/w_t)^(1/a). a=.5 squares importance ratios; a=1 is the
marginal of weighted log utility and preserves proportional weight response.
This is a sensitivity audit on exposed data, not a new held-out success claim.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.source_importance_probe import allocate
from evaluate_source_importance_probe import ARMS, SOURCE, load, sha

BASE=ROOT/'outputs/mmqa-source-importance-probe-20261125'
OUT=ROOT/'outputs/mmqa-importance-response-shape-20261125'


def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    assert not OUT.exists();OUT.mkdir()
    cfg=deepcopy(load(SOURCE/'protocol.json')['config']);cfg['exposure_exponent']=1.0
    original=load(BASE/'plans.json');pins=[Path(__file__),ROOT/'activeprobe/source_importance_probe.py',BASE/'plans.json',
        BASE/'summary.json',SOURCE/'protocol.json',ROOT/'scripts/evaluate_source_importance_probe.py']
    plans=[]
    for q in original:
        statepath=SOURCE/'initial'/f"{q['qid']}.json";tpath=SOURCE/'timelines'/f"{q['qid']}.json"
        pins.extend([statepath,tpath]);state=load(statepath)['state'];timeline=load(tpath)
        arms={name:allocate(state,timeline,cfg,q['importance']['weights'] if use else dict.fromkeys(timeline,1.0),ordinary)
              for name,(ordinary,use) in ARMS.items()}
        assert all(sum(p['paid_counts'].values())==30 for p in arms.values())
        plans.append(dict(index=q['index'],qid=q['qid'],arms=arms))
    write('protocol.json',dict(posthoc_development_sensitivity=True,new_llm_calls=0,
        change='Exposure exponent .5 to1, same61 states/weights/cues/filter/B30. Analytic proportional-response control; no search over exponents.',
        mathematical_reason='For frozen row-independent proxy, marginal w/(1+n)^a implies allocation odds proportional to weight odds^(1/a). a=1 corresponds to weighted log utility; ordinary varying cues do not share this exact proportional interpretation.',
        baseline= str(BASE.relative_to(ROOT)),config=cfg,input_hashes={str(p.relative_to(ROOT)):sha(p) for p in pins},
        caution='Motivated after observing the first ablation. Do not select a winner and call it confirmatory validation. This objective is not calibrated joint evidence sufficiency.'))
    write('plans.json',plans);write('inference-lock.json',dict(plans_sha256=sha(OUT/'plans.json')))
    labels={r['qid']:r for r in load(ROOT/'outputs/mmqa-wide64-allocation-gap-20261125/per-question.json')}
    results=[]
    for q in plans:
        label=labels[q['qid']];needs=label['minimum_paid'];timeline=load(SOURCE/'timelines'/f"{q['qid']}.json")
        methods={}
        for name,p in q['arms'].items():
            covered=all(needs[s] is not None and p['paid_counts'][s]>=needs[s] for s in needs)
            # Independent support-identity check, not just minimum-depth algebra.
            byid={r['id']:r for rows in timeline.values() for r in rows}
            identity=all(all(any(byid[e]['doc_id']==support['doc_id'] for e in p['selected_evidence_ids'][s])
                             for support in supports) for s,supports in label['supports'].items())
            assert covered==identity
            methods[name]=dict(covered=covered,paid=p['paid_counts'])
        results.append(dict(index=q['index'],qid=q['qid'],arms=methods))
    baseline=load(BASE/'results.json');before={r['qid']:r for r in baseline}
    def pairs(a,b):
        return dict(gains=[r['index'] for r in results if r['arms'][a]['covered'] and not r['arms'][b]['covered']],
            losses=[r['index'] for r in results if not r['arms'][a]['covered'] and r['arms'][b]['covered']])
    summary=dict(valid61={name:sum(r['arms'][name]['covered'] for r in results) for name in ARMS},
        all64_with_same_3_initial_failure_fallback={name:1+sum(r['arms'][name]['covered'] for r in results) for name in ARMS},
        original_exponent_half_all64=load(BASE/'summary.json')['covered_all64_with_common_raw_uniform_fallback'],
        combined_vs_ordinary=pairs('ordinary_plus_need_share','ordinary_cues'),
        need_only_vs_balanced=pairs('need_share_only','balanced'),
        response_shape_changes={name:dict(
            gains=[r['index'] for r in results if r['arms'][name]['covered'] and not before[r['qid']]['arms'][name]['covered']],
            losses=[r['index'] for r in results if not r['arms'][name]['covered'] and before[r['qid']]['arms'][name]['covered']]) for name in ARMS},
        new_llm_calls=0,new_dynamic_or_answer_accuracy_measured=False,
        interpretation='Descriptive sensitivity to how a demand proxy translates into quotas. No direct LLM importance scores were collected and no superiority over original static/dynamic method established.')
    write('results.json',results);write('summary.json',summary)
    assert all(sha(ROOT/p)==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    write('verification.json',dict(input_hashes_unchanged=True,paid_per_arm=1830,
        independent_support_identity_checks=len(results)*len(ARMS),all_passed=True))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
