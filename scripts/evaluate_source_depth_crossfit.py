"""Leave-resource-group-out depth prediction on exposed MMQA development data."""
from collections import Counter
import hashlib
import json
from math import log1p
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.source_depth_probe import SOURCES,metadata_groups,features,capped_log_depth,fit_ridge,predict,quotas
from activeprobe.source_importance_probe import importance

SOURCE=ROOT/'outputs/mmqa-wide64-dynamic-20261124'
OUT=ROOT/'outputs/mmqa-source-depth-crossfit-20261125'


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def fixed(k,caps):
    q=dict(text=min(k,caps['text']),image=min(30-k,caps['image']))
    while sum(q.values())<30:
        available=[s for s in SOURCES if q[s]<caps[s]]
        if not available:break
        s=min(available,key=lambda s:(q[s],s));q[s]+=1
    return q


def is_covered(need,q):
    return all(need[s] is not None and need[s]<=q[s] for s in SOURCES)


def main():
    assert not OUT.exists();OUT.mkdir()
    protocol=load(SOURCE/'protocol.json');cfg=protocol['config']
    qp=ROOT/'outputs/mmqa-wide64-pool-20261124/questions.json'
    # Only these metadata fields are admitted. Original metadata also contains
    # hidden entity/answer annotations that must never become model features.
    questions=[dict(qid=q['qid'],metadata={k:q['metadata'].get(k) for k in
        ('table_id','text_doc_ids','image_doc_ids')}) for q in load(qp)]
    groups,resources=metadata_groups(questions)
    inputs=[Path(__file__),ROOT/'activeprobe/source_depth_probe.py',ROOT/'activeprobe/source_importance_probe.py',
            ROOT/'activeprobe/dependency_routing.py',ROOT/'activeprobe/need_conditioned_online.py',qp,SOURCE/'protocol.json']
    rows=[];missing=[]
    for q in protocol['questions']:
        ap=SOURCE/'initial'/f"{q['qid']}.json";tp=SOURCE/'timelines'/f"{q['qid']}.json"
        if not ap.exists():missing.append(q['qid']);continue
        inputs.extend([ap,tp]);a=load(ap);timeline=load(tp)
        ordinary,semantic=features(a['state'],a['parameters'],a['priorities'],timeline,cfg)
        signal=importance(a['state'],a['parameters'],a['priorities'],cfg)
        rows.append(dict(index=q['index'],qid=q['qid'],group=groups[q['qid']],resources=resources[q['qid']],
            ordinary=ordinary,semantic=semantic,
            capacities={s:sum(r['action']=='read' for r in timeline[s]) for s in SOURCES},
            gate={s:float(signal['weights'][s]>0) for s in SOURCES},
            stratum='no_open_need' if signal['neutral_fallback'] else
                'both_sources_open' if all(w>0 for w in signal['weights'].values()) else 'one_source_open'))
    sizes=Counter(r['group'] for r in rows)
    write('protocol.json',dict(new_llm_calls=0,exposed_development_crossfit=True,n=len(rows),assigned=64,
        group_rule='Connected components of native table/text/image metadata IDs across all64 assigned cases, including failed initial cases as bridges. Metadata IDs are for grouping only, never features.',
        group_sizes=dict(sizes),validation='Leave one complete resource group out; fit/scaling/constant prior/fixed quota use training groups only.',
        model='Separate outputs of ridge on log1p(minimum paid depth capped at31); None maps to31 as beyond-B30 category, not true depth. Train-only standardized features; alpha=1 fixed, no tuning.',
        ordinary_features=list(rows[0]['ordinary']),semantic_features=list(rows[0]['semantic']),
        allocation='No query-time enumeration: predicted unmet depth max(d-2,0) enters weighted-log marginal allocator at B30. Common open-source gate optionally masks sources lacking frozen open needs. Fixed quota baseline scans27 settings offline using training labels only.',
        primary_comparison='Ordinary+LLM versus ordinary, same gate/head, on all61 and especially46 both-open cases.',
        limits=['Not a fresh held-out confirmation: data and aggregate outcomes previously exposed.',
                'All arms share historical LLM-dependent filtering; ordinary refers only to fitted feature inputs.',
                'No real retriever scores are archived here; ordinary features are permitted title/queue statistics, not a fully optimized IR predictor.',
                'Capped-log regression and proportional allocation do not estimate joint sufficiency probability.',
                'Small sample and uneven groups; generalization claims require untouched cases.'],
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs}))
    write('features.json',rows);write('feature-lock.json',dict(sha256=sha(OUT/'features.json')))
    # Training labels are necessarily available for cross-fitting; target-group
    # labels are excluded from every fit, scaling statistic and fixed-quota fit.
    lp=ROOT/'outputs/mmqa-wide64-allocation-gap-20261125/per-question.json'
    labels={r['qid']:r for r in load(lp)}
    onames=list(rows[0]['ordinary']);snames=list(rows[0]['semantic'])
    x=np.array([[r['ordinary'][k] for k in onames] for r in rows])
    xs=np.column_stack([x,np.array([[r['semantic'][k] for k in snames] for r in rows])])
    y=np.array([[capped_log_depth(labels[r['qid']]['minimum_paid'][s]) for s in SOURCES] for r in rows])
    predicted={};fits=[]
    for group in sorted(sizes):
        tr=[i for i,r in enumerate(rows) if r['group']!=group];te=[i for i,r in enumerate(rows) if r['group']==group]
        train_resources=set().union(*(set(rows[i]['resources']) for i in tr))
        test_resources=set().union(*(set(rows[i]['resources']) for i in te))
        assert train_resources.isdisjoint(test_resources) and set(tr).isdisjoint(te)
        train_fixed={k:sum(is_covered(labels[rows[i]['qid']]['minimum_paid'],fixed(k,rows[i]['capacities'])) for i in tr) for k in range(2,29)}
        best=min(train_fixed,key=lambda k:(-train_fixed[k],abs(k-15),k))
        ordinary=fit_ridge(x[tr],y[tr]);combined=fit_ridge(xs[tr],y[tr])
        ps={'prior':np.tile(np.expm1(y[tr].mean(axis=0)),(len(te),1)),
            'ordinary':predict(ordinary,x[te]),'ordinary_llm':predict(combined,xs[te])}
        fits.append(dict(group=group,train_qids=[rows[i]['qid'] for i in tr],test_qids=[rows[i]['qid'] for i in te],
            train_label_sha256=hashlib.sha256(y[tr].tobytes()).hexdigest(),train_prior=np.expm1(y[tr].mean(axis=0)).tolist(),
            trained_fixed_text=best,ordinary_model=ordinary,combined_model=combined))
        for j,i in enumerate(te):
            r=rows[i];depths={m:dict(zip(SOURCES,values[j].tolist())) for m,values in ps.items()}
            arms={'balanced':fixed(15,r['capacities']),'train_fixed':fixed(best,r['capacities']),
                  'gate':quotas({s:31 if r['gate'][s] else 2 for s in SOURCES},r['capacities'])}
            for m,d in depths.items():
                arms[m+'_ungated']=quotas(d,r['capacities'])
                arms[m+'_gated']=quotas({s:d[s] if r['gate'][s] else 2 for s in SOURCES},r['capacities'])
            assert all(sum(q.values())==30 for q in arms.values())
            predicted[r['qid']]=dict(index=r['index'],qid=r['qid'],group=group,stratum=r['stratum'],depths=depths,arms=arms)
    assert set(predicted)=={r['qid'] for r in rows}
    write('fits.json',fits);write('predictions.json',list(predicted.values()))
    write('prediction-lock.json',dict(sha256=sha(OUT/'predictions.json')))
    results=[]
    for r in rows:
        pred=predicted[r['qid']];need=labels[r['qid']]['minimum_paid']
        timeline=load(SOURCE/'timelines'/f"{r['qid']}.json")
        arms={}
        for m,q in pred['arms'].items():
            covered=is_covered(need,q)
            # Reconstruct actual paid prefix and exact aliases independently.
            selected={}
            for s in SOURCES:
                paid=0;selected[s]=set()
                for entry in timeline[s]:
                    if paid>=q[s]:break
                    if entry['action']=='read':paid+=1
                    if entry['action'] in ('read','exact_alias'):selected[s].add(entry['doc_id'])
                assert paid==q[s]
            identity=all(all(e['doc_id'] in selected[s] for e in supports) for s,supports in labels[r['qid']]['supports'].items())
            assert identity==covered
            arms[m]=dict(quota=q,covered=covered)
        results.append({**pred,'arms':arms,'minimum_paid':need})
    names=list(results[0]['arms']);fallback=sum(labels[q]['methods']['uniform']['covered'] for q in missing)
    strata={s:dict(n=sum(r['stratum']==s for r in results),covered={m:sum(r['stratum']==s and r['arms'][m]['covered'] for r in results) for m in names})
        for s in sorted({r['stratum'] for r in results})}
    errors={}
    for m in ('prior','ordinary','ordinary_llm'):
        errors[m]={}
        for s in SOURCES:
            true=np.array([31 if r['minimum_paid'][s] is None else min(31,max(2,r['minimum_paid'][s])) for r in results])
            estimate=np.array([r['depths'][m][s] for r in results])
            errors[m][s]=dict(capped_depth_mae=float(np.abs(estimate-true).mean()),
                capped_log_rmse=float(np.sqrt(np.mean((np.log1p(estimate)-np.log1p(true))**2))))
    gains=[r['index'] for r in results if r['arms']['ordinary_llm_gated']['covered'] and not r['arms']['ordinary_gated']['covered']]
    losses=[r['index'] for r in results if not r['arms']['ordinary_llm_gated']['covered'] and r['arms']['ordinary_gated']['covered']]
    summary=dict(valid61_covered={m:sum(r['arms'][m]['covered'] for r in results) for m in names},
        all64_with_common_failure_fallback={m:fallback+sum(r['arms'][m]['covered'] for r in results) for m in names},
        strata=strata,errors=errors,paired_llm_increment=dict(gains=gains,losses=losses),
        n_groups=len(sizes),largest_group=max(sizes.values()),new_llm_calls=0,
        interpretation='Out-of-group predictions on exposed development data. This tests archived numeric LLM need features, not direct fresh LLM difficulty estimates. No dynamic feedback or answer accuracy measured.')
    write('results.json',results);write('summary.json',summary)
    assert all(sha(ROOT/p)==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    write('verification.json',dict(all_input_hashes_unchanged=True,label_sha256=sha(lp),
        all_train_test_resources_disjoint=True,heldout_labels_excluded_from_fits=True,
        independent_prefix_coverage_checks=len(rows)*len(names),all_passed=True,paid_per_valid_arm=1830))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
