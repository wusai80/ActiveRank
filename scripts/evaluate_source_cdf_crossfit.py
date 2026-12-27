"""Fixed grouped probability forecast and allocation test on archived states."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.source_depth_cdf import SOURCES,fit,predict,allocate

PREVIOUS=ROOT/'outputs/mmqa-source-depth-crossfit-20261125'
SOURCE=ROOT/'outputs/mmqa-wide64-dynamic-20261124'
OUT=ROOT/'outputs/mmqa-source-cdf-crossfit-20261125'


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    assert not OUT.exists();OUT.mkdir()
    rows=load(PREVIOUS/'features.json');folds=load(PREVIOUS/'fits.json')
    qidx={r['qid']:i for i,r in enumerate(rows)}
    onames=list(rows[0]['ordinary']);snames=list(rows[0]['semantic'])
    x=np.array([[r['ordinary'][k] for k in onames] for r in rows])
    xs=np.column_stack([x,np.array([[r['semantic'][k] for k in snames] for r in rows])])
    feature_views={'prior':np.zeros((len(rows),0)),'ordinary':x,'ordinary_llm':xs}
    pins=[Path(__file__),ROOT/'activeprobe/source_depth_cdf.py',ROOT/'activeprobe/source_depth_probe.py',
          PREVIOUS/'features.json',PREVIOUS/'fits.json',PREVIOUS/'results.json',PREVIOUS/'protocol.json']
    write('protocol.json',dict(new_llm_calls=0,posthoc_development=True,n_queries=61,n_groups=26,
        groups='Exactly reuse prior leave-resource-group-out train/test lists; verify no shared native metadata resources.',
        target='For each source, predict P(all annotated support retrieved by k paid records), k2..30. None/outside budget remains beyond30; not absence from corpus.',
        estimator='Ridge alpha1 on cumulative binary depth targets, training-only standardization; equal-weight PAVA projection to monotone[0,1]; fixed Dirichlet0.5 smoothing over bins2..30/beyond30. Same smoothing for all models; no tuning.',
        features=dict(ordinary=onames,semantic=snames),
        forecast_metric='Mean Brier loss across k2..28 (maximum achievable per source at B30 with other source floor2); thresholds for one question are correlated, not independent samples.',
        allocator='Greedy one-paid-record marginal log-CDF gain, source capacity respected, initial2+2 irreversible; with/without common LLM open-source gate; B30. No allocation enumeration.',
        assumptions=['Source log-CDF utilities are added, equivalent to a conditional-independence proxy. This is not a learned joint distribution or guaranteed global optimum.',
                     'Monotonic projection and smoothing do not establish calibration; report held-group losses versus unconditional training prior.',
                     'All cohorts already exposed; cross-fitting is not independent confirmation. Ordinary features share LLM-conditioned filtering.',
                     'No newly collected LLM difficulty assessments, no feedback rollout, no QA accuracy measured.'],
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in pins}))
    lp=ROOT/'outputs/mmqa-wide64-allocation-gap-20261125/per-question.json'
    labels={r['qid']:r for r in load(lp)}
    forecasts={};models=[]
    for fold in folds:
        tr=[qidx[q] for q in fold['train_qids']];te=[qidx[q] for q in fold['test_qids']]
        assert set(tr).isdisjoint(te) and set(tr)|set(te)==set(range(len(rows)))
        assert set().union(*(set(rows[i]['resources']) for i in tr)).isdisjoint(set().union(*(set(rows[i]['resources']) for i in te)))
        bundle={}
        for name,fx in feature_views.items():
            bundle[name]={}
            for s in SOURCES:
                depths=[labels[rows[i]['qid']]['minimum_paid'][s] for i in tr]
                model=fit(fx[tr],depths);bundle[name][s]=model
                curves=predict(model,fx[te])
                for j,i in enumerate(te):
                    forecasts.setdefault(rows[i]['qid'],{}).setdefault(name,{})[s]=curves[j].tolist()
        models.append(dict(group=fold['group'],train_qids=fold['train_qids'],test_qids=fold['test_qids'],models=bundle))
    assert set(forecasts)==set(qidx)
    plans=[]
    for r in rows:
        curves=forecasts[r['qid']];arms={}
        for m,p in curves.items():
            arms[m+'_ungated']=allocate(p,r['capacities'])
            arms[m+'_gated']=allocate(p,r['capacities'],r['gate'])
        assert all(sum(q.values())==30 for q in arms.values())
        plans.append(dict(index=r['index'],qid=r['qid'],stratum=r['stratum'],curves=curves,arms=arms))
    write('models.json',models);write('predictions.json',plans)
    write('prediction-lock.json',dict(sha256=sha(OUT/'predictions.json')))
    previous={r['qid']:r for r in load(PREVIOUS/'results.json')}
    results=[];checks=0
    for p in plans:
        need=labels[p['qid']]['minimum_paid'];methods={}
        timeline=load(SOURCE/'timelines'/f"{p['qid']}.json")
        for m,q in p['arms'].items():
            covered=all(need[s] is not None and need[s]<=q[s] for s in SOURCES)
            selected={}
            for s in SOURCES:
                paid=0;selected[s]=set()
                for e in timeline[s]:
                    if paid>=q[s]:break
                    if e['action']=='read':paid+=1
                    if e['action'] in ('read','exact_alias'):selected[s].add(e['doc_id'])
                assert paid==q[s]
            actual=all(all(e['doc_id'] in selected[s] for e in support) for s,support in labels[p['qid']]['supports'].items())
            assert actual==covered;checks+=1
            methods[m]=dict(quota=q,covered=covered)
        for name in ('balanced','train_fixed','gate'):
            methods[name]=previous[p['qid']]['arms'][name]
        results.append(dict(index=p['index'],qid=p['qid'],stratum=p['stratum'],methods=methods))
    scores={};calibration={}
    for model in feature_views:
        scores[model]={};calibration[model]={}
        for s in SOURCES:
            pred=np.array([p['curves'][model][s][2:29] for p in plans])
            truth=np.array([[float(labels[p['qid']]['minimum_paid'][s] is not None and labels[p['qid']]['minimum_paid'][s]<=k)
                             for k in range(2,29)] for p in plans])
            both=np.array([p['stratum']=='both_sources_open' for p in plans])
            scores[model][s]=dict(mean_brier=float(np.mean((pred-truth)**2)),
                both_open_brier=float(np.mean((pred[both]-truth[both])**2)))
            calibration[model][s]={str(k):dict(mean_predicted=float(pred[:,k-2].mean()),observed_fraction=float(truth[:,k-2].mean()),
                brier=float(np.mean((pred[:,k-2]-truth[:,k-2])**2))) for k in (2,8,16,28)}
    names=list(results[0]['methods'])
    def compare(a,b):return dict(gains=[r['index'] for r in results if r['methods'][a]['covered'] and not r['methods'][b]['covered']],
        losses=[r['index'] for r in results if not r['methods'][a]['covered'] and r['methods'][b]['covered']])
    # Same common fallback as earlier comparisons; validate from missing IDs.
    missing=set(labels)-set(qidx);assert len(missing)==3
    fallback=sum(labels[q]['methods']['uniform']['covered'] for q in missing)
    summary=dict(valid61={m:sum(r['methods'][m]['covered'] for r in results) for m in names},
        all64_with_common_failure_fallback={m:fallback+sum(r['methods'][m]['covered'] for r in results) for m in names},
        both_open46={m:sum(r['stratum']=='both_sources_open' and r['methods'][m]['covered'] for r in results) for m in names},
        probability_scores=scores,combined_vs_ordinary=compare('ordinary_llm_gated','ordinary_gated'),
        combined_vs_gate=compare('ordinary_llm_gated','gate'),new_llm_calls=0,
        caution='Brier scores lower is better. Same fixed features and26group validation; no model or threshold search. This is a small exposed-data probe, not a fresh method win or probability calibration guarantee.')
    write('results.json',results);write('calibration-diagnostics.json',calibration);write('summary.json',summary)
    assert all(sha(ROOT/p)==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    write('verification.json',dict(input_hashes_unchanged=True,group_resource_leakage_checks_passed=True,
        independent_paid_prefix_checks=checks,all_passed=True,paid_per_valid_arm=1830,labels_sha256=sha(lp)))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
