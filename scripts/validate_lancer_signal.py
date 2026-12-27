"""Query-paired robustness checks for the already exposed offline routing audit."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from audit_lancer_decisions import load_rows


def stats(delta, seed=20261114):
    delta = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(seed)
    boots = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
    active = delta[np.abs(delta) > 1e-12]
    observed = abs(delta.sum())
    if len(active) <= 16:
        null = np.array([np.dot(s, active) for s in itertools.product([-1, 1], repeat=len(active))])
        pvalue = float(np.mean(abs(null) >= observed-1e-12))
        method = "exact_two_sided_paired_sign_flip"
    else:
        null = (rng.choice([-1,1],size=(50000,len(active))) * active).sum(axis=1)
        pvalue = float((1+np.sum(abs(null)>=observed-1e-12))/(len(null)+1))
        method = "Monte_Carlo_two_sided_paired_sign_flip"
    return {
        "query_count":len(delta), "nonzero_differences":len(active), "mean_delta":float(delta.mean()),
        "bootstrap95_fixed_policy":np.quantile(boots,[0.025,0.975]).tolist(),
        "p_two_sided":pvalue, "p_method":method,
        "mean_after_removing_largest_positive_contributor":float((delta.sum()-max(delta))/(len(delta)-1)),
        "largest_positive_contributor_fraction_of_net_gain":float(max(delta)/delta.sum()) if delta.sum()>1e-12 else None,
        "positive_zero_negative_counts":[int(sum(delta>1e-12)),int(sum(abs(delta)<=1e-12)),int(sum(delta < -1e-12))],
    }


def holm(items):
    ordered = sorted(items,key=lambda x:x["statistics"]["p_two_sided"])
    previous = 0
    for i,item in enumerate(ordered):
        previous = max(previous,min(1,(len(items)-i)*item["statistics"]["p_two_sided"]))
        item["statistics"]["p_holm_within_hypothesis"] = previous


def main():
    root = Path('/private/tmp/activerank-lancer-reproduction')
    out = Path('outputs/lancer-validation-20261114');out.mkdir(exist_ok=True)
    sys.path.insert(0,str(root/'crux'))
    from crux.tools import load_diversity_qrel
    import ir_measures
    from ir_measures import alpha_nDCG
    original = Path('outputs/lancer-reproduction-20261114/report.json')
    src = json.loads(original.read_text())
    for a in src['artifacts']:
        assert hashlib.sha256(Path(a['path']).read_bytes()).hexdigest()==a['sha256']
    audit_root=Path('outputs/lancer-decision-audit-20261114')
    for name, digest in json.loads((audit_root/'manifest.json').read_text()).items():
        assert hashlib.sha256((audit_root/name).read_bytes()).hexdigest()==digest
    previous=json.loads((audit_root/'report.json').read_text())
    transfer=json.loads((audit_root/'transfer-check.json').read_text())
    results=[];vectors={};per_query=[];budget_controls=[]
    for dataset, retrievals, targets, n, budget, label in [
        ('crux-mds-duc04',['bm25','lsr','qwen3-embed-8b'],['bm25','lsr','qwen3-embed-8b'],50,10,'div_qrels-tau3.txt'),
        ('neuclir',['bm25','lsr-milco','qwen3-embed-8b'],['lsr-milco','qwen3-embed-8b'],19,4,'neuclir24-test-request.qrel'),
    ]:
        records={r['run'].split('/')[-1]:r for r in src['runs'] if r['dataset']==dataset}
        rows={r:load_rows(root/f'LANCER/data/{dataset}-runs/{r}-{dataset}.run') for r in retrievals}
        qids=sorted(rows[retrievals[0]]);assert len(qids)==n
        div=load_diversity_qrel(str(root/'labels'/label))
        vectors[dataset]={}
        for r in targets:
            feature={};rrfrun={}
            for q in qids:
                own={d for d,_,_ in rows[r][q][:10]}
                others=[{d for d,_,_ in rows[o][q][:10]} for o in retrievals if o!=r]
                feature[q]=sum(1-len(own&s)/len(own|s) for s in others)/len(others)
                maps=[{d:rank for d,rank,_ in rows[o][q]} for o in retrievals]
                candidates=[d for d,_,_ in rows[r][q]]
                scores={d:sum(1/(60+m[d]) for m in maps if d in m) for d in candidates}
                ranked=sorted(candidates,key=lambda d:-scores[d])
                rrfrun[q]={d:1/(i+1) for i,d in enumerate(ranked[:10])}
            rankedq=sorted(qids,key=lambda q:(-feature[q],hashlib.sha256(q.encode()).hexdigest()))
            selected=set(rankedq[:budget]);mask=np.array([q in selected for q in qids])
            rrfmap={m.query_id:float(m.value) for m in ir_measures.iter_calc([alpha_nDCG@10],div,rrfrun)}
            rrf=np.array([rrfmap[q] for q in qids])
            lmrec=records[f'{r}-{dataset}:lancer:agg_sum:nq_2.run']['per_query']
            lm=np.array([lmrec[q]['alpha_nDCG@10'] for q in qids])
            gain=lm-rrf
            gate_gain=mask*gain
            expected=previous['exploratory_controls'][r]['rrf_default']['lancer']['alpha_nDCG@10']['same_disagreement_gate20'] if dataset=='crux-mds-duc04' else transfer['results'][r]['rrf_default_gated_lancer']
            assert abs(np.mean(rrf+gate_gain)-expected)<1e-12
            cond={'gate_lancer_vs_rrf':gate_gain, 'gate_vs_random_expectation':(mask-budget/n)*gain}
            pw=None
            if dataset=='crux-mds-duc04':
                prec=records[f'{r}-{dataset}:autorerank:point:meta-llama.Llama-3.3-70B-Instruct.run']['per_query']
                pw=np.array([prec[q]['alpha_nDCG@10'] for q in qids])
                cond['gated_lancer_vs_gated_pointwise']=mask*(lm-pw)
                # Conditional rating-work proxy, NOT measured token/dollar equivalence.
                mask40=np.array([q in set(rankedq[:20]) for q in qids])
                budget_controls.append({'retriever':r,
                    'rrf_plus_lancer10':float(np.mean(rrf+mask*(lm-rrf))),
                    'rrf_plus_pointwise20':float(np.mean(rrf+mask40*(pw-rrf))),
                    'conditional_assumption':'100 docs x 2 subquestions per LANCER query versus 100 single-document judgments per pointwise query; excludes question generation, prompt length, batching, cache, retries; not measured equal cost',
                    'nominal_judgments_each':2000})
            vectors[dataset][r]=cond
            for hypothesis,d in cond.items():
                item={'dataset':dataset,'retriever':r,'hypothesis':hypothesis,'statistics':stats(d)}
                if hypothesis=='gate_vs_random_expectation':
                    rng=np.random.default_rng(20261114)
                    random_sums=np.array([gain[rng.choice(n,budget,replace=False)].sum()/n for _ in range(50000)])
                    center=budget/n*gain.mean();observed=gate_gain.mean()
                    item['statistics']['p_two_sided']=float((1+np.sum(abs(random_sums-center)>=abs(observed-center)-1e-12))/(len(random_sums)+1))
                    item['statistics']['p_method']='Monte_Carlo_fixed_budget_uniform_query_selection_two_sided'
                results.append(item)
            for i,q in enumerate(qids):
                per_query.append({'dataset':dataset,'retriever':r,'query_id':q,'selected':bool(mask[i]),'rrf':float(rrf[i]),'lancer':float(lm[i]),'pointwise':float(pw[i]) if pw is not None else None,'gate_feature':feature[q]})
    for hypothesis in sorted({r['hypothesis'] for r in results}):
        holm([r for r in results if r['hypothesis']==hypothesis])
    macro=[]
    for dataset,conditions in vectors.items():
        for hypothesis in next(iter(conditions.values())):
            # Same query across retrievers is ONE bootstrap/sign-flip unit.
            d=np.mean([condition[hypothesis] for condition in conditions.values()],axis=0)
            macro.append({'dataset':dataset,'hypothesis':hypothesis,'statistics':stats(d),'unit':'query; retrievers averaged before resampling'})
    report={'status':'exploratory_posthoc_robustness_not_confirmation','new_model_calls':0,
        'metric':'alpha_nDCG@10','results':results,'query_clustered_macro':macro,
        'nominal_rating_work_sensitivity':budget_controls,
        'statistical_limits':[
            'Bootstrap intervals condition on the frozen gate assignments; they do not include learning, gate selection, or future batch-routing uncertainty.',
            'These are already exposed data and controls added after initial results. Neither small p-values nor bootstrap intervals turn them into a preregistered or held-out confirmation.',
            'Paired sign flips assume exchangeability/symmetry of nonzero paired differences under the null; bootstrap resamples queries, not correlated retriever conditions.',
            'Holm adjustment is within each hypothesis across the 5 or 3 retriever/dataset conditions; macro summaries are descriptive and not extra confirmatory tests.',
            'Cost-work sensitivity assumes a per-document pointwise judgment. The exact baseline request implementation and actual usage logs were not verified here.'],
        'source_report_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),
        'audit_manifest_sha256':hashlib.sha256((audit_root/'manifest.json').read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'per-query.json').write_text(json.dumps(per_query,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
