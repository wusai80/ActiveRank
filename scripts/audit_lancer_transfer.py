"""Fixed-rule NeuCLIR transfer check after the DUC04 exploratory audit."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from audit_lancer_decisions import load_rows, metric_run, wl


def main():
    root = Path('/private/tmp/activerank-lancer-reproduction')
    output = Path('outputs/lancer-decision-audit-20261114/transfer-check.json')
    sys.path.insert(0, str(root/'crux'))
    from crux.tools import load_diversity_qrel
    import ir_measures
    from ir_measures import alpha_nDCG
    source = json.loads(Path('outputs/lancer-reproduction-20261114/report.json').read_text())
    for a in source['artifacts']:
        assert hashlib.sha256(Path(a['path']).read_bytes()).hexdigest() == a['sha256']
    records = {r['run'].split('/')[-1]: r for r in source['runs'] if r['dataset']=='neuclir'}
    retrievers = ['bm25', 'lsr-milco', 'qwen3-embed-8b']
    rows = {r: load_rows(root/f'LANCER/data/neuclir-runs/{r}-neuclir.run') for r in retrievers}
    qids = sorted(rows['bm25'])
    assert len(qids)==19 and all(set(rows[r])==set(qids) for r in retrievers)
    diversity = load_diversity_qrel(str(root/'labels/neuclir24-test-request.qrel'))
    selections = {}
    for r in ['lsr-milco','qwen3-embed-8b']:
        feature = {}
        for q in qids:
            own = {d for d,_,_ in rows[r][q][:10]}
            others = [{d for d,_,_ in rows[o][q][:10]} for o in retrievers if o!=r]
            feature[q] = sum(1-len(own&s)/len(own|s) for s in others)/2
        selections[r] = {'feature':feature, 'selected':sorted(qids,key=lambda q:(-feature[q],hashlib.sha256(q.encode()).hexdigest()))[:4]}
    results = {}
    for r, selection in selections.items():
        first = records[f'{r}-neuclir.run']['per_query']
        lancer = records[f'{r}-neuclir:lancer:agg_sum:nq_2.run']['per_query']
        alpha = 'alpha_nDCG@10'
        base = np.array([first[q][alpha] for q in qids])
        delta = np.array([lancer[q][alpha]-first[q][alpha] for q in qids])
        picked = np.array([q in selection['selected'] for q in qids])
        fused_run = {}
        for q in qids:
            maps = [{d:rank for d,rank,_ in rows[o][q]} for o in retrievers]
            candidates = [d for d,_,_ in rows[r][q]]
            score = {d:sum(1/(60+m[d]) for m in maps if d in m) for d in candidates}
            ranked = sorted(candidates,key=lambda d:-score[d])
            fused_run[q] = {d:1/(i+1) for i,d in enumerate(ranked[:10])}
        rrf = {m.query_id:float(m.value) for m in ir_measures.iter_calc([alpha_nDCG@10],diversity,fused_run)}
        results[r] = {
            'query_count':19,'selected_count':4,'selected_qids':selection['selected'],
            'first_stage':float(base.mean()),'all_lancer':float((base+delta).mean()),
            'gated_lancer':float(base.mean()+delta[picked].sum()/19),
            'random4_expected':float(base.mean()+4/19*delta.mean()),
            'gated_minus_random_expected':float(delta[picked].sum()/19-4/19*delta.mean()),
            'selected_outcomes':wl(delta[picked].tolist()),
            'all_rrf':float(np.mean(list(rrf.values()))),
            'rrf_default_gated_lancer':float(np.mean(list(rrf.values()))+sum(lancer[q][alpha]-rrf[q] for q in selection['selected'])/19),
            'rrf_default_random4_lancer_expected':float(np.mean(list(rrf.values()))+4/19*np.mean([lancer[q][alpha]-rrf[q] for q in qids])),
            'lancer_vs_rrf_selected_outcomes':wl([lancer[q][alpha]-rrf[q] for q in selection['selected']]),
            'same_gate_rrf':float(base.mean()+sum(rrf[q]-first[q][alpha] for q in selection['selected'])/19),
            'features':selection['feature'],
        }
    report = {'status':'exploratory_fixed_rule_transfer','unique_queries':19,'conditions':38,
        'new_model_calls':0,'budget_rule':'ceil(0.20*19)=4 queries; exactly same top10 disagreement and SHA256 tie-break',
        'results':results,'limitations':[
            'Previously reproduced published runs; not a fresh independent experiment or answer-quality evaluation',
            'Only two retrievers have non-oracle LANCER runs; no published pointwise comparison available here',
            'Three retrieval lists assumed already available; intervention count is not measured cost'],
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
