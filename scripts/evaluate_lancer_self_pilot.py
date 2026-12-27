"""Evaluate locked native assistant choices; never generate or change answers."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def main():
    root=Path('outputs/lancer-self-pilot-20261115')
    evaluation=Path('outputs/lancer-confirmation-evaluation-20261115')
    for name,h in json.loads((root/'selection-lock.json').read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h
    for name,h in json.loads((root/'answer-lock.json').read_text()).items():
        if name.endswith('.json'):assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h
    for name,h in json.loads((evaluation/'manifest.json').read_text()).items():
        assert hashlib.sha256((evaluation/name).read_bytes()).hexdigest()==h
    sys.path.insert(0,'/private/tmp/activerank-lancer-reproduction/crux')
    from crux.tools import load_run_or_qrel,load_diversity_qrel,load_ratings
    from crux.evaluation.rac_eval import rac_eval
    from ir_measures import P,nDCG,alpha_nDCG
    import ir_measures
    selections=json.loads((root/'selections.json').read_text());qids=set(selections)
    qrel=load_run_or_qrel(str(evaluation/'div_qrels-tau3.txt'))
    qrel={q:v for q,v in qrel.items() if q in qids}
    div=load_diversity_qrel(str(evaluation/'div_qrels-tau3.txt'))
    div=div[div.query_id.isin(qids)]
    alljudge=load_ratings(str(evaluation/'ratings.Llama-3.1-70B-Instruct.0-1.jsonl'))
    judge={q:alljudge[q] for q in qids}
    mappings={q:json.loads((root/q/'id-map.json').read_text()) for q in qids}
    arms=list(next(iter(selections.values())))
    report={'status':'native_two_question_development_pilot','queries':sorted(qids),
        'new_external_model_calls':0,'native_numeric_judgments':600,'native_joint_set_decisions':2,
        'answer_records':10,'not_independent_model_calls':True,'real_cost_measured':False,
        'official_metric_scope':'Selected-context retrieval metrics only; not final-answer quality',
        'arms':{}}
    for arm in arms:
        run={q:{mappings[q][d]:1/(i+1) for i,d in enumerate(selections[q][arm])} for q in qids}
        values=rac_eval(run,qrel,div,judge,filter_by_oracle=True)
        per={q:{} for q in qids}
        for ms,rels in [([P@10,nDCG@10],qrel),([alpha_nDCG@10],div)]:
            for m in ir_measures.iter_calc(ms,rels,run):per[m.query_id][m.measure.NAME+'@10']=float(m.value)
        for q in qids:
            vectors=np.array(list(judge[q].values()));answerable=vectors.max(axis=0)>=3
            selected=np.array([judge[q].get(d) if judge[q].get(d) is not None else [0]*vectors.shape[1] for d in run[q]])
            covered=selected.max(axis=0)>=3
            per[q]['Cov@10']=float(np.mean(covered[answerable]))
            per[q]['covered_official_aspect_indices_0based']=np.flatnonzero(covered & answerable).tolist()
            per[q]['answerable_official_aspects']=int(answerable.sum())
        means={k:float(np.mean(v)) for k,v in values.items()}
        for k,v in means.items():assert abs(np.mean([per[q][k] for q in qids])-v)<1e-12
        report['arms'][arm]={'mean':means,'per_query':per}
    (root/'retrieval-results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
