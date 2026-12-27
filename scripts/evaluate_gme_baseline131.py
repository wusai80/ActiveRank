"""Seal all selections, then evaluate original MMQA evidence coverage."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.rag_baseline_adapters import Upstream,adaptive_k
from mmqa_gpt_native_transport import sha,write
OUT=ROOT/'outputs/mmqa-gme-baseline131-20261127'
load=lambda p:json.loads(p.read_text())


def acquired(timeline,ids):
    assert len(ids)==len(set(ids))
    eligible={r['id'] for rs in timeline.values() for r in rs if r['action']=='read'}
    assert set(ids)<=eligible
    return {lib:{r['doc_id'] for r in rows if (r['action']=='read' and r['id'] in ids) or
                 (r['action']=='exact_alias' and r['representative'] in ids)} for lib,rows in timeline.items()}


def metrics(support,docs):
    hit={lib:len(gold&docs[lib]) for lib,gold in support.items()}
    return dict(covered=all(gold<=docs[lib] for lib,gold in support.items()),
        recall=sum(hit.values())/sum(map(len,support.values())),
        modality_covered={lib:gold<=docs[lib] for lib,gold in support.items()})


def paired(rows,a,b,groups):
    delta=np.array([int(r['outcomes'][a])-int(r['outcomes'][b]) for r in rows])
    rng=np.random.default_rng(20261127)
    draws=delta[rng.integers(0,len(rows),size=(10000,len(rows)))].mean(axis=1)*100
    names=sorted(set(groups));members=[np.array([i for i,g in enumerate(groups) if g==name]) for name in names]
    sums=np.array([delta[m].sum() for m in members]);sizes=np.array([len(m) for m in members])
    picks=rng.integers(0,len(names),size=(10000,len(names)))
    clustered=sums[picks].sum(axis=1)/sizes[picks].sum(axis=1)*100
    return dict(first=a,second=b,wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()),
        difference_pp=float(delta.mean()*100),query_bootstrap95_pp=np.percentile(draws,[2.5,97.5]).tolist(),
        table_group_bootstrap95_pp=np.percentile(clustered,[2.5,97.5]).tolist())


def main():
    contract=load(OUT/'evaluation-contract.json');payload=OUT/'payload';protocol=load(payload/'protocol.json')
    encoder=load(OUT/'remote-results/encoder-summary.json')
    assert encoder['questions']==131 and encoder['protocol_sha256']==sha(payload/'protocol.json')
    assert encoder['runner_sha256']==sha(payload/'runner.py')
    for p,h in contract['input_hashes'].items():assert sha(Path(p))==h,p
    for p,h in protocol['inputs'].items():assert sha(payload/p)==h,p
    for p,h in encoder['terminal_hashes'].items():assert sha(OUT/'remote-results/terminal'/p)==h,p
    official={r['path']:r['lfs']['oid'] for r in load(payload/'official-model-tree.json') if r['path'].endswith('.safetensors')}
    assert encoder['official_weight_hashes']==official
    plans={p['qid']:p for p in load(ROOT/'outputs/mmqa-cache-reuse131-20261126/plans.json')}
    up=Upstream('/tmp/activerank-rag-source-review-20261126')
    space=f"GME-Qwen2-VL-2B@{protocol['revision']}:default-instruction:unit-cosine"
    selections=[]
    for spec in protocol['cases']:
        name=f"P{spec['case_n']:03}.json";packet=load(payload/'packets'/name);scored=load(OUT/'remote-results/terminal'/name)
        assert scored['qid']==spec['qid'] and scored['protocol_sha256']==sha(payload/'protocol.json')
        expected={(r['id'],r['doc_id'],r['library']) for r in packet['records']}
        assert {(r['id'],r['doc_id'],r['library']) for r in scored['scores']}==expected
        assert len(scored['scores'])==len(expected)
        scores=[dict(r,score_space=space) for r in scored['scores']]
        chosen=adaptive_k(up,scores,score_space=space,cap=30)
        selection=dict(**spec,adaptive_k=chosen,methods=dict(gme_adaptive_k=chosen['selected_ids'],gme_fixed_top30=chosen['ordered_ids'][:30]))
        assert set(selection['methods']['gme_adaptive_k'])<=set(selection['methods']['gme_fixed_top30'])
        write(OUT/'selections'/name,selection);selections.append(selection)
    assert len(selections)==131
    write(OUT/'selection-lock.json',{p.name:sha(p) for p in (OUT/'selections').glob('*.json')})
    # Only now load official support annotations. Nothing below changes selections.
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in plans}
    assert set(gold)==set(plans)
    historical={r['qid']:r for r in load(ROOT/'outputs/mmqa-cached19-completion-20261126/results131.json')}
    rows=[];historical_checks=0
    for sel in selections:
        qid=sel['qid'];plan=plans[qid];timeline=plan['timeline']
        support={lib:{r['doc_id'] for r in gold[qid] if r['doc_part']==lib} for lib in ('text','image')}
        assert all(support.values())
        outcomes=dict(historical[qid]['outcomes']);details={}
        for method,ids in sel['methods'].items():
            docs=acquired(timeline,ids);m=metrics(support,docs);outcomes[method]=m['covered']
            details[method]=dict(m,selected_count=len(ids),selected_source_counts=dict(Counter(r['library'] for r in load(payload/'packets'/f"P{sel['case_n']:03}.json")['records'] if r['id'] in ids)),selected_doc_ids={s:sorted(v) for s,v in docs.items()})
        allids=[r['id'] for rs in timeline.values() for r in rs if r['action']=='read']
        pool=metrics(support,acquired(timeline,allids))
        for method,selection in plan['baselines']['30'].items():
            ids=[i for lib in ('text','image') for i in selection['details'][lib]['read_ids']]
            docs=acquired(timeline,ids)
            assert docs=={s:set(v) for s,v in selection['selected_doc_ids'].items()}
            assert metrics(support,docs)['covered']==outcomes[method];historical_checks+=1
        assert not outcomes['gme_adaptive_k'] or outcomes['gme_fixed_top30']
        rows.append(dict(**{k:sel[k] for k in ('case_n','qid','batch','index')},outcomes=outcomes,details=details,
            eligible_pool_covers=pool['covered'],eligible_pool_recall=pool['recall'],prior_initial_failure=plan['initial_failure'],
            ours_provenance=historical[qid]['ours_provenance']))
    names=list(rows[0]['outcomes']);groups=[contract['table_groups'][r['qid']] for r in rows]
    summary=dict(questions=131,context_cap=30,coverage={m:sum(r['outcomes'][m] for r in rows) for m in names},
        coverage_percent={m:100*sum(r['outcomes'][m] for r in rows)/131 for m in names},
        eligible_pool_ceiling=sum(r['eligible_pool_covers'] for r in rows),
        by_batch={batch:{m:sum(r['outcomes'][m] for r in rows if r['batch']==batch) for m in names} for batch in sorted({r['batch'] for r in rows})},
        new_baseline_stats={m:dict(mean_selected=float(np.mean([r['details'][m]['selected_count'] for r in rows])),
            selected_total=sum(r['details'][m]['selected_count'] for r in rows),min_selected=min(r['details'][m]['selected_count'] for r in rows),
            max_selected=max(r['details'][m]['selected_count'] for r in rows),macro_evidence_recall=float(np.mean([r['details'][m]['recall'] for r in rows])),
            text_covered=sum(r['details'][m]['modality_covered']['text'] for r in rows),image_covered=sum(r['details'][m]['modality_covered']['image'] for r in rows)) for m in ('gme_adaptive_k','gme_fixed_top30')},
        paired=[paired(rows,a,b,groups) for a,b in [('ours_dynamic_jump','gme_adaptive_k'),('ours_dynamic_jump','gme_fixed_top30'),('gme_fixed_top30','gme_adaptive_k')]],
        historical_baseline_rechecks=historical_checks,prior_initial_failures_retained=3,
        ours_provenance=dict(Counter(r['ours_provenance'] for r in rows)),generation_calls=0,training=False,answer_accuracy_measured=False,
        population='Previously exposed131 development questions, not new validation. New100 unchanged.',
        cost='Offline encoder processes full eligible candidate union; selected-context cap30 is not a compute-equivalent or token-equivalent budget. Historical ours has invariant proof scores, so total costs cannot be reconstructed for every question.',
        interpretation='GME+Adaptive-k is a declared multimodal embedding adaptation of an unchanged text-origin selector. Fixedtop30 shares GME scores and isolates cutoff behavior. Comparison to ours includes embedding differences. No LANCER inference performed.',
        uncertainty='Descriptive paired intervals on development data; shared-table grouping does not remove all shared-resource dependence.',
        encoder=encoder)
    frozen=load(ROOT/'outputs/mmqa-eight-gain-mechanisms-20261126/frozen-method-manifest.json')
    for p,h in frozen['hashes'].items():assert sha(ROOT/p)==h,p
    write(OUT/'results131.json',rows);write(OUT/'summary.json',summary)
    write(OUT/'completion-audit.json',dict(selections_sealed_before_official_labels=True,source_candidates_verified=131,
        historical_checks=historical_checks,frozen_method_hash_checks=len(frozen['hashes']),official_weight_hash_checks=3,
        new100_unchanged=True,all131_retained=True,model_generation_calls=0,evaluator_sha256=sha(Path(__file__)),
        selection_lock_sha256=sha(OUT/'selection-lock.json'),official_annotations_sha256=sha(ROOT/'data/mmqa/MMQA_train.jsonl.gz')))
    print(json.dumps({k:summary[k] for k in ('coverage','eligible_pool_ceiling','new_baseline_stats','paired')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
