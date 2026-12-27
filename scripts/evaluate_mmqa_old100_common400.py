"""Seal frozen100 method and GME selections before accessing any new labels."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.rag_baseline_adapters import Upstream,adaptive_k
from activeprobe.aggregate_once import pack
from evaluate_gme_baseline131 import acquired,metrics,paired
from mmqa_gpt_native_transport import sha,write

OUT=ROOT/'outputs/mmqa-old100-common400-run-20261130'
GME=ROOT/'outputs/mmqa-old100-common400-gme-20261130'
load=lambda p:json.loads(p.read_text())


def main():
    proto=load(OUT/'protocol.json');contract=load(OUT/'evaluation-contract.json')
    for name,h in proto['input_hashes'].items():assert sha(Path(name))==h,name
    for name,h in load(OUT/'ours-selection-lock.json').items():assert sha(OUT/name)==h,name
    for name,h in load(OUT/'evaluation-code-lock.json').items():assert sha(Path(name))==h,name
    gp=load(GME/'payload/protocol.json');enc=load(GME/'remote-results/encoder-summary.json')
    assert enc['questions']==100 and enc['protocol_sha256']==sha(GME/'payload/protocol.json')
    assert enc['runner_sha256']==sha(GME/'payload/runner.py')
    for name,h in gp['inputs'].items():assert sha(GME/'payload'/name)==h,name
    for name,h in enc['terminal_hashes'].items():assert sha(GME/'remote-results/terminal'/name)==h,name
    up=Upstream('/tmp/activerank-rag-source-review-20261126')
    space=f"GME-Qwen2-VL-2B@{gp['revision']}:default-instruction:unit-cosine"
    selections=[];heads={'T01','T02','I01','I02'}
    for q in proto['questions']:
        terminal=load(OUT/'terminal'/f"{q['qid']}.json");comp=load(OUT/'comparator-plans'/f"{q['qid']}.json")
        packet=load(GME/'payload/packets'/f"P{q['index']:03}.json")
        scores=load(GME/'remote-results/terminal'/f"P{q['index']:03}.json")
        assert scores['qid']==packet['qid']==q['qid'] and packet['question']==q['question']
        assert scores['protocol_sha256']==sha(GME/'payload/protocol.json')
        raw={(r['id'],r['doc_id'],r['library']) for r in packet['records']}
        assert {(r['id'],r['doc_id'],r['library']) for r in scores['scores']}==raw and len(raw)==len(scores['scores'])
        eligible={(r['id'],r['doc_id'],lib) for lib,rs in comp['timeline'].items() for r in rs if r['action']=='read'}
        assert eligible<=raw
        records=[dict(r,score_space=space) for r in scores['scores'] if (r['id'],r['doc_id'],r['library']) in eligible]
        selected=adaptive_k(up,records,score_space=space,cap=30)
        methods=dict(comp['controls'],**terminal['methods'])
        for name,ids in [('gme_adaptive_k',selected['selected_ids']),('gme_fixed_top30',selected['ordered_ids'][:30])]:
            methods[name]=pack(comp['timeline'],{lib:[i for i in ids if i.startswith('T' if lib=='text' else 'I')] for lib in ('text','image')})
        # Additional preregistered raw-list controls: no LLM filters or initial quota.
        raw_timeline={lib:[dict(r,action='read') for r in packet['records'] if r['library']==lib] for lib in ('text','image')}
        raw_selected=adaptive_k(up,[dict(r,score_space=space) for r in scores['scores']],score_space=space,cap=30)
        for name,ids in [('gme_raw_adaptive_k',raw_selected['selected_ids']),('gme_raw_fixed_top30',raw_selected['ordered_ids'][:30])]:
            m=pack(raw_timeline,{lib:[i for i in ids if i.startswith('T' if lib=='text' else 'I')] for lib in ('text','image')})
            # Selection unchanged. Credit known exact aliases symmetrically for evaluation.
            for lib,rs in comp['timeline'].items():
                seen=set(m['details'][lib]['read_ids']);byid={r['id']:r['doc_id'] for r in rs}
                for r in rs:
                    if r['action']=='exact_alias' and ({r['id'],r['representative']}&seen):
                        seen|={r['id'],r['representative']}
                for r in rs:
                    if r['action']=='exact_alias' and r['representative'] in seen:seen.add(r['id'])
                m['selected_doc_ids'][lib]=sorted({byid[i] for i in seen})
            methods[name]=m
        for name,m in methods.items():
            ids=[i for lib in ('text','image') for i in m['details'][lib]['read_ids']]
            assert sum(m['paid_counts'].values())==len(ids)<=30
            if not name.startswith('gme_raw_'):
                assert acquired(comp['timeline'],ids)=={lib:set(v) for lib,v in m['selected_doc_ids'].items()}
        row=dict(**q,methods=methods,adaptive_natural_k=selected['natural_k'],candidate_count=len(eligible),
            failure=terminal['failure'],feedback_valid=terminal['feedback_valid'],no_feedback_reason=terminal['no_feedback_reason'])
        write(OUT/'all-selections'/f"{q['qid']}.json",row);selections.append(row)
    assert len(selections)==100
    write(OUT/'all-selection-lock.json',{p.name:sha(p) for p in (OUT/'all-selections').glob('*.json')})
    # First access to new official supporting_context fields is after this seal.
    ids={q['qid'] for q in proto['questions']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    assert set(gold)==ids
    rows=[];usage=Counter();initial_usage=Counter();feedback_usage=Counter();image_exposures=0
    for sel in selections:
        timeline=load(OUT/'comparator-plans'/f"{sel['qid']}.json")['timeline']
        support={lib:{r['doc_id'] for r in gold[sel['qid']] if r['doc_part']==lib} for lib in ('text','image')}
        assert all(support.values())
        details={};outcomes={}
        for name,m in sel['methods'].items():
            docs={lib:set(v) for lib,v in m['selected_doc_ids'].items()};met=metrics(support,docs)
            selected_ids={i for lib in ('text','image') for i in m['details'][lib]['read_ids']}
            details[name]=dict(met,selected_count=len(selected_ids),selected_source_counts=m['paid_counts'],
                shared_initial_plus_final_record_count=len(selected_ids) if name.startswith('gme_raw_') else len(heads|selected_ids))
            outcomes[name]=met['covered']
        all_ids=[r['id'] for rs in timeline.values() for r in rs if r['action']=='read']
        ceiling=metrics(support,acquired(timeline,all_ids))['covered']
        raw_packet=load(GME/'payload/packets'/f"P{sel['index']:03}.json")
        raw_ceiling=metrics(support,{lib:{r['doc_id'] for r in raw_packet['records'] if r['library']==lib} for lib in ('text','image')})['covered']
        assert not outcomes['joint_dynamic'] or ceiling
        assert not outcomes['gme_adaptive_k'] or outcomes['gme_fixed_top30']
        assert not outcomes['gme_raw_adaptive_k'] or outcomes['gme_raw_fixed_top30']
        rows.append(dict(index=sel['index'],qid=sel['qid'],outcomes=outcomes,details=details,
            eligible_pool_covers=ceiling,raw_pool_covers=raw_ceiling,failure=sel['failure'],feedback_valid=sel['feedback_valid'],no_feedback_reason=sel['no_feedback_reason']))
    for p in (OUT/'calls').glob('*/validated.json'):
        r=load(p);usage.update(r['usage']);image_exposures+=r['opened_images']
        (feedback_usage if p.parent.name.startswith('A') else initial_usage).update(r['usage'])
    names=list(rows[0]['outcomes']);groups=[contract['table_groups'][r['qid']] for r in rows]
    summary=dict(questions=100,context_cap=30,coverage={m:sum(r['outcomes'][m] for r in rows) for m in names},
        eligible_pool_ceiling=sum(r['eligible_pool_covers'] for r in rows),
        raw_pool_ceiling=sum(r['raw_pool_covers'] for r in rows),
        stats={m:dict(mean_selected=float(np.mean([r['details'][m]['selected_count'] for r in rows])),
            selected_total=sum(r['details'][m]['selected_count'] for r in rows),
            mean_shared_initial_plus_final_records=float(np.mean([r['details'][m]['shared_initial_plus_final_record_count'] for r in rows])),
            macro_evidence_recall=float(np.mean([r['details'][m]['recall'] for r in rows]))) for m in names},
        paired=[paired(rows,'joint_dynamic',b,groups) for b in ('equal_fixed_prefix','best_global_fixed_prefix','llm_initial_fixed_prefix','gme_fixed_top30','gme_adaptive_k','gme_raw_fixed_top30','gme_raw_adaptive_k')],
        valid_model_calls=len(list((OUT/'calls').glob('*/validated.json'))),attempts=len(list((OUT/'calls').glob('*/started.json'))),
        usage=dict(usage),initial_usage=dict(initial_usage),feedback_usage=dict(feedback_usage),native_image_repeat_exposures=image_exposures,
        failures=[dict(index=r['index'],**r['failure']) for r in rows if r['failure']],
        no_feedback_reasons=dict(Counter(r['no_feedback_reason'] for r in rows if r['no_feedback_reason'])),
        training=False,answer_accuracy_measured=False,lancer_calls=0,encoder=enc,
        qualification=contract['qualification'],
        cost='Final plannedcontext cap30, not equalcompute or equalcumulativeinspectionbudget. Matched-filter GMEarms inheritsharedinitial4, alsocharged whenabsentfromfinalselection; rawH36GMEarms neednoGPTinitialcalls. OfflineGMEembedding work separatelycounted. Ours actualgeneration observescheckpoint records; finalcontextcoverage assessedusingannotations, withouta finalreader.')
    cached_usage=Counter();cached_initial=Counter();cached_feedback=Counter();cached_images=0
    cached=list((OUT/'cached-calls').glob('*.json'))
    for path in cached:
        receipt=load(path);cached_usage.update(receipt['usage']);cached_images+=receipt['opened_images']
        (cached_feedback if path.stem.startswith('A') else cached_initial).update(receipt['usage'])
    summary.update(new_generation_calls=summary['valid_model_calls'],cached_model_calls=len(cached),
        logical_model_calls=summary['valid_model_calls']+len(cached),incremental_usage=dict(usage),
        incremental_initial_usage=dict(initial_usage),incremental_feedback_usage=dict(feedback_usage),
        cached_usage=dict(cached_usage),incremental_native_image_exposures=image_exposures)
    summary['usage']=dict(usage+cached_usage)
    summary['initial_usage']=dict(initial_usage+cached_initial)
    summary['feedback_usage']=dict(feedback_usage+cached_feedback)
    summary['native_image_repeat_exposures']=image_exposures+cached_images
    summary['cost_reuse_note']='Logical method token cost includes exact cached calls. Incremental usage counts only newly generated responses for reconciliation.'
    write(OUT/'results100.json',rows);write(OUT/'summary.json',summary)
    write(OUT/'completion-audit.json',dict(all100_retained=True,all_methods_sealed_before_official_labels=True,
        selection_lock_sha256=sha(OUT/'all-selection-lock.json'),protocol_sha256=sha(OUT/'protocol.json'),
        evaluator_sha256=sha(Path(__file__)),label_file_sha256=sha(ROOT/'data/mmqa/MMQA_train.jsonl.gz')))
    print(json.dumps({k:summary[k] for k in ('coverage','eligible_pool_ceiling','valid_model_calls','paired')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
