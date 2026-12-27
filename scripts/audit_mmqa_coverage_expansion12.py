"""Independent replay of new-question prefix allocation and support coverage."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.conditioned_retrieval_plan import plan_static
from activeprobe.mmqa_conditioned_adapter import fixed_parameters, archived_preview
from activeprobe.mmqa_parameter_contract import parse_parameters
from activeprobe.need_coverage_fusion import fuse_need_coverage
from inspect_mmqa_library_structure import records, DEV

OUT = ROOT/'outputs/mmqa-coverage-expansion12-20261120'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert load(OUT/'status.json')['phase']=='complete'
    manifest=load(OUT/'delivery-manifest.json')
    for name,digest in manifest.items():
        assert sha(OUT/name)==digest,name
    protocol=load(OUT/'protocol.json'); sample=load(OUT/'sample-lock.json')
    inference_lock=load(OUT/'inference-lock.json')
    for name,digest in inference_lock.items():
        if name!='status.json':  # Progress advances from evaluation to complete.
            assert sha(OUT/name)==digest,name
    for section in ('inputs','code'):
        for name,digest in protocol[section].items():
            assert sha(Path(name))==digest,name
    selected=set(sample['qids'])
    assert len(selected)==12 and not selected & set(sample['prior16'])
    groups={r['qid']:r['group'] for r in load(ROOT/'outputs/mmqa-population-budget-offline-20261119/group-folds-audit.json')}
    assert len({groups[q] for q in selected})==12
    assert not {groups[q] for q in selected} & {groups[q] for q in sample['prior16']}
    original=load(ROOT/'outputs/mmqa-allocation-suitability-20261117/rankings.json')
    ranks=load(OUT/'rankings.json'); traces=load(OUT/'retrieval-traces.json')
    affinities=load(OUT/'affinity-traces-no-labels.json')
    config=load(ROOT/'configs/mmqa-conditioned-budget-prototype-v2.json')
    ranking_replays=0; plan_replays=0
    for qid,source_rows in traces.items():
        needs=load(OUT/'needs'/f'{qid}.json')['response']['requirements']
        for source,key in [('text','text'),('image','image_clip')]:
            ranking,audit=fuse_need_coverage(source_rows[source],original[qid][key],[r['id'] for r in needs])
            assert ranking==ranks[qid][key]
            assert audit['affinities']==affinities[qid][source]['affinities']
            ranking_replays+=1
    for f in (OUT/'parameters').glob('*.json'):
        qid=f.stem; r=load(f); payload=load(OUT/'inputs'/f"{r['job_id']}.json")
        preview=archived_preview(payload,ranks[qid],affinities[qid])
        state,params=parse_parameters(payload,r['response'],preview,config)
        assert state==r['state'] and preview==r['preview']
        path=OUT/'allocations'/f'{qid}.json'
        if not path.exists():
            continue
        for arm,plan in load(path)['plans'].items():
            values=fixed_parameters(state) if arm=='fixed' else params
            assert plan['parameters']==values
            assert plan_static(state,values,preview,config)==plan['plan']
            plan_replays+=1
    initial={r['qid']:r['original_preview_ids'] for r in load(OUT/'initial-jobs.json')}
    overhead=[]
    for f in (OUT/'allocations').glob('*.json'):
        row=load(f); qid=row['qid']
        for arm,result in row['plans'].items():
            if 'selected_ids' not in result:
                continue
            selected_docs=set(result['selected_ids'])
            overhead.append({'qid':qid,'arm':arm,
                'selected_context_records':len(selected_docs),
                'planning_preview_unique_records':len(set(initial[qid])|set(row['refreshed_preview_ids'])),
                'original_preview_records_outside_selected_context':len(set(initial[qid])-selected_docs),
                'union_planning_and_selected_context':len(set(initial[qid])|selected_docs),
                'metadata_ledger':row['metadata_ledger'],
                'reader_did_not_open_selected_context':True})
    qs={q['qid']:q for q in records(DEV)}
    evaluated=load(OUT/'evaluation/results.json'); checks=0
    for r in evaluated:
        qid=r['qid']; arm=r['arm']
        if r.get('ranking_failed'):
            assert qid not in ranks and r['covered'] is None
            continue
        ranking=original[qid] if arm=='original_uniform_4_4' else ranks[qid]
        quota={'text':4,'image':4} if arm.endswith('uniform_4_4') else r.get('quotas')
        support={(s['doc_part'],s['doc_id']) for s in qs[qid]['supporting_context']}
        depths=[]
        for source,key in [('text','text'),('image','image_clip')]:
            wanted={d for s,d in support if s==source}
            order=ranking[key]
            depths.append(max(order.index(d)+1 for d in wanted) if wanted<=set(order) else None)
        minimum=sum(max(2,d) for d in depths) if all(d is not None for d in depths) else None
        assert r['minimum_budget_with_initial2_each']==minimum
        assert r['annotation_feasible']==(minimum is not None and minimum<=8)
        if quota is None:
            assert r['covered'] is None
        else:
            selected_docs={(s,d) for s,key in [('text','text'),('image','image_clip')] for d in ranking[key][:quota[s]]}
            assert r['covered']==(support<=selected_docs)
            assert r['support_recall']==len(support&selected_docs)/len(support)
        checks+=1
    # All source packets must be raw evidence plus allowlisted planning products.
    forbidden={'answers','supporting_context','support_ids','gold','labels','support_depths'}
    for f in (OUT/'inputs').glob('*.json'):
        assert not forbidden & load(f).keys(),f
    assert load(OUT/'skill-restored.json')['verified'] is True
    report={'audit_code':{str(Path(__file__).resolve()):sha(Path(__file__))},
        'verified_delivery_files':len(manifest),'new_questions':12,
        'verified_inference_lock_files':len(inference_lock)-1,
        'mutable_progress_file_excluded_from_inference_lock_check':'status.json',
        'distinct_groups':12,'groups_overlap_original16':0,'reproduced_source_rankings':ranking_replays,
        'reproduced_paired_plans':plan_replays,'independent_coverage_checks':checks,
        'reader_calls':0,'annotation_fields_absent_from_inputs':True,
        'skill_restored':True,'independent_semantic_truth_audit':False,
        'evidence_cost_accounting':overhead}
    with (OUT/'execution-audit.json').open('x') as f:
        json.dump(report,f,indent=2);f.write('\n')
    sealed={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}
    with (OUT/'final-delivery-manifest.json').open('x') as f:
        json.dump(sealed,f,indent=2);f.write('\n')
    print(json.dumps(report))


if __name__=='__main__':
    main()
