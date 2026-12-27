"""Independent replay and paired reporting for the frozen B12 evaluation."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, '/private/tmp/activerank-expanded-deps-20261122')
import mmqa_expanded35_b12 as run


def main():
    run.bind(); out=run.OUT; p=run.reuse.verify()
    for name,digest in run.load(out/'inference-lock.json').items():
        assert run.sha(out/name)==digest
    results=run.load(out/'evaluation/results.json')
    ranks=run.load(out/'rankings.json')
    qids={q['qid'] for q in p['questions']}
    qs={q['qid']:q for q in run.parent.records(run.ROOT/'data/mmqa/MMQA_train.jsonl.gz') if q['qid'] in qids}
    checks=0; plans=0; differences=Counter(); decisions=[]
    for q in p['questions']:
        qid=q['qid']; path=out/'allocations/12'/f'{qid}.json'
        if not path.exists(): continue
        a=run.load(path); state=a['state']; preview=a['preview']
        for arm,plan_entry in a['plans'].items():
            planner=run.reuse.bound_plan if arm=='bound_parameters' else run.app.plan_static
            assert planner(state,plan_entry['parameters'],preview,run.reuse.config())==plan_entry['plan']
            plan=plan_entry['plan']
            if plan['action']!='review':
                k=plan['quotas']
                assert plan_entry['selected_ids']==ranks[qid]['text'][:k['text']]+ranks[qid]['image_clip'][:k['image']]
            plans+=1
        row={'qid':qid}
        for left,right in [('llm_state_default','llm_parameters'),('llm_parameters','bound_parameters')]:
            name=left+'_vs_'+right
            changed=a['plans'][left]['plan'].get('quotas')!=a['plans'][right]['plan'].get('quotas')
            differences[name]+=changed; row[name]=changed
        decisions.append(row)
    for row in results:
        support={s:{r['doc_id'] for r in qs[row['qid']]['supporting_context'] if r['doc_part']==s} for s in ('text','image')}
        k=row['quotas']; covered=False
        if k is not None:
            assert min(k.values())>=2 and sum(k.values())<=12
            covered=support['text']<=set(ranks[row['qid']]['text'][:k['text']]) and support['image']<=set(ranks[row['qid']]['image_clip'][:k['image']])
        # Field names follow the frozen coverage function rather than an alternate scoring definition.
        expected=run.parent.coverage(qs[row['qid']],ranks[row['qid']],k,12)
        for key,value in expected.items(): assert row[key]==value
        assert (expected['covered'] is True)==covered
        checks+=1
    comparisons={}
    by={(r['qid'],r['arm']):r for r in results}
    for arm in ('llm_state_default','llm_parameters','bound_parameters'):
        comparisons[arm]={}
        for ref in ('uniform','trained_fixed','statistical_logcdf','llm_parameters'):
            wins=[q for q in qids if by[q,arm]['covered'] is True and by[q,ref]['covered'] is not True]
            losses=[q for q in qids if by[q,arm]['covered'] is not True and by[q,ref]['covered'] is True]
            common={q for q in qids if by[q,arm]['quotas'] is not None and by[q,ref]['quotas'] is not None}
            cw=sorted(set(wins)&common); cl=sorted(set(losses)&common)
            comparisons[arm][ref]={'wins':len(wins),'losses':len(losses),'net':len(wins)-len(losses),'win_qids':sorted(wins),'loss_qids':sorted(losses),
                'common_completed':{'n':len(common),'wins':len(cw),'losses':len(cl),'net':len(cw)-len(cl),'win_qids':cw,'loss_qids':cl}}
    valid=list((out/'validated').glob('*.json')); failed=[run.load(f) for f in (out/'failures').glob('*.json')]
    run.write(out/'execution-audit.json',{'independent_coverage_rows':checks,'replayed_plans':plans,
        'valid_outputs':len(valid),'failed_outputs':len(failed),'failures':failed,
        'quota_differences':dict(differences),'decisions':decisions,
        'all_assigned_denominator':35,'input_hashes_verified':True,'labels_excluded_from_packets':True})
    run.write(out/'paired-comparisons.json',comparisons)
    print(json.dumps({'rows':checks,'plans':plans,'valid':len(valid),'failed':len(failed),'differences':dict(differences)}))


if __name__=='__main__': main()
