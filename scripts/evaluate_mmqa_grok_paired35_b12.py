"""Score only fully completed frozen Grok/Kimi stage comparisons."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,'/private/tmp/activerank-expanded-deps-20261122')
import mmqa_grok_paired35_b12 as run


def main():
    p=run.verify(); out=run.OUT
    assert not list((out/'transport-blocks').glob('*.json')),'Provider-blocked run is not a completed model comparison'
    jobs=[run.load(f) for f in (out/'job-index').glob('*.json')]
    for j in jobs:
        assert any((out/s/f"{j['job']}.json").exists() for s in ('validated','failures')),j['job']
        run.verify_job(j)
    for q in p['questions']:
        if (out/'needs'/f"{q['qid']}.json").exists():assert (out/'job-index'/f"{run.jid(q['index'],'GG')}.json").exists()
    run.write(out/'inference-lock.json',run.tree(out))
    qids={q['qid'] for q in p['questions']}
    labels={q['qid']:q for q in run.prior.parent.records(run.ROOT/'data/mmqa/MMQA_train.jsonl.gz') if q['qid'] in qids}
    ranks=run.load(out/'rankings.json'); cfg=run.load(out/'allocator-config.json'); rows=[]; replayed=0; sessions=set()
    for j in jobs:
        f=out/'calls'/j['job']/'validated.json'
        assert f.exists()
        receipt=run.load(f)
        fresh=run.transport.validate_trace(out/'calls'/j['job']/'stdout.jsonl',Path(j['workspace']),True)
        assert fresh['response']==receipt['response'] and fresh['trace_sha256']==receipt['trace_sha256']
        run.full_read_audit(j['job']);assert receipt['session_id'] not in sessions;sessions.add(receipt['session_id'])
    baselines=run.load(out/'ordinary-baselines.json')['12']
    old=run.load(run.SOURCE/'evaluation/results.json')
    for q in p['questions']:
        qid=q['qid'];quotas=dict(baselines)
        for arm,old_arm in [('KK_default','llm_state_default'),('KK_parameters','llm_parameters'),('KK_bound','bound_parameters')]:
            quotas[arm]=next(r['quotas'] for r in old if r['qid']==qid and r['arm']==old_arm)
        for phase in ('KG','GG'):
            path=out/'allocations'/phase/f'{qid}.json';allocation=run.load(path) if path.exists() else None
            for arm in ('default','parameters','bound'):
                if allocation:
                    entry=allocation['plans'][arm]
                    planner=run.prior.reuse.bound_plan if arm=='bound' else run.app.plan_static
                    assert planner(allocation['state'],entry['parameters'],allocation['preview'],cfg)==entry['plan']
                    replayed+=1
                    plan=entry['plan'];quotas[phase+'_'+arm]=plan.get('quotas') if plan['action']!='review' else None
                else:quotas[phase+'_'+arm]=None
        for arm,k in quotas.items():
            score=run.prior.parent.coverage(labels[qid],ranks[qid],k,12)
            if k is not None:
                wanted={s:{x['doc_id'] for x in labels[qid]['supporting_context'] if x['doc_part']==s} for s in ('text','image')}
                selected={'text':set(ranks[qid]['text'][:k['text']]),'image':set(ranks[qid]['image_clip'][:k['image']])}
                assert min(k.values())>=2 and sum(k.values())<=12
                assert score['covered']==all(wanted[s]<=selected[s] for s in wanted)
            rows.append({'qid':qid,'index':q['index'],'budget':12,'arm':arm,'quotas':k,**score})
    arms=sorted({r['arm'] for r in rows})
    summary={a:run.prior.parent.summarize([r for r in rows if r['arm']==a]) for a in arms}
    by={(r['qid'],r['arm']):r for r in rows};paired={}
    for left,right in [('KK_bound','GG_bound'),('KK_bound','KG_bound'),('KG_bound','GG_bound'),('uniform','GG_bound'),('preset_4_8','GG_bound')]:
        def compare(ids):
            wins=sorted(q for q in ids if by[q,right]['covered'] is True and by[q,left]['covered'] is not True)
            losses=sorted(q for q in ids if by[q,right]['covered'] is not True and by[q,left]['covered'] is True)
            return {'n':len(ids),'wins_right':len(wins),'losses_right':len(losses),'net_right':len(wins)-len(losses),'wins_qids':wins,'losses_qids':losses}
        common={q for q in qids if by[q,left]['quotas'] is not None and by[q,right]['quotas'] is not None}
        paired[left+'_to_'+right]={'all_assigned':compare(qids),'common_completed':compare(common)}
    failures=[run.load(f) for f in (out/'failures').glob('*.json')]
    run.write(out/'evaluation/results.json',rows);run.write(out/'evaluation/summary.json',summary);run.write(out/'paired-comparisons.json',paired)
    run.write(out/'execution-audit.json',{'independent_coverage_rows':len(rows),'replayed_new_plans':replayed,'unique_sessions':len(sessions),
        'contract_failures':failures,'new_calls':len(jobs),'no_retries':True,'all_input_hashes_verified':True,'all_input_lines_and_images_consumed':True,
        'limitations':'Host platforms differ. KG/GG changes only frozen requirements; parameter stage also regenerates semantic state, not merely numeric weights. Coverage is not semantic answer accuracy.'})
    print(json.dumps({'summary':summary,'paired':paired,'failures':failures},ensure_ascii=False))


if __name__=='__main__':main()
