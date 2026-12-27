"""Replay and coverage audit for Kimi App allocator replication."""
import json
from pathlib import Path
from collections import Counter
import mmqa_kimi_pro_coverage12 as trial


def main():
    p=trial.verify_inputs();out=trial.OUT;load=trial.load
    for filename,digest in load(out/'prepared-manifest.json').items():
        assert trial.sha(out/filename)==digest,filename
    for filename,digest in load(out/'delivery-manifest.json').items():
        assert trial.sha(out/filename)==digest,filename
    ranks=load(trial.SOURCE/'rankings.json');aff=load(trial.SOURCE/'affinity-traces-no-labels.json')
    config=load(trial.CONFIG);replays=0;ui=[]
    for job in p['jobs']:
        key,qid=job['job'],job['qid'];folder=Path(job['folder'])
        launch=load(out/'ui-launches'/f'{key}.json');completion=load(out/'ui-completions'/f'{key}.json')
        assert launch['submitted'] and launch['fresh_task']
        assert launch['observed_model_label']=='K3.1 Pro'
        assert completion['ui_finished'] and completion['model']=='K3.1 Pro'
        ui.append(completion)
        path=out/'validated'/f'{key}.json'
        if not path.exists():
            assert (out/'failures'/f'{key}.json').exists();continue
        validated=load(path);response=load(folder/'result.json');payload=load(folder/'input.json')
        assert trial.sha(folder/'result.json')==validated['response_sha256']
        preview=trial.archived_preview(payload,ranks[qid],aff[qid])
        state,params=trial.parse_parameters(payload,response,preview,config)
        assert state==validated['state'] and preview==validated['preview']
        for arm,par in [('fixed',trial.fixed_parameters(state)),('kimi_parameters',params)]:
            assert trial.plan_static(state,par,preview,config)==validated['plans'][arm]['plan']
            replays+=1
    qs={q['qid']:q for q in trial.parent.records(trial.parent.DEV)}
    evaluated=load(out/'evaluation/results.json');checks=0
    for row in evaluated:
        qid=row['qid'];q=qs[qid];quota=row['quotas'];support={(s['doc_part'],s['doc_id']) for s in q['supporting_context']}
        order={'text':ranks[qid]['text'],'image':ranks[qid]['image_clip']}
        depths=[]
        for source,queue in order.items():
            want={d for s,d in support if s==source}
            depths.append(max(queue.index(d)+1 for d in want) if want<=set(queue) else None)
        minimum=sum(max(2,d) for d in depths) if all(d is not None for d in depths) else None
        assert row['minimum_budget_with_initial2_each']==minimum
        assert row['annotation_feasible']==(minimum is not None and minimum<=8)
        if quota is None:
            assert row['covered'] is None
        else:
            selected={(s,d) for s,queue in order.items() for d in queue[:quota[s]]}
            assert row['covered']==(support<=selected)
            assert row['support_recall']==len(support&selected)/len(support)
        checks+=1
    old={r['qid']:r for r in load(trial.SOURCE/'evaluation/results.json') if r['arm']=='llm_parameters'}
    new={r['qid']:r for r in evaluated if r['arm']=='kimi_parameters'}
    comparisons=[]
    for qid,r in new.items():
        before=old[qid];valid=r['covered'] is not None
        comparisons.append({'qid':qid,'grok_quotas':before['quotas'],'kimi_quotas':r['quotas'],
            'grok_covered':before['covered'],'kimi_covered':r['covered'],
            'gain':valid and r['covered'] and not before['covered'],
            'loss':valid and before['covered'] and not r['covered']})
    trial.write(out/'evaluation/cross-model-descriptive.json',comparisons)
    report={'code_sha256':trial.sha(Path(__file__)), 'reproduced_plans':replays,
        'independent_coverage_checks':checks,'ui_completed_tasks':len(ui),
        'ui_read_detail_incomplete':[r['job'] for r in ui if
            r.get('earlier_read_detail_visible') is False or r.get('reads_input_visible') is False],
        'additional_pixel_receipt_spot_checks':[f.stem for f in out.glob('visual-check-*.json')],
        'full_machine_tool_trace_available':False,'model_ui_label':'K3.1 Pro',
        'grok_to_kimi':{'quota_changes':sum(r['grok_quotas']!=r['kimi_quotas'] for r in comparisons if r['kimi_quotas'] is not None),
                        'coverage_gains':sum(r['gain'] for r in comparisons),'coverage_losses':sum(r['loss'] for r in comparisons)},
        'selected_candidate_records':{a:sum(sum(r['quotas'].values()) for r in evaluated if r['arm']==a and r['quotas'] is not None)
                                      for a in ('need_uniform_4_4','fixed','kimi_parameters')},
        'early_stops':[r for r in evaluated if r['arm']=='kimi_parameters' and r['quotas'] is not None and sum(r['quotas'].values())<8],
        'exact_tokens_unknown':True,'comparison_limit':'Same frozen inputs/queues, different App/CLI transport and visual-receipt output requirement. Model-only causality not established.'}
    trial.write(out/'execution-audit.json',report)
    trial.write(out/'final-delivery-manifest.json',trial.tree(out))
    print(json.dumps({k:v for k,v in report.items() if k!='early_stops'}))


if __name__=='__main__': main()
