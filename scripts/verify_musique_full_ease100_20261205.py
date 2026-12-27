"""Verify full-stage observations, original local planning, and paid ledger; no gold."""
import json,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent),'/private/tmp/activerank-wide-eval-deps-20261124']
import run_musique_full_ease100_20261205 as expansion
expansion.configure()
run=expansion.base
from activeprobe.need_conditioned_online import plan


def main():
    p=run.verify();lock=run.load(run.OUT/'selection-lock.json')
    assert lock['protocol_sha256']==run.sha(run.OUT/'protocol.json')
    for group in ('files','calls','inputs'):
        for f,h in lock[group].items():assert run.sha(f)==h
    run.native.OUT=run.OUT;run.native.command=run.prior.command
    corpus,_,ranks=run.prior.resources();checks=dict(model_traces=0,full_body_records=0,stage_input_checks=0,
        local_allocator_replays=0,checkpoint_checks=0,methods_checked=0,continuation_replays=0)
    matcher=run.Matcher()
    for q in run.load(run.OUT/'sample.json'):
        job=f"M{q['index']:02}";terminal=run.load(run.OUT/'terminal'/f'{job}.json')
        queues={s:ranks[s][q['corpus_query_index']].tolist() for s in run.SOURCES}
        rows=run.engine.records(q['question'],queues,corpus);lookup={r['id']:r for rs in rows.values() for r in rs}
        heads={s:[r['id'] for r in rows[s][:2]] for s in run.SOURCES}
        for suffix,stage in [('N','needs'),('P','parameters'),('F','feedback')]:
            folder=run.OUT/'calls'/(job+suffix)
            if not folder.exists():continue
            workspace=run.OUT/'inputs'/(job+suffix);data=run.load(workspace/'input.json')
            request=run.load(folder/'request.json');assert request['core_prompt']==p['prompts'][stage]
            assert request['model']==p['model'] and request['effort']==p['effort']
            receipt=run.native.validate_trace(folder/'stdout.jsonl',workspace,False)
            assert receipt['tools_used']==0 and receipt['opened_images']==0
            assert receipt['trace_sha256']==run.load(folder/'validated.json')['trace_sha256'];checks['model_traces']+=1
            assert data['question']==q['question'] and data['sources']==list(run.SOURCES) and data['images']==[]
            assert len(data['documents'])==(8 if suffix=='F' else 6)
            assert len({d['id'] for d in data['documents']})==len(data['documents'])
            for d in data['documents']:
                original=lookup[d['id']]
                assert d['rank']==original['rank'] and d['library']==original['source']
                assert d['title']==original['title'] and d['content']==original['content'];checks['full_body_records']+=1
            expected=heads if suffix!='F' else terminal['checkpoint']
            assert {d['id'] for d in data['documents']}==set().union(*(set(v) for v in expected.values()))
            if suffix=='N':
                assert set(data)=={'question','sources','images','documents','reader_candidate_budget','observed_candidate_depths','statistical_reference'}
            elif suffix=='P':
                assert set(data)=={'question','sources','images','documents','frozen_requirements','observed_prefix_depths','queue_lengths','total_candidate_budget','cheap_metadata_preview','native_title_catalog'}
                assert data['frozen_requirements']==run.load(run.OUT/'needs'/f'{job}.json')['requirements']
                assert all([r['rank'] for r in rs]==list(range(3,13)) for rs in data['cheap_metadata_preview']['sources'].values())
            else:
                assert set(data)=={'question','sources','images','documents','initial_requirements','remaining_metadata','total_paid_budget','already_paid_counts','remaining_budget','fixed_additional_quotas','original_total_quotas','metadata_horizon'}
                local=run.load(run.OUT/'plans'/f'{job}.json')
                assert data['original_total_quotas']==local['quotas']
                expected=run.engine.feedback_payload(q['question'],rows,run.load(run.OUT/'initial'/f'{job}.json'),local)
                assert data==expected
            checks['stage_input_checks']+=1
        if terminal['initial_valid']:
            initial=run.load(run.OUT/'initial'/f'{job}.json');local=run.load(run.OUT/'plans'/f'{job}.json')
            allocation=plan(initial['state'],initial['parameters'],local['timelines'],p['config'],None,initial['priorities'])
            assert allocation==local['allocation'] and allocation['paid_counts']==local['quotas'];checks['local_allocator_replays']+=1
            assert sum(map(len,local['checkpoint'].values()))==min(8,sum(local['quotas'].values()));checks['checkpoint_checks']+=1
            if terminal['feedback_valid'] and not terminal['feedback_stop']:
                positive=[d['id'] for d in terminal['feedback_response']['candidate_decisions'] if d['decision']=='prioritize']
                replay=run.engine.continuation(rows,local,p['config'],matcher,positive)
                assert replay['selected']==terminal['methods']['full_ease']['selected'];checks['continuation_replays']+=1
        for name,m in terminal['methods'].items():
            assert m['paid']==sum(map(len,m['docs'].values()))<=30
            for s in run.SOURCES:
                assert set(heads[s])<=set(m['selected'][s])
                assert [lookup[e]['doc_id'] for e in m['selected'][s]]==m['docs'][s]
                assert len(m['selected'][s])==len(set(m['selected'][s]))
            checks['methods_checked']+=1
        if terminal['checkpoint'] and sum(map(len,terminal['checkpoint'].values()))==8:
            assert all(set(terminal['checkpoint'][s])<=set(terminal['methods']['full_ease']['selected'][s]) for s in run.SOURCES)
    assert checks['model_traces']<=p['max_calls'] and checks['methods_checked']==len(run.load(run.OUT/'sample.json'))*len(p['methods'])
    result=dict(passed=True,checks=checks,gold_read=False,new_llm_calls=0,protocol_sha256=run.sha(run.OUT/'protocol.json'))
    run.save(run.OUT/'verification.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
