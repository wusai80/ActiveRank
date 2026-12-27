"""Audit the stopped guarded-prefix attempt without repairing or rerunning it."""
import json
from pathlib import Path
import mmqa_guarded_prefix_pilot as pilot
from activeprobe.guarded_prefix_budget import next_action

e, OUT, WORK, save = pilot.e, pilot.OUT, pilot.WORK, pilot.save


def main():
    pilot.bind(); p=pilot.verify()
    assert e.load(OUT/'status.json')['phase']=='stopped'
    assert pilot.c.tree(pilot.c.INSTALLED)==p['skill_isolation']['hashes']
    assert not pilot.HOLD.exists()
    assert not (OUT/'attempt-audit.json').exists()
    qids={q['question']:q['qid'] for q in p['questions']}
    calls=[]; sessions=set(); usage={}; by_stage={}; selector_inputs={q:[] for q in qids.values()}
    for f in sorted((OUT/'calls').glob('*/validated.json')):
        job=f.parent.name; receipt=e.load(f); started=e.load(f.parent/'started.json')
        is_reader=started['prompt']==p['reader_prompt']
        expected=p['reader_prompt'] if is_reader else p['selector_prompt']
        session=pilot.old.audit_trace(OUT,WORK,job,expected)
        assert session not in sessions;sessions.add(session);e.verify_workspace(job)
        data=e.load(WORK/job/'input.json');qid=qids[data['question']]
        row={'job_id':job,'qid':qid,'stage':'reader' if is_reader else 'selector',
             'complete_input_and_images_read':True,'response_sha256':e.sha(f),
             'usage':receipt.get('usage') or {},'contract_valid':True}
        if not is_reader:
            selector_inputs[qid].append((job,data))
            row['observed_prefix_depths']=data['observed_prefix_depths']
            try: row['controller']=next_action(receipt['response'],data)
            except ValueError as exc:
                row.update(contract_valid=False,validation_error=str(exc),
                    raw_proposal=receipt['response']['quotas'],raw_stopping_status=receipt['response']['stopping_status'],
                    raw_stop_reason=receipt['response']['stop_reason'])
        stage=by_stage.setdefault(row['stage'],{'tasks':0,'usage':{}});stage['tasks']+=1
        for k,v in row['usage'].items():usage[k]=usage.get(k,0)+v;stage['usage'][k]=stage['usage'].get(k,0)+v
        calls.append(row)
    assert len(calls)==len(list((OUT/'calls').glob('*/started.json')))==9
    assert not list((OUT/'calls').glob('*/failed.json'))
    assert len([r for r in calls if not r['contract_valid']])==1
    save(OUT/'inference-lock.json',{str(f.relative_to(OUT)):e.sha(f) for f in sorted((OUT/'calls').rglob('*')) if f.is_file()})
    save(OUT/'call-audit.json',calls)
    # Outcome labels are only opened after every call receipt has been locked.
    labels=e.load(pilot.old.PARENT/'labels-audit-only.json');metrics=e.metric_functions()
    ranks=e.load(e.RANKS); rows=[]; histories=[]
    for q in p['questions']:
        qid=q['qid'];support={s.split(':',1)[1] for s in labels[qid]['support_ids']}
        required={s:max([i for i,d in enumerate(ranks[qid][k],1) if d in support] or [0])
                  for s,k in [('text','text'),('image','image_clip')]}
        last_job,last_data=max(selector_inputs[qid],key=lambda pair:sum(pair[1]['observed_prefix_depths'].values()))
        row={'qid':qid,'question':q['question'],'required_support_depths_audit_only':required,
             'last_selector_observed_prefix_depths':last_data['observed_prefix_depths']}
        final=OUT/'final'/f'{qid}.json'
        if final.exists():
            result=e.load(final);answers=result['response']['answers']
            refs={qid:[[str(a['answer']) for a in labels[qid]['answers']]]}
            _,scores=metrics['evaluate_predictions']({qid:answers},refs)
            row.update(pipeline_status='completed',final_quotas=result['quotas'],answers=answers,
                       scores=scores[qid],support_covered=support<=set(result['selected_doc_ids']),
                       candidate_records_read=sum(result['quotas'].values()))
        else:
            invalid=next(r for r in calls if r['qid']==qid and not r['contract_valid'])
            depths=last_data['observed_prefix_depths']
            read_ids=set(ranks[qid]['text'][:depths['text']]+ranks[qid]['image_clip'][:depths['image']])
            row.update(pipeline_status='invalid_selector_response',final_quotas=None,answers=None,scores=None,
                       support_in_observed_prefix=support<=read_ids,candidate_records_read=sum(depths.values()),
                       invalid_job=invalid['job_id'],invalid_proposal_not_executed=invalid['raw_proposal'])
        rows.append(row)
        for f in sorted((OUT/'steps'/qid).glob('*.json')):
            step=e.load(f);a=step['controller'];before=a['observed_prefix_depths'];after=a.get('next_observed_prefix_depths',before)
            histories.append({'qid':qid,'step':int(f.stem),'observed':before,'committed_after_action':after,
                'source':a.get('source'),'proposed_quotas':step['response']['quotas'],
                'support_feasible_before_audit_only':sum(max(required[s],before[s]) for s in required)<=8,
                'support_feasible_after_audit_only':sum(max(required[s],after[s]) for s in required)<=8,
                'feedback':step['response'].get('feedback',[]),'allocation_reason':step['response']['allocation_reason']})
    summary={'assigned_questions':2,'completed_reader_questions':sum(r['pipeline_status']=='completed' for r in rows),
        'invalid_selector_questions':sum(r['pipeline_status']=='invalid_selector_response' for r in rows),
        'exact_correct_among_completed':sum(r['scores'] is not None and r['scores']['list_em']==1 for r in rows),
        'complete_two_question_QA_comparison_available':False,'new_model_tasks':len(calls),'selector_tasks':by_stage['selector']['tasks'],
        'reader_tasks':by_stage['reader']['tasks'],'retries':0,'responses_repaired':False,'skill_restored_exactly':True,
        'input_plus_output_tokens':sum(usage.get(k,0) for k in ('inputTokens','outputTokens')),
        'cache_and_reasoning_fields_not_added_again':True,'old_rankings_and_protocol_unchanged':True}
    save(OUT/'evaluation/results.json',rows);save(OUT/'evaluation/summary.json',summary)
    save(OUT/'routing-history-audit-only.json',histories)
    save(OUT/'call-accounting.json',{'total_usage':usage,'by_stage':by_stage,'note':'Tasks may contain multiple internal inference turns. Cache and reasoning fields remain separate; input+output is not a currency billing estimate.'})
    save(OUT/'attempt-audit.json',{'summary':summary,'audit_script_sha256':e.sha(Path(__file__)),
         'invalid_question_has_no_imputed_answer_or_EM':True,'stop_status_preserved':e.load(OUT/'status.json')})
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
