#!/usr/bin/env python3
"""Check phase-one integrity and summarize decisions without claiming quality gains."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import OUT,MODELS,MODES,read,write,sha,digest,lockcheck,check_answer,check_selection
from activeprobe.native_cursor_v12_normalized import validate_trace
from scripts.native_context_v12_resume import effective_read


def main():
    for name in ['input-lock.json','source-lock.json','initial-lock.json','normalization-amendment-lock.json','selection-lock.json']:
        lockcheck(OUT/name)
    states=read(OUT/'states.json');rows=read(OUT/'selections.json');cases=read(OUT/'packets.json')
    assert len(cases)==24 and len(states)==48 and len(rows)==192
    assert {s['case_id'] for s in states}=={c['case_id'] for c in cases}
    normalization=read(OUT/'image-normalization-v2.json')
    assert len(normalization['entries'])==177
    for name,h in normalization['client_files'].items():assert sha(Path(name))==h
    corrected_records=[]
    calls={};sessions=[];usage=Counter();labels=Counter();image_reads=0;unique_image_deliveries=0
    all_terminal_usage=Counter();calls_with_usage=0;all_initialized_sessions=[]
    for folder in sorted((OUT/'calls').iterdir()):
        req=read(folder/'request.json');rec=effective_read(folder/'record.json');job=req['job']
        assert req['job_sha256']==digest(job)
        assert sha(folder/'events.jsonl')==rec.get('events_sha256'),folder.name
        # Invalid experimental output can still consume tokens; include its terminal usage.
        events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines() if line.strip()]
        terminal=[e for e in events if e.get('type')=='result']
        assert len(terminal)<=1
        initialized=[e for e in events if e.get('type')=='system' and e.get('subtype')=='init']
        assert len(initialized)<=1
        if initialized:all_initialized_sessions.append(initialized[0]['session_id'])
        if terminal and isinstance(terminal[0].get('usage'),dict):
            calls_with_usage+=1
            for k,v in terminal[0]['usage'].items():
                if type(v) in (int,float):all_terminal_usage[k]+=v
        if (folder/'validation-v2.json').exists():corrected_records.append(folder.name)
        if rec['status']=='ok':
            parsed=validate_trace((folder/'events.jsonl').read_text(),job['expected_images'])
            assert parsed['value']==rec['value'] and parsed['session_id']==rec['session_id']
            assert parsed['model_label']==rec['model_label']
            sessions.append(rec['session_id']);labels[rec['model_label']]+=1
            for k,v in (rec.get('usage') or {}).items():
                if type(v) in (int,float):usage[k]+=v
            if job['kind']=='initial':check_answer(rec['value'],job['allowed_ids'])
            if job['kind']=='selection':
                check_selection(rec['value'],job['allowed_ids'])
                image_reads+=rec['image_reads'];unique_image_deliveries+=rec['unique_images']
        calls[folder.name]=(req,rec)
    assert len(set(sessions))==len(sessions),'session reused'
    assert len(set(all_initialized_sessions))==len(all_initialized_sessions),'session reused including failed calls'
    by_row={(r['case_id'],r['target'],r['mode'],r['selector']):r for r in rows}
    by_state={(s['case_id'],s['target']):s for s in states}
    for state in states:
        record=calls['initial-'+state['case_id']+'-'+state['target']][1]
        assert state['status']==record['status'] and state['initial_answer']==record.get('value')
    for row in rows:
        if 'call_name' not in row:
            assert row['status']=='dependency_failed' and by_state[row['case_id'],row['target']]['status']!='ok'
            continue
        record=calls[row['call_name']][1]
        assert row['status']==record['status']
        if row['status']=='ok':
            assert {k:row[k] for k in ['selected_ids','reason']}==record['value']
    pairs=[];mode_changes=[];target_changes=[]
    for c in cases:
        cid=c['case_id'];candidate_ids={s['quote_id'] for s in c['candidates']}
        for target in MODELS:
            state=by_state[cid,target]
            if state['status']!='ok':continue
            for mode in MODES:
                a,b=[by_row[cid,target,mode,selector] for selector in MODELS]
                ja=calls[a['call_name']][0]['job'];jb=calls[b['call_name']][0]['job']
                assert ja['prompt']==jb['prompt'],'selector information differs'
                assert ja['workspace']==jb['workspace'] and ja['expected_images']==jb['expected_images']
                assert set(ja['allowed_ids'])==candidate_ids
                if mode=='ocr':assert ja['expected_images']==[]
                else:assert len(ja['expected_images'])==sum(s['modality']=='image' for s in c['candidates'])
                for r in [a,b]:
                    if r['status']=='ok':assert set(c['actions'][r['choice']])==set(r['selected_ids'])
                pairs.append({'case_id':cid,'target':target,'mode':mode,'both_valid':a['status']==b['status']=='ok',
                              'same':a.get('choice')==b.get('choice') if a['status']==b['status']=='ok' else None})
            for selector in MODELS:
                a,b=[by_row[cid,target,mode,selector] for mode in MODES]
                mode_changes.append({'case_id':cid,'target':target,'selector':selector,
                                     'both_valid':a['status']==b['status']=='ok',
                                     'changed':a.get('choice')!=b.get('choice') if a['status']==b['status']=='ok' else None})
        for mode in MODES:
            for selector in MODELS:
                a,b=[by_row[cid,target,mode,selector] for target in MODELS]
                target_changes.append({'case_id':cid,'mode':mode,'selector':selector,
                                      'both_valid':a['status']==b['status']=='ok',
                                      'changed':a.get('choice')!=b.get('choice') if a['status']==b['status']=='ok' else None})
    initial_end=max(datetime.fromisoformat(rec['ended_utc']) for name,(_,rec) in calls.items() if name.startswith('initial-'))
    selection_start=min(datetime.fromisoformat(req['started_utc']) for name,(req,_) in calls.items() if name.startswith('select-'))
    assert initial_end<selection_start
    assert all(name.startswith(('initial-','select-','qualification-')) for name in calls)
    preflight=ROOT/'outputs/native-context-v12-preflight-1'
    archived_seal=read(preflight/'preflight-seal.json')
    assert archived_seal['task_calls']==0
    for name,h in archived_seal['files_relative_to_directory'].items():assert sha(preflight/name)==h
    archived_calls=list((preflight/'calls').iterdir())
    assert len(archived_calls)==2
    assert all(read(p/'request.json')['job']['kind']=='qualification' for p in archived_calls)
    # Family/model affinity may affect choices; these are decision counts, not utility estimates.
    summary={'status':'phase_one_complete','fixed_cases':24,'primary_cases':18,'preexisting_unresolved':6,
             'initial_status_counts':dict(Counter(s['status'] for s in states)),
             'selection_status_counts':dict(Counter(r['status'] for r in rows)),
             'selection_status_by_selector_and_mode':{selector+'_'+mode:
                  dict(Counter(r['status'] for r in rows if r['selector']==selector and r['mode']==mode))
                  for selector in MODELS for mode in MODES},
             'benchmark_client_requests':sum(not n.startswith('qualification-') for n in calls),
             'qualification_requests_this_run':sum(n.startswith('qualification-') for n in calls),
             'archived_preflight_qualification_requests':len(archived_calls),
             'all_phase_one_client_requests_including_archived_preflight':len(calls)+len(archived_calls),
             'pixel_image_read_tool_calls':image_reads,'unique_pixel_deliveries':unique_image_deliveries,
             'self_external_agreement':{m:{'same':sum(p['same'] is True for p in pairs if p['mode']==m),
                  'valid_pairs':sum(p['both_valid'] for p in pairs if p['mode']==m),'planned_pairs':48} for m in MODES},
             'pixel_vs_ocr_selection_changes':{'changed':sum(p['changed'] is True for p in mode_changes),
                  'valid_pairs':sum(p['both_valid'] for p in mode_changes),'planned_pairs':96},
             'target_state_selection_changes':{'changed':sum(p['changed'] is True for p in target_changes),
                  'valid_pairs':sum(p['both_valid'] for p in target_changes),'planned_pairs':96},
             'usage_fields_sum':dict(usage),'actual_model_labels':dict(labels),'cost_usd':None,
             'usage_fields_sum_scope':'valid outputs in active run only',
             'usage_fields_sum_all_reported_terminal_events':dict(all_terminal_usage),
             'active_run_requests_with_terminal_usage':calls_with_usage,
             'active_run_requests_without_terminal_usage':len(calls)-calls_with_usage,
             'mechanically_revalidated_preserved_outputs':corrected_records,
             'normalized_image_sources':sum(x['reencoded'] for x in normalization['entries'].values()),
             'pixel_condition':'client-normalized pixels plus the same full-resolution OCR',
             'phase_one_order_deviation':'fixed case/target/mode order, not protocol seed-hashed order',
             'revised_answers':0,'quality_scoring_calls':0,'quality_or_self_matching_advantage_measured':False}
    detail={'paired_choices':pairs,'representation_changes':mode_changes,'target_state_changes':target_changes}
    for name,value in [('phase1-summary.json',summary),('phase1-decision-details.json',detail),
                       ('phase1-audit.json',{'passed':True,'unique_valid_sessions':len(sessions),
                        'unique_initialized_sessions_including_failed_outputs':len(all_initialized_sessions),
                        'matched_selector_inputs':True,'all_initial_states_before_selection':True,
                        'all_candidates_available':True,'zero_revision_or_quality_calls':True})]:
        if (OUT/name).exists():assert read(OUT/name)==value
        else:write(OUT/name,value)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
