#!/usr/bin/env python3
"""Audit frozen jobs, representations, sessions, waves and blind grading links."""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import OUT as PHASE1,read,write,sha,digest,lockcheck,check_answer,public_source
from scripts.native_context_v12_revision_prepare import DEST as PREP
from scripts.native_context_v12_stage2 import OUT,client_check,access_error,FAMILIES
from scripts.native_context_v12_grading import grade_check
from activeprobe.native_cursor_v12_normalized import validate_trace
from activeprobe.native_cursor_v12 import image_receipt


def audit_jobs(jobs,packets=None):
    sessions=[];records={};events_intervals=[];usage=Counter();labels=defaultdict(Counter);reads=0;calls_with_usage=0
    for j in jobs:
        folder=OUT/'calls'/j['name'];req=read(folder/'request.json');r=read(folder/'record.json')
        assert req['job']==j and req['job_sha256']==digest(j)
        raw=(folder/'events.jsonl').read_text();assert sha(folder/'events.jsonl')==r['events_sha256']
        assert access_error(raw,j['expected_images']) is None,'forbidden access in completed stage'
        ev=[]
        for line in raw.splitlines():
            try:ev.append(json.loads(line))
            except ValueError:assert r['status']!='ok'
        init=[e for e in ev if e.get('type')=='system' and e.get('subtype')=='init'];assert len(init)<=1
        if init:sessions.append(init[0]['session_id']);labels[j['model']][init[0]['model']]+=1
        terminal=[e for e in ev if e.get('type')=='result'];assert len(terminal)<=1
        if terminal and isinstance(terminal[0].get('usage'),dict):
            calls_with_usage+=1
            for k,v in terminal[0]['usage'].items():
                if type(v) in (int,float):usage[k]+=v
        if r['status']=='ok':
            parsed=validate_trace(raw,j['expected_images']);assert parsed['value']==r['value'] and parsed['session_id']==r['session_id']
            assert parsed['model_label']==r['model_label'] and parsed['model_label'].startswith(FAMILIES[j['model']])
            if j['kind']=='revision':check_answer(r['value'],j['allowed_ids'])
            else:grade_check(r['value'],packets[j['name'].split('-')[1]])
            reads+=parsed['image_reads']
        start=datetime.fromisoformat(req['started_utc']);end=datetime.fromisoformat(r['ended_utc']);assert start<=end
        events_intervals.extend([(start,1,j['model']),(end,-1,j['model'])]);records[j['name']]=(req,r)
    assert len(set(sessions))==len(sessions),'reused session'
    running=0;per_model=Counter();peak=0
    for _,delta,model in sorted(events_intervals):
        running+=delta;per_model[model]+=delta;peak=max(peak,running)
        assert running<=4 and per_model[model]<=2
    for offset in range(4,len(jobs),4):
        before=jobs[offset-4:offset];after=jobs[offset:offset+4]
        end=max(datetime.fromisoformat(records[j['name']][1]['ended_utc']) for j in before)
        start=min(datetime.fromisoformat(records[j['name']][0]['started_utc']) for j in after)
        assert end<=start,'wave/seed order changed'
    return {'request_count':len(jobs),'status_counts':dict(Counter(r['status'] for _,r in records.values())),
            'actual_labels_by_requested_model':{m:dict(c) for m,c in labels.items()},'verified_image_reads_valid_outputs':reads,
            'requests_with_terminal_usage':calls_with_usage,'usage_all_reported_terminal_events':dict(usage),
            'unique_initialized_sessions':len(sessions),'peak_client_requests':peak},set(sessions),records


def audit_grading_inputs():
    dest=OUT/'grading-preparation';lockcheck(dest/'input-lock.json')
    packets=read(dest/'packets.json');private=read(dest/'private-map.json');jobs=read(dest/'jobs.json')
    cases={c['case_id']:c for c in read(PHASE1/'packets.json')};states=read(PHASE1/'states.json')
    specs={b['name']:b for b in read(PREP/'branches.json')};answers=read(OUT/'answers.json')
    source_answers={a['name']:a['answer'] for a in answers if a['status']=='ok'}
    source_answers.update({'initial-'+s['case_id']+'-'+s['target']:s['initial_answer'] for s in states if s['status']=='ok'})
    assert set(private.values())==set(source_answers) and len(private)==len(source_answers)
    for cid,p in packets.items():
        c=cases[cid];sources={s['quote_id']:s for s in c['initial_observations']+c['candidates']}
        assert {s['quote_id'] for s in p['full_reference_sources']}==set(sources)
        for s in p['full_reference_sources']:
            raw=sources[s['quote_id']]
            assert s==public_source(raw,s.get('image_file'))
            if s['modality']=='image':assert image_receipt(s['image_file'])['sha256']==raw['image_sha256']
        e=[{'quote_id':s['quote_id'],'representation':'text'} for s in c['initial_observations']]
        for a in p['answers']:
            assert set(a)=={'answer_id','answer','available_sources'}
            name=private[cid+':'+a['answer_id']];assert a['answer']==source_answers[name]
            expected=e
            if name in specs:
                spec=specs[name];assert spec['case_id']==cid
                expected=e+[{'quote_id':qid,'representation':'text' if sources[qid]['modality']=='text' else 'pixels_and_ocr' if spec['mode']=='pixels' else 'ocr'} for qid in spec['additional_ids']]
            else:assert name.startswith('initial-'+cid+'-')
            assert a['available_sources']==expected,'answer source visibility changed'
        pair=[j for j in jobs if j['name'].split('-')[1]==cid];assert len(pair)==2
        assert pair[0]['prompt']==pair[1]['prompt'] and pair[0]['expected_images']==pair[1]['expected_images']
        for j in pair:
            assert json.loads(j['prompt'].split('\nINPUT:\n',1)[1])==p
            assert [r['path'] for r in j['expected_images']]==[s['image_file'] for s in p['full_reference_sources'] if s['modality']=='image']
            assert all(image_receipt(r['path'])==r for r in j['expected_images'])
    return {'anonymous_answers':len(private),'case_packets':len(packets),'grade_jobs':len(jobs),'matched_judge_inputs':True,'answer_specific_representations_verified':True}


def main(phase):
    for name in ['input-lock.json','source-lock.json','answer-lock.json']:lockcheck(OUT/name)
    for name,h in read(PHASE1/'seal.json')['artifact_files'].items():assert sha(ROOT/name)==h
    client_check();jobs=read(PREP/'jobs.json');summary,sessions,records=audit_jobs(jobs)
    answers=read(OUT/'answers.json');assert len(answers)==len(jobs)==480
    for a,j in zip(answers,jobs):
        r=records[j['name']][1]
        assert a['name']==j['name'] and a['status']==r['status'] and a['answer']==r.get('value')
    old_sessions=set();old_end=[]
    for folder in (PHASE1/'calls').iterdir():
        old_end.append(datetime.fromisoformat(read(folder/'record.json')['ended_utc']))
        for line in (folder/'events.jsonl').read_text().splitlines():
            e=json.loads(line)
            if e.get('type')=='system' and e.get('subtype')=='init':old_sessions.add(e['session_id'])
    assert not old_sessions&sessions
    assert max(old_end)<min(datetime.fromisoformat(req['started_utc']) for req,r in records.values())
    result={'passed':True,'revisions':summary,'phase1_outcomes_unchanged':True,'frozen_revision_jobs_unchanged':True,'no_phase1_session_reuse':True}
    if phase=='grades':
        lockcheck(OUT/'grade-lock.json');input_audit=audit_grading_inputs()
        gradejobs=read(OUT/'grading-preparation/jobs.json');packets=read(OUT/'grading-preparation/packets.json')
        gsummary,gsessions,grecords=audit_jobs(gradejobs,packets)
        assert not gsessions&(old_sessions|sessions)
        assert max(datetime.fromisoformat(r['ended_utc']) for _,r in records.values())<min(datetime.fromisoformat(req['started_utc']) for req,r in grecords.values())
        stored=read(OUT/'grades.json');assert stored=={n:r for n,(_,r) in grecords.items()}
        result.update(grading=gsummary,grading_inputs=input_audit,no_cross_stage_session_reuse=True)
    name='execution-audit.json' if phase=='grades' else 'revision-audit.json'
    if (OUT/name).exists():assert read(OUT/name)==result
    else:write(OUT/name,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['answers','grades']);a=parser.parse_args();main(a.phase)
