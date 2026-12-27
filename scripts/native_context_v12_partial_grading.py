#!/usr/bin/env python3
"""Finish unaffected original job and seal/audit explicit provider-blocked outcomes."""
import argparse
from datetime import datetime
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import native_context_v12_stage2 as run
from scripts import verify_native_context_v12_stage2 as verify
from scripts.native_context_v12_run import read,write,sha,lockcheck,now,JUDGES
OUT=run.OUT
BLOCKED={'grade-c16-J2','grade-c21-J2','grade-c13-J2'}
CAUSE='grade-c23-J2'
SOURCES=['scripts/native_context_v12_partial_grading.py','docs/native-context-v12-provider-stop.md']


def context():
    for n in ['input-lock.json','source-lock.json','answer-lock.json','analysis-audit-source-lock.json','completion-rule-lock.json']:
        lockcheck(OUT/n)
    lockcheck(OUT/'grading-preparation/input-lock.json')
    failed=read(OUT/'calls'/CAUSE/'record.json')
    assert failed['status']=='failed' and failed['fatal'] and failed['error']=='client_exit'
    assert "usage limit" in (OUT/'calls'/CAUSE/'stderr.txt').read_text().lower()
    jobs=read(OUT/'grading-preparation/jobs.json')
    return jobs,read(OUT/'grading-preparation/packets.json')


def remaining(jobs,submitted):
    missing=[j for j in jobs if j['name'] not in submitted]
    assert {j['name'] for j in missing}<=BLOCKED|{'grade-c22-J1'}
    return [j for j in missing if j['model']==JUDGES['J1']]


def continue_j1():
    jobs,packets=context()
    if not (OUT/'provider-stop-source-lock.json').exists():
        write(OUT/'provider-stop-source-lock.json',{n:sha(ROOT/n) for n in SOURCES})
    lockcheck(OUT/'provider-stop-source-lock.json')
    submitted={j['name'] for j in jobs if (OUT/'calls'/j['name']/'request.json').exists()}
    pending=remaining(jobs,submitted)
    for j in pending:
        assert j['name']=='grade-c22-J1'
        run.invoke(j,48,packets['c22'])


def finalize():
    jobs,_=context();lockcheck(OUT/'provider-stop-source-lock.json')
    grades={};blocked=[]
    for j in jobs:
        folder=OUT/'calls'/j['name']
        if (folder/'request.json').exists():
            grades[j['name']]=read(folder/'record.json')
        else:
            assert j['name'] in BLOCKED and j['model']==JUDGES['J2'] and not folder.exists()
            blocked.append(j['name'])
            grades[j['name']]={'status':'blocked','error':'provider_usage_limit_not_submitted','submitted':False,
                              'blocking_call':CAUSE,'cost_usd':None}
    assert set(blocked)==BLOCKED and len(grades)==48
    write(OUT/'provider-stop.json',{'recorded_utc':now(),'provider':'Cursor Gemini','blocking_call':CAUSE,
          'blocking_record_sha256':sha(OUT/'calls'/CAUSE/'record.json'),
          'blocking_stderr_sha256':sha(OUT/'calls'/CAUSE/'stderr.txt'),
          'client_reported_reset_date':'2026-11-16','reset_independently_verified':False,
          'planned_requests':48,'submitted_requests':45,'never_submitted_jobs':blocked,
          'unaffected_continuation':'grade-c22-J1','spend_limit_changed':False,'judge_model_changed':False,
          'timeout_supplement_submitted':False,'cost_usd':None})
    write(OUT/'grades.json',grades)
    write(OUT/'grade-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print('Sealed 45 submitted requests and 3 explicit unsubmitted blocks.')


def audit():
    jobs,packets=context()
    lockcheck(OUT/'provider-stop-source-lock.json');lockcheck(OUT/'grade-lock.json')
    verify.main('answers')
    inputs=verify.audit_grading_inputs()
    submitted=[j for j in jobs if j['name'] not in BLOCKED]
    summary,sessions,records=verify.audit_jobs(submitted,packets)
    stored=read(OUT/'grades.json');assert set(stored)=={j['name'] for j in jobs}
    for n,(_,r) in records.items():assert stored[n]==r
    for name in BLOCKED:
        assert not (OUT/'calls'/name).exists()
        assert stored[name]=={'status':'blocked','error':'provider_usage_limit_not_submitted','submitted':False,
                              'blocking_call':CAUSE,'cost_usd':None}
    stop=read(OUT/'provider-stop.json')
    assert stop['blocking_record_sha256']==sha(OUT/'calls'/CAUSE/'record.json')
    assert stop['blocking_stderr_sha256']==sha(OUT/'calls'/CAUSE/'stderr.txt')
    assert set(stop['never_submitted_jobs'])==BLOCKED
    old_sessions=set();old_end=[]
    for directory,pattern in [(run.PHASE1/'calls','*'),(OUT/'calls','revise-*')]:
        for folder in directory.glob(pattern):
            old_end.append(datetime.fromisoformat(read(folder/'record.json')['ended_utc']))
            for line in (folder/'events.jsonl').read_text().splitlines():
                try:e=json.loads(line)
                except ValueError:continue
                if e.get('type')=='system' and e.get('subtype')=='init':old_sessions.add(e['session_id'])
    assert not sessions&old_sessions
    assert max(old_end)<min(datetime.fromisoformat(req['started_utc']) for req,r in records.values())
    assert datetime.fromisoformat(records['grade-c22-J1'][0]['started_utc'])>max(
        datetime.fromisoformat(r['ended_utc']) for n,(_,r) in records.items() if n!='grade-c22-J1')
    result=dict(read(OUT/'revision-audit.json'))
    summary.update(planned_request_count=48,unsubmitted_blocked_count=3)
    result.update(grading=summary,grading_inputs=inputs,no_cross_stage_session_reuse=True,
                  grading_complete=False,provider_stop=stop,
                  audit_scope='Integrity of executed requests and explicit missing outcomes, not complete dual grading.')
    write(OUT/'execution-audit.json',result)
    print(json.dumps({'passed':True,'grading':summary,'grading_complete':False},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['continue','finalize','audit']);a=p.parse_args()
    {'continue':continue_j1,'finalize':finalize,'audit':audit}[a.phase]()
