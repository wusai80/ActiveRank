#!/usr/bin/env python3
"""One exact replay for an empty-stream connection failure; preserve original analysis."""
import argparse,contextlib,io,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import read,write,sha,lockcheck
from scripts import native_context_v12_stage2 as run
ORIGINAL=run.OUT
OUT=ROOT/'outputs/native-context-v12-gpt-connection-recovery'
NAME='grade-c22-J1'


def freeze():
    lockcheck(ORIGINAL/'grade-lock.json')
    r=read(ORIGINAL/'calls'/NAME/'record.json')
    assert r['status']=='failed' and r['error']=='client_exit'
    assert (ORIGINAL/'calls'/NAME/'events.jsonl').read_bytes()==b''
    assert 'Failed to reach the Cursor API' in (ORIGINAL/'calls'/NAME/'stderr.txt').read_text()
    assert not (ORIGINAL/'analysis.json').exists(),'freeze eligibility before quality inspection'
    job=read(ORIGINAL/'calls'/NAME/'request.json')['job']
    OUT.mkdir(exist_ok=False)
    write(OUT/'jobs.json',[job]);write(OUT/'config.json',read(ORIGINAL/'config.json'))
    write(OUT/'eligibility.json',{'name':NAME,'original_request_sha256':sha(ORIGINAL/'calls'/NAME/'request.json'),
        'original_record_sha256':sha(ORIGINAL/'calls'/NAME/'record.json'),'additional_cap':1,'timeout_seconds':240})
    files=['scripts/native_context_v12_gpt_recovery.py','docs/native-context-v12-gpt-connection-recovery.md']
    write(OUT/'source-lock.json',{n:sha(ROOT/n) for n in files})
    write(OUT/'input-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob('*') if p.is_file()})


def execute():
    for p in [OUT/'source-lock.json',OUT/'input-lock.json',ORIGINAL/'grade-lock.json',ORIGINAL/'source-lock.json']:lockcheck(p)
    job=read(OUT/'jobs.json')[0];assert job==read(ORIGINAL/'calls'/NAME/'request.json')['job']
    run.OUT=OUT
    r=run.invoke(job,1,read(ORIGINAL/'grading-preparation/packets.json')['c22'])
    effective=dict(read(ORIGINAL/'grades.json'))
    if r['status']=='ok':effective[NAME]=r
    write(OUT/'grades-effective.json',effective)
    write(OUT/'completion-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})


def audit_and_analyze():
    for p in [OUT/'input-lock.json',OUT/'source-lock.json',OUT/'completion-lock.json',ORIGINAL/'grade-lock.json',ORIGINAL/'analysis-audit-source-lock.json']:lockcheck(p)
    assert read(ORIGINAL/'execution-audit.json')['passed']
    from scripts import verify_native_context_v12_stage2 as verifier
    verifier.OUT=OUT
    summary,sessions,records=verifier.audit_jobs(read(OUT/'jobs.json'),read(ORIGINAL/'grading-preparation/packets.json'))
    assert summary['request_count']==1
    req,r=records[NAME];assert req['job']==read(ORIGINAL/'calls'/NAME/'request.json')['job']
    old_sessions=set();ends=[]
    for directory in [ORIGINAL/'calls',run.PHASE1/'calls']:
        for folder in directory.iterdir():
            ends.append(read(folder/'record.json')['ended_utc'])
            for line in (folder/'events.jsonl').read_text().splitlines():
                try:e=json.loads(line)
                except ValueError:continue
                if e.get('type')=='system' and e.get('subtype')=='init':old_sessions.add(e['session_id'])
    assert not sessions&old_sessions and req['started_utc']>max(ends)
    expected=dict(read(ORIGINAL/'grades.json'))
    if r['status']=='ok':expected[NAME]=r
    assert expected==read(OUT/'grades-effective.json')
    eligibility=read(OUT/'eligibility.json')
    for kind in ['request','record']:assert eligibility['original_'+kind+'_sha256']==sha(ORIGINAL/'calls'/NAME/(kind+'.json'))
    write(OUT/'execution-audit.json',{'passed':True,'recovery':summary,'original_valid_grades_unchanged':True,
          'exact_job_replayed':True,'no_session_reuse':True,'benchmark_attempts':762,'qualification_attempts_separate':4})
    from scripts import analyze_native_context_v12_stage2 as analyzer
    from scripts import audit_native_context_v12_agreement as agreement
    with contextlib.redirect_stdout(io.StringIO()):
        if not (ORIGINAL/'analysis.json').exists():analyzer.main()
        if not (ORIGINAL/'agreement-audit.json').exists():agreement.main()
    def effective_read(p):return read(OUT/'grades-effective.json') if p==ORIGINAL/'grades.json' else read(p)
    def effective_write(p,v):
        targets={ORIGINAL/'analysis.json':OUT/'analysis-effective.json',ORIGINAL/'agreement-audit.json':OUT/'agreement-effective.json'}
        assert p in targets;write(targets[p],v)
    analyzer.read=effective_read;analyzer.write=effective_write
    agreement.read=effective_read;agreement.write=effective_write
    with contextlib.redirect_stdout(io.StringIO()):analyzer.main();agreement.main()
    print('Original and separate effective analyses saved; original grades unchanged.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','execute','audit-analyze']);a=p.parse_args()
    {'freeze':freeze,'execute':execute,'audit-analyze':audit_and_analyze}[a.phase]()
