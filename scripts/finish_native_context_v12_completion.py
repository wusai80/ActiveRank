#!/usr/bin/env python3
"""Audit exact timeout replays and apply unchanged analysis separately."""
import argparse,contextlib,io,json,sys
from collections import Counter
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import read,write,sha,lockcheck
from scripts.native_context_v12_stage2 import OUT as ORIGINAL
from scripts.native_context_v12_grading_completion import OUT,eligible_jobs


def audit():
    for p in [ORIGINAL/'grade-lock.json',ORIGINAL/'completion-rule-lock.json',OUT/'input-lock.json',OUT/'source-lock.json',OUT/'completion-lock.json']:lockcheck(p)
    assert read(ORIGINAL/'execution-audit.json')['passed']
    orig=read(ORIGINAL/'grades.json');jobs=read(OUT/'jobs.json')
    assert jobs==eligible_jobs(read(ORIGINAL/'grading-preparation/jobs.json'),orig)
    assert {p.name for p in (OUT/'calls').iterdir()}=={j['name'] for j in jobs}
    from scripts import verify_native_context_v12_stage2 as verifier
    verifier.OUT=OUT
    summary,sessions,records=verifier.audit_jobs(jobs,read(ORIGINAL/'grading-preparation/packets.json'))
    old_sessions=set();ends=[]
    for folder in (ORIGINAL/'calls').iterdir():
        ends.append(datetime.fromisoformat(read(folder/'record.json')['ended_utc']))
        for line in (folder/'events.jsonl').read_text().splitlines():
            try:e=json.loads(line)
            except ValueError:continue
            if e.get('type')=='system' and e.get('subtype')=='init':old_sessions.add(e['session_id'])
    assert not old_sessions&sessions
    if records:assert max(ends)<min(datetime.fromisoformat(req['started_utc']) for req,r in records.values())
    eligibility=read(OUT/'eligibility.json');expected=dict(orig);provenance=read(OUT/'effective-provenance.json')
    for j in jobs:
        n=j['name'];req,r=records[n]
        assert orig[n]['status']=='failed' and orig[n]['error']=='timeout'
        assert req['job']==read(ORIGINAL/'calls'/n/'request.json')['job']
        assert eligibility[n]['original_record_sha256']==sha(ORIGINAL/'calls'/n/'record.json')
        assert eligibility[n]['original_request_sha256']==sha(ORIGINAL/'calls'/n/'request.json')
        if r['status']=='ok':expected[n]=r
    assert read(OUT/'completion-records.json')=={n:r for n,(_,r) in records.items()}
    effective=read(OUT/'grades-effective.json');assert effective==expected
    for n,r in effective.items():
        source=provenance[n]
        assert read(ROOT/source['path'])==r
        if source['source']=='timeout_completion':assert orig[n]['status']=='failed' and orig[n]['error']=='timeout'
        else:assert r==orig[n]
    result={'passed':True,'additional_requests':summary['request_count'],'completion':summary,
            'effective_grade_status_counts':dict(Counter(r['status'] for r in effective.values())),
            'exact_original_jobs_replayed':True,'all_original_valid_grades_unchanged':True,
            'no_session_reuse':True,'original_phase_intact':True,'new_answer_generation_requests':0,
            'benchmark_requests_including_both_grading_phases':236+480+48+len(jobs)}
    assert result['benchmark_requests_including_both_grading_phases']<=1008
    write(OUT/'execution-audit.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


def analyses():
    lockcheck(ORIGINAL/'grade-lock.json');lockcheck(ORIGINAL/'analysis-audit-source-lock.json')
    lockcheck(OUT/'completion-lock.json');assert read(OUT/'execution-audit.json')['passed']
    from scripts import analyze_native_context_v12_stage2 as analyzer
    from scripts import audit_native_context_v12_agreement as agreement
    # The originals use frozen first-attempt grades. No original analysis is overwritten.
    with contextlib.redirect_stdout(io.StringIO()):
        if not (ORIGINAL/'analysis.json').exists():analyzer.main()
        if not (ORIGINAL/'agreement-audit.json').exists():agreement.main()
    base_read=read
    def effective_read(path):
        return base_read(OUT/'grades-effective.json') if path==ORIGINAL/'grades.json' else base_read(path)
    def effective_write(path,value):
        targets={ORIGINAL/'analysis.json':OUT/'analysis-effective.json',ORIGINAL/'agreement-audit.json':OUT/'agreement-effective.json'}
        if path not in targets:raise ValueError('unexpected analysis write')
        write(targets[path],value)
    analyzer.read=effective_read;analyzer.write=effective_write
    agreement.read=effective_read;agreement.write=effective_write
    with contextlib.redirect_stdout(io.StringIO()):analyzer.main();agreement.main()
    result=read(OUT/'analysis-effective.json')
    print(json.dumps({j:{'self_vs_external_Q':r['primary_quality']['self_vs_external'],
        'native_increment':r['primary_quality']['native_increment_self_match'],
        'self_vs_bm25_Q':{m:r['primary_quality']['self_vs_baselines'][m]['bm25'] for m in ['pixels','ocr']}}
        for j,r in result['judges'].items()},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['audit','analyze']);a=p.parse_args()
    {'audit':audit,'analyze':analyses}[a.phase]()
