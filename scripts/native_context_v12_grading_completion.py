#!/usr/bin/env python3
"""Single grading-only completion attempt for frozen original timeouts."""
import argparse,json,os,signal,shutil,subprocess,sys,threading,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import read,write,sha,digest,now,lockcheck,check_answer
from scripts.native_context_v12_stage2 import OUT as ORIGINAL,client_check,access_error,FAMILIES,LIMITS,CREATE_LOCK
from scripts.native_context_v12_grading import grade_check
from activeprobe.native_cursor_v12 import image_receipt
from activeprobe.native_cursor_v12_normalized import validate_trace
OUT=ROOT/'outputs/native-context-v12-grading-completion'

def invoke(job,cap,packet=None):
    with LIMITS[job['model']]:return invoke_locked(job,cap,packet)


def invoke_locked(job,cap,packet=None):
    folder=OUT/'calls'/job['name']
    with CREATE_LOCK:
        if folder.exists():
            if read(folder/'request.json')['job']!=job:raise ValueError('changed request on resume')
            if (folder/'record.json').exists():return read(folder/'record.json')
            record={'status':'failed','fatal':False,'error':'incomplete_previously_submitted_request','ended_utc':now(),
                    'events_sha256':sha(folder/'events.jsonl') if (folder/'events.jsonl').exists() else None,'cost_usd':None}
            write(folder/'record.json',record);return record
        group='revise-' if job['kind']=='revision' else 'grade-'
        if len(list((OUT/'calls').glob(group+'*')))>=cap:raise ValueError('stage request cap')
        client_check()
        for r in job['expected_images']:
            if image_receipt(r['path'])!=r:raise ValueError('image changed before dispatch')
        folder.mkdir(parents=True)
        write(folder/'request.json',{'started_utc':now(),'job':job,'job_sha256':digest(job)})
    start=time.monotonic();timed_out=False
    with (folder/'events.jsonl').open('x') as stdout,(folder/'stderr.txt').open('x') as stderr:
        cmd=[str(Path(read(OUT/'config.json')['client_executable'])),'--print','--mode','ask','--model',job['model'],
             '--output-format','stream-json','--workspace',job['workspace'],'--trust',job['prompt']]
        p=subprocess.Popen(cmd,cwd=job['workspace'],stdout=stdout,stderr=stderr,start_new_session=True)
        try:code=p.wait(timeout=600)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait();code=None;timed_out=True
    raw=(folder/'events.jsonl').read_text();err=(folder/'stderr.txt').read_text()
    record={'status':'failed','fatal':False,'elapsed_seconds':time.monotonic()-start,'ended_utc':now(),
            'exit_code':code,'events_sha256':sha(folder/'events.jsonl'),'cost_usd':None}
    forbidden=access_error(raw,job['expected_images'])
    if forbidden:record.update(error=forbidden,fatal=True)
    elif code!=0:
        record['error']='timeout' if timed_out else 'client_exit'
        record['fatal']=any(t in err.lower() for t in ['unauthenticated','unauthorized','rate limit','rate_limit','429','quota','usage limit','authentication','insufficient credits','insufficient balance'])
    else:
        try:
            parsed=validate_trace(raw,job['expected_images'])
            if not parsed['model_label'].startswith(FAMILIES[job['model']]):raise ValueError('unexpected model family')
            if job['kind']=='revision':check_answer(parsed['value'],job['allowed_ids'])
            elif job['kind']=='grading':grade_check(parsed['value'],packet)
            else:raise ValueError('unknown task kind')
            record.update(status='ok',**parsed)
        except (ValueError,KeyError,TypeError) as e:
            record['error']=str(e)
            record['fatal']=any(t in str(e) for t in ['tool used','unexpected file','partial read','blob does not match','unexpected model family'])
    write(folder/'record.json',record);print(job['name'],record['status'],flush=True);return record


def batch(jobs,cap,packets=None):
    records={}
    for start in range(0,len(jobs),4):
        wave=jobs[start:start+4]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(invoke,j,cap,None if packets is None else packets[j['name'].split('-')[1]]) for j in wave]
            done=[f.result() for f in futures]
        records.update((j['name'],r) for j,r in zip(wave,done))
        if any(r.get('fatal') for r in done):raise RuntimeError('fatal request: no further wave submitted')
        print('completed',start+len(wave),'/',len(jobs),flush=True)
    return records


def eligible_jobs(jobs,grades):
    return [j for j in jobs if grades[j['name']]['status']=='failed' and grades[j['name']].get('error')=='timeout']


def freeze():
    lockcheck(ORIGINAL/'grade-lock.json');lockcheck(ORIGINAL/'source-lock.json');client_check()
    jobs=read(ORIGINAL/'grading-preparation/jobs.json');grades=read(ORIGINAL/'grades.json')
    eligible=eligible_jobs(jobs,grades)
    if len(eligible)>48:raise ValueError('completion request cap')
    OUT.mkdir(exist_ok=False)
    write(OUT/'jobs.json',eligible)
    write(OUT/'eligibility.json',{j['name']:{'original_request_sha256':sha(ORIGINAL/'calls'/j['name']/'request.json'),
        'original_record_sha256':sha(ORIGINAL/'calls'/j['name']/'record.json'),'eligibility':'failed timeout only'} for j in eligible})
    write(OUT/'config.json',{'prepared_utc':now(),'client_executable':read(ORIGINAL/'config.json')['client_executable'],
          'planned_additional_requests':len(eligible),'timeout_seconds':600,'attempts_per_original_timeout':1,
          'original_grade_lock_sha256':sha(ORIGINAL/'grade-lock.json'),'same_exact_jobs':True,'cost_usd':None})
    sources=['scripts/native_context_v12_grading_completion.py','docs/native-context-v12-grading-completion-amendment.md']
    for name in sources:
        p=OUT/'snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    write(OUT/'source-lock.json',{n:sha(ROOT/n) for n in sources})
    write(OUT/'input-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print('Frozen exact timeout-only completion jobs:',len(eligible),flush=True)


def execute():
    lockcheck(ORIGINAL/'grade-lock.json');lockcheck(ORIGINAL/'source-lock.json')
    lockcheck(OUT/'source-lock.json');lockcheck(OUT/'input-lock.json');client_check()
    jobs=read(OUT/'jobs.json');originals={j['name']:j for j in read(ORIGINAL/'grading-preparation/jobs.json')}
    grades=read(ORIGINAL/'grades.json')
    for j in jobs:
        assert j==originals[j['name']] and j['kind']=='grading'
        assert grades[j['name']]['status']=='failed' and grades[j['name']]['error']=='timeout'
    packets=read(ORIGINAL/'grading-preparation/packets.json')
    records=batch(jobs,len(jobs),packets)
    write(OUT/'completion-records.json',records)
    effective=dict(grades);provenance={n:{'source':'original','path':str((ORIGINAL/'calls'/n/'record.json').relative_to(ROOT))} for n in grades}
    for n,r in records.items():
        if r['status']=='ok':
            effective[n]=r;provenance[n]={'source':'timeout_completion','path':str((OUT/'calls'/n/'record.json').relative_to(ROOT)),
                                         'original_record_sha256':sha(ORIGINAL/'calls'/n/'record.json')}
    write(OUT/'grades-effective.json',effective);write(OUT/'effective-provenance.json',provenance)
    write(OUT/'completion-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print('Completion attempts:',len(jobs),'valid:',sum(r['status']=='ok' for r in records.values()),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['freeze','execute']);a=parser.parse_args()
    {'freeze':freeze,'execute':execute}[a.phase]()
