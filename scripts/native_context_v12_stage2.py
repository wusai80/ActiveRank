#!/usr/bin/env python3
"""Execute already frozen revisions and subsequent blind grading; no resubmission."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,os,signal,shutil,subprocess,sys,threading,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import OUT as PHASE1,MODELS,JUDGES,read,write,sha,digest,now,lockcheck,check_answer
from scripts.native_context_v12_revision_prepare import DEST as PREP
from activeprobe.native_cursor_v12 import image_receipt
from activeprobe.native_cursor_v12_normalized import validate_trace,MANIFEST
from scripts.native_context_v12_grading import grade_check,prepare as prepare_grading
OUT=ROOT/'outputs/native-context-v12-stage2'
LIMITS={m:threading.Semaphore(2) for m in list(MODELS.values())+list(JUDGES.values())}
CREATE_LOCK=threading.Lock()
FAMILIES={MODELS['A']:'Grok 4.7',MODELS['B']:'Claude Opus 5.5',JUDGES['J1']:'GPT-5.6 Sol',JUDGES['J2']:'Gemini 4 Carbon'}


def client_check():
    config=read(OUT/'config.json');executable=Path(config['client_executable'])
    if Path(shutil.which('agent')).resolve()!=executable:raise ValueError('client executable changed')
    for name,h in read(MANIFEST)['client_files'].items():
        if sha(Path(name))!=h:raise ValueError('client build changed')


def access_error(raw,images):
    """Detect forbidden access even if a request exits before a complete result."""
    allowed={r['path'] for r in images}
    for line in raw.splitlines():
        try:e=json.loads(line)
        except ValueError:continue # malformed output is rejected by complete trace validation
        if e.get('type')!='tool_call':continue
        call=e.get('tool_call',{});kinds=[k for k in call if k.endswith('ToolCall')]
        if kinds!=['readToolCall']:return 'non-image-read tool used'
        args=call['readToolCall'].get('args',{})
        if set(args)!={'path'} or args['path'] not in allowed:return 'unexpected file or partial read'
    return None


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
        try:code=p.wait(timeout=240)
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


def freeze():
    for name,h in read(PHASE1/'seal.json')['artifact_files'].items():
        if sha(ROOT/name)!=h:raise ValueError('phase-one seal mismatch')
    lockcheck(PREP/'input-lock.json');assert read(PREP/'audit.json')['passed']
    jobs=read(PREP/'jobs.json');assert len(jobs)==480
    OUT.mkdir(exist_ok=False)
    write(OUT/'config.json',{'prepared_utc':now(),'client_executable':str(Path(shutil.which('agent')).resolve()),
          'client_version':subprocess.check_output(['agent','--version'],text=True).strip(),'revisions':480,'grading_cap':48,
          'max_concurrent':4,'max_concurrent_per_model':2,'timeout_seconds':240,'retries':0,
          'phase1_seal_sha256':sha(PHASE1/'seal.json'),'revision_inputs_sha256':sha(PREP/'input-lock.json'),'cost_usd':None})
    sources=['scripts/native_context_v12_stage2.py','scripts/native_context_v12_grading.py',
             'activeprobe/native_cursor_v12_normalized.py','activeprobe/native_cursor_v12.py',
             'scripts/native_context_v12_run.py','docs/native-context-v12-stage2-protocol.md']
    for name in sources:
        target=OUT/'snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    write(OUT/'source-lock.json',{n:sha(ROOT/n) for n in sources})
    write(OUT/'input-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    client_check();print('Frozen 480 revision requests and at most 48 blind grading requests.')


def answers():
    jobs=read(PREP/'jobs.json');records=batch(jobs,480)
    values=[{'name':j['name'],'status':records[j['name']]['status'],'answer':records[j['name']].get('value'),
             'record':'calls/'+j['name']+'/record.json'} for j in jobs]
    write(OUT/'answers.json',values)
    write(OUT/'answer-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print('Revision outcomes frozen:',sum(a['status']=='ok' for a in values),'/480 valid.',flush=True)


def grades():
    lockcheck(OUT/'answer-lock.json');dest=OUT/'grading-preparation'
    jobs=read(dest/'jobs.json') if dest.exists() else prepare_grading(OUT)
    lockcheck(dest/'input-lock.json');packets=read(dest/'packets.json')
    records=batch(jobs,48,packets)
    write(OUT/'grades.json',{j['name']:records[j['name']] for j in jobs})
    write(OUT/'grade-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print('Independent grading frozen:',sum(r['status']=='ok' for r in records.values()),'/48 valid.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['freeze','answers','grades']);a=parser.parse_args()
    if a.phase!='freeze':
        lockcheck(OUT/'input-lock.json');lockcheck(OUT/'source-lock.json');lockcheck(PREP/'input-lock.json');client_check()
    {'freeze':freeze,'answers':answers,'grades':grades}[a.phase]()
