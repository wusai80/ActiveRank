"""User-requested retry of quota-rejected calls, with immutable failure archives.

Does not modify frozen inference code, prompts, selection parameters, or successes.
"""
import fcntl
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import mmqa_gpt_native_transport as transport
import run_fif100 as batch

OUT=batch.OUT
REC=OUT/'recovery-20261207-01'
load=batch.load


def verify_idle():
    handles=[]
    for name in ['supervisor.lock','worker-0.lock','worker-1.lock']:
        f=(OUT/name).open('a')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        handles.append(f)
    p=load(OUT/'protocol.json')
    for name,digest in p['hashes'].items():assert transport.sha(ROOT/name)==digest,name
    return handles


def archive_rejected(job):
    src=OUT/'calls'/job
    assert not (src/'validated.json').exists(), 'Never move a successful call'
    assert (src/'failed.json').exists()
    events=[json.loads(s) for s in (src/'stdout.jsonl').read_text().splitlines() if s.strip()]
    assert any('out of credits' in json.dumps(e).lower() for e in events)
    assert not any(e.get('type')=='turn.completed' for e in events)
    assert not any(e.get('item',{}).get('type')=='agent_message' for e in events)
    destination=REC/'rejected-calls'/job
    destination.parent.mkdir(parents=True,exist_ok=True)
    assert not destination.exists()
    src.rename(destination)
    return load(destination/'request.json')


def probe():
    locks=verify_idle()
    assert not REC.exists(), 'Recovery already attempted; inspect its state before retrying'
    REC.mkdir()
    successful={str(p.relative_to(OUT)):transport.sha(p) for p in (OUT/'calls').glob('*/validated.json')}
    completed={p.name:transport.sha(p) for p in (OUT/'terminal').glob('*.json') if load(p)['status']=='complete'}
    transport.write(REC/'before.json',dict(authorization='User explicitly requested continuation on20261207',
        successful_calls=successful,completed_results=completed,protocol_sha256=transport.sha(OUT/'protocol.json'),
        policy='One explicit retry of an output-free quota rejection; keep original attempt; no semantic retries.'))
    request=archive_rejected('P043-b30-002')
    workspace=OUT/'inputs/P043-b30-002'
    assert transport.sha(workspace/'input.json')==request['input_sha256']
    for name,digest in request['image_hashes'].items():assert transport.sha(workspace/name)==digest
    transport.OUT=OUT
    try:
        result=transport.call('P043-b30-002',workspace,request['core_prompt'])
        current=load(OUT/'calls/P043-b30-002/request.json')
        assert current==request,'Retry request differs from rejected request'
        transport.write(REC/'probe-result.json',dict(status='success',trace_sha256=result['trace_sha256'],same_request=True))
    except Exception as exc:
        transport.write(REC/'probe-result.json',dict(status='failed',error=str(exc),batch_not_restarted=True))
        raise
    finally:
        for f in locks:f.close()


def resume():
    locks=verify_idle()
    assert load(REC/'probe-result.json')['status']=='success'
    before=load(REC/'before.json')
    for name,h in before['successful_calls'].items():assert transport.sha(OUT/name)==h
    for name,h in before['completed_results'].items():assert transport.sha(OUT/'terminal'/name)==h
    archive_rejected('P048-b30-002')
    for index in [43,48]:
        p=OUT/'terminal'/f'P{index:03}.json'
        assert load(p)['status'].startswith('transport_failed_without_retry')
        destination=REC/'failed-terminals'/p.name;destination.parent.mkdir(exist_ok=True)
        p.rename(destination)
    for name in ['pause-requested','supervisor.pid','exit-status','status.json']:
        p=OUT/name
        if p.exists():p.rename(REC/name)
    transport.write(REC/'resume-ready.json',dict(completed_preserved=44,remaining=56,
        probe_call_reused=True,failed_question_plans_reused=True,frozen_protocol_unchanged=True))
    for f in locks:f.close()
    batch.launch()


if __name__=='__main__':
    {'probe':probe,'resume':resume}[sys.argv[1]]()
