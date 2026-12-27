"""One reviewed retry after an output-free service routing failure."""
import inspect
import json
from pathlib import Path
import sys
import resume_fif100_20261207 as recovery
import resume_fif100_serial_20261207 as serial

OUT=recovery.OUT
REC=OUT/'recovery-20261208-06-routing'
load=recovery.load
transport=recovery.transport
JOB='P098-b30-002'


def probe():
    locks=recovery.verify_idle()
    assert not REC.exists(),'Recovery already attempted; review result before another attempt'
    REC.mkdir()
    folder=OUT/'calls'/JOB
    assert (folder/'failed.json').exists() and not (folder/'validated.json').exists()
    events=[json.loads(s) for s in (folder/'stdout.jsonl').read_text().splitlines() if s.strip()]
    assert any('workspace routing discovery failed' in json.dumps(e) for e in events)
    assert not any(e.get('type')=='turn.completed' or e.get('item',{}).get('type')=='agent_message' for e in events)
    transport.write(REC/'before.json',dict(
        authorization='Continue the already-authorized experiment; reviewed retry of transient routing failure with no generated output',
        successful_calls={str(p.relative_to(OUT)):transport.sha(p) for p in (OUT/'calls').glob('*/validated.json')},
        completed_results={p.name:transport.sha(p) for p in (OUT/'terminal').glob('*.json') if load(p)['status']=='complete'},
        protocol_sha256=transport.sha(OUT/'protocol.json')))
    destination=REC/'rejected-calls'/JOB;destination.parent.mkdir()
    folder.rename(destination)
    request=load(destination/'request.json');workspace=OUT/'inputs'/JOB
    assert transport.sha(workspace/'input.json')==request['input_sha256']
    for name,h in request['image_hashes'].items():assert transport.sha(workspace/name)==h
    transport.OUT=OUT
    try:
        result=transport.call(JOB,workspace,request['core_prompt'])
        assert load(folder/'request.json')==request
        transport.write(REC/'probe-result.json',dict(status='success',same_request=True,trace_sha256=result['trace_sha256']))
    except Exception as exc:
        transport.write(REC/'probe-result.json',dict(status='failed',error=str(exc),batch_not_restarted=True))
        raise
    finally:
        for f in locks:f.close()


def resume():
    locks=recovery.verify_idle()
    assert load(REC/'probe-result.json')['status']=='success'
    before=load(REC/'before.json')
    for name,h in before['successful_calls'].items():assert transport.sha(OUT/name)==h
    for name,h in before['completed_results'].items():assert transport.sha(OUT/'terminal'/name)==h
    terminal=OUT/'terminal/P098.json'
    assert load(terminal)['status'].startswith('transport_failed_without_retry')
    (REC/'failed-terminals').mkdir();terminal.rename(REC/'failed-terminals'/terminal.name)
    for name in ['pause-requested','supervisor.pid','exit-status','status.json']:
        p=OUT/name
        if p.exists():p.rename(REC/name)
    transport.write(REC/'resume-ready.json',dict(completed_preserved=2+len(before['completed_results']),
        probe_reused=True,frozen_protocol_unchanged=True,concurrency=1,spacing_seconds=45))
    for f in locks:f.close()
    namespace=dict(serial.__dict__)
    namespace['REC']=REC
    namespace['__file__']=str(Path(__file__).with_name('resume_fif100_network_20261208.py'))
    exec(inspect.getsource(serial.launch),namespace)
    namespace['launch']()


if __name__=='__main__':{'probe':probe,'resume':resume}[sys.argv[1]]()
