"""Resume with SSH multiplexing; retry only idempotent transfer/directory operations."""
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time

import resume_fif100_20261207 as recovery
import resume_fif100_serial_20261207 as serial

OUT=recovery.OUT
REC=OUT/'recovery-20261208-05-multiplex'
HERE=Path(__file__).resolve()


def worker(index):
    original_run=subprocess.run
    def resilient_run(*args,**kwargs):
        command=args[0] if args else kwargs.get('args')
        remote=isinstance(command,(list,tuple)) and bool(command) and command[0] in ('ssh','scp')
        retryable=False
        if remote:
            retryable=command[0]=='scp' or 'mkdir -p' in ' '.join(command[1:])
            options=['-o','ControlMaster=auto','-o','ControlPersist=600',
                     '-o','ControlPath=/tmp/fif-b30-%C','-o','ConnectTimeout=20']
            command=[command[0],*options,*command[1:]]
            if args:args=(command,*args[1:])
            else:kwargs['args']=command
        for attempt in range(3):
            try:return original_run(*args,**kwargs)
            except subprocess.CalledProcessError as exc:
                if not retryable or exc.returncode!=255 or attempt==2:raise
                event=dict(kind='idempotent_remote_retry',attempt=attempt+1,returncode=255,unix=time.time())
                with (OUT/'scp-recovery-events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                time.sleep([5,15][attempt])
    subprocess.run=resilient_run
    serial.serial_worker(index)


def supervise():
    namespace=dict(serial.__dict__)
    namespace['__file__']=str(HERE)
    exec(inspect.getsource(serial.supervise),namespace)
    namespace['supervise']()


def resume():
    locks=recovery.verify_idle()
    assert not REC.exists()
    assert not list((OUT/'calls').glob('*/failed.json'))
    assert all((p.parent/'validated.json').exists() for p in (OUT/'calls').glob('*/started.json'))
    terminal=list((OUT/'terminal').glob('*.json'))
    assert all(recovery.load(p)['status']=='complete' for p in terminal)
    REC.mkdir()
    recovery.transport.write(REC/'resume-manifest.json',dict(
        completed_preserved=2+len(terminal),valid_calls_preserved=len(list((OUT/'calls').glob('*/validated.json'))),
        terminal_hashes={p.name:recovery.transport.sha(p) for p in terminal},
        protocol_sha256=recovery.transport.sha(OUT/'protocol.json'),
        modification='Scheduling remains serial/45seconds; reuse SSH connections; at most2 retries for idempotent SCP/mkdir exit255 only, delay5/15seconds. No encoder or LLM retries.',
        resume_script_sha256=recovery.transport.sha(HERE)))
    for name in ['pause-requested','supervisor.pid','exit-status','status.json']:
        p=OUT/name
        if p.exists():p.rename(REC/name)
    for f in locks:f.close()
    with (OUT/'supervisor.log').open('a') as log:
        process=subprocess.Popen(['/usr/bin/caffeinate','-i',sys.executable,'-u',str(HERE),'supervise'],
            cwd=recovery.ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (OUT/'supervisor.pid').write_text(str(process.pid))
    print(json.dumps(dict(launched=True,pid=process.pid,completed=2+len(terminal),concurrency=1,spacing_seconds=45)))


if __name__=='__main__':
    action=sys.argv[1]
    if action=='resume':resume()
    elif action=='supervise':supervise()
    elif action=='worker':worker(int(sys.argv[2]))
