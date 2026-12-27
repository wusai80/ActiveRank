"""Reviewed recovery from output-free HTTP429 failures; schedule-only changes."""
import fcntl
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time

import resume_fif100_20261207 as recovery

batch=recovery.batch
OUT=recovery.OUT
REC=OUT/'recovery-20261207-02-429'
recovery.REC=REC

# Reuse the same audited archival procedure, restricting this recovery to429.
source=inspect.getsource(recovery.archive_rejected).replace("'out of credits'", "'429 too many requests'")
exec(source,recovery.__dict__)
source=inspect.getsource(recovery.probe).replace('P043-b30-002','P043-b30-005').replace('quota rejection','HTTP429 rejection')
exec(source,recovery.__dict__)
source=inspect.getsource(recovery.resume).replace('P048-b30-002','P048-b30-004')
exec(source,recovery.__dict__)


def serial_worker(index):
    source=inspect.getsource(batch.worker)
    before='time.sleep(max(0,10-(time.time()-previous)))'
    assert source.count(before)==1
    source=source.replace(before,'time.sleep(max(0,45-(time.time()-previous)))')
    namespace=dict(batch.__dict__)
    exec(source,namespace)
    namespace['worker'](index)


def supervise():
    with (OUT/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for index in range(2):
            with (OUT/f'worker-{index}.log').open('a') as log:
                process=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'worker',str(index)],
                    cwd=batch.ROOT,stdout=log,stderr=subprocess.STDOUT)
                while process.poll() is None:
                    batch.status('running_serial_45s',[process])
                    time.sleep(5)
            if process.returncode:
                (OUT/'pause-requested').touch()
                batch.status('paused_on_error',[process])
                (OUT/'exit-status').write_text(str(process.returncode))
                return
        state=batch.status('retrieval_complete')
        assert state['completed']==100
        (OUT/'exit-status').write_text('0')


def launch():
    assert not (OUT/'supervisor.pid').exists()
    recovery.transport.write(REC/'scheduling-amendment.json',dict(
        concurrent_workers=1,minimum_call_start_spacing_seconds=45,
        partition_execution='Original worker0 partition, then original worker1 partition',
        changes='Scheduling only; frozen model, prompts, B30, initial10 and iteration caps unchanged',
        resume_script_sha256=recovery.transport.sha(Path(__file__))))
    (OUT/'last-request-time').write_text(str(time.time()))
    with (OUT/'supervisor.log').open('a') as log:
        p=subprocess.Popen(['/usr/bin/caffeinate','-i',sys.executable,'-u',str(Path(__file__)),'supervise'],
            cwd=batch.ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (OUT/'supervisor.pid').write_text(str(p.pid))
    print(json.dumps(dict(launched=True,pid=p.pid,concurrency=1,spacing_seconds=45)))


if __name__=='__main__':
    action=sys.argv[1]
    if action=='probe':recovery.probe()
    elif action=='resume':
        batch.launch=launch
        recovery.resume()
    elif action=='worker':serial_worker(int(sys.argv[2]))
    elif action=='supervise':supervise()
