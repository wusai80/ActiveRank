"""Operational-only concurrency amendment; preserve frozen inference and scoring."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import time
import mmqa_text_image_budget as e


def main():
    protocol = e.verify()
    amendment = e.load(e.OUT/'protocol-amendment-concurrency.json')
    assert amendment['runner_sha256'] == e.sha(__file__)
    assert amendment['protocol_sha256'] == e.sha(e.OUT/'protocol.json')
    jobs = e.load(e.OUT/'jobs.json')
    # Old driver must have drained all in-flight work before this driver starts.
    for job in jobs:
        call_dir = e.OUT/'calls'/job['job_id']
        if (call_dir/'started.json').exists():
            assert (e.OUT/'decisions'/f"{job['qid']}.json").exists(), 'Unfinished old call; do not redispatch'
    pending_jobs = iter([j for j in jobs if not (e.OUT/'decisions'/f"{j['qid']}.json").exists()])
    e.transport.OUT = e.OUT
    status = e.OUT/'status.json'
    def mark(phase, **extra):
        status.write_text(json.dumps({'phase': phase, 'time': time.time(), 'concurrency': 8, **extra})+'\n')
    mark('running')
    failure = None
    with ThreadPoolExecutor(max_workers=8) as pool:
        active = {}
        def dispatch():
            job = next(pending_jobs, None)
            if job:
                active[pool.submit(e.call, job)] = job
        for _ in range(8):
            dispatch()
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                job = active.pop(future)
                try:
                    future.result()
                except Exception as exc:
                    failure = failure or (job['job_id'], str(exc))
            if failure is None:
                for _ in done:
                    dispatch()
    if failure:
        mark('stopped', failed_job=failure[0], error=failure[1])
        raise RuntimeError(failure)
    e.verify()
    e.evaluate(protocol)
    mark('complete')
    e.save(e.OUT/'manifest.json', {str(p.relative_to(e.OUT)): e.sha(p) for p in e.OUT.rglob('*') if p.is_file()})


if __name__ == '__main__':
    main()
