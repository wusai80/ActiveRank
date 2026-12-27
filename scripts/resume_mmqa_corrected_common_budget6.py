"""Explicitly resume three empty pre-TLS failures, without repeating model outcomes."""
import json
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import mmqa_corrected_common_budget6 as a

JOBS=('44bb9a988a56940a4629','529dc6e3b1334fa1660b','47838c603d9b18391b6a')
ERROR='Error: [aborted] Client network socket disconnected before secure TLS connection was established'


def bounded_batch(items,fn):
    pending=iter(items);failure=None
    with ThreadPoolExecutor(max_workers=3) as pool:
        active={}
        def submit():
            item=next(pending,None)
            if item is not None:active[pool.submit(fn,item)]=item
        for _ in range(3):submit()
        while active:
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                active.pop(future)
                try:future.result()
                except Exception as ex:failure=failure or ex
            if not failure:
                for _ in done:submit()
    if failure:raise failure


def main():
    a.bind();e=a.e;e.verify();records={}
    for job in JOBS:
        folder=a.OUT/'calls'/job
        assert (folder/'failed.json').exists() and not (folder/'validated.json').exists()
        assert (folder/'stdout.jsonl').read_bytes()==b''
        assert (folder/'stderr.txt').read_text().strip()==ERROR
        assert not (a.OUT/'failed-attempts'/job).exists()
        records[job]={p.name:e.sha(p) for p in folder.iterdir()}
    amendment={'reason':'Three CLI connections aborted before TLS; empty event streams, no observable model output. Original run stopped and drained. Explicit technical retry only, not automatic outcome retries.',
        'failed_empty_attempts':records,'retries_per_listed_job':1,'other_retries':0,
        'concurrency_from':6,'concurrency_to':3,'max_total_started_attempts_including_failures':64,
        'preserve_all_completed_decisions':True,'inputs_prompts_scoring_unchanged':True,
        'resume_script_sha256':e.sha(__file__)}
    a.save(a.OUT/'protocol-amendment-pre-tls-resume.json',amendment)
    for job in JOBS:
        target=a.OUT/'failed-attempts'/job;target.parent.mkdir(parents=True,exist_ok=True)
        (a.OUT/'calls'/job).rename(target)
    original=e.transport.call
    def capped_call(job,workspace,prompt,reader=False):
        if not (a.OUT/'calls'/job/'validated.json').exists():
            count=len(list((a.OUT/'calls').glob('*/started.json')))+len(JOBS)
            # Concurrency3 can have up to2 additional starts after this check.
            assert count+3<=64,'Conservative total attempt cap reached'
        return original(job,workspace,prompt,reader)
    e.transport.call=capped_call;e.batch=bounded_batch
    a.run()


if __name__=='__main__':main()
