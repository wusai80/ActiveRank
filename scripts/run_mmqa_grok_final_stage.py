"""Run only the final independent GG jobs within the already-used global cap4."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import mmqa_grok_paired35_b12 as run


def main():
    run.verify()
    amendment=run.load(run.OUT/'execution-amendment-02.json')
    assert amendment['runner_sha256']==run.sha(__file__)
    assert amendment['maximum_global_concurrency']==4
    assert not list((run.OUT/'transport-blocks').glob('*.json'))
    jobs=[run.load(f) for f in sorted((run.OUT/'job-index').glob('*.json'))]
    for j in jobs:
        if j['phase']!='GG':
            assert any((run.OUT/s/f"{j['job']}.json").exists() for s in ('validated','failures')),'Prior phase not terminal'
    todo=[j for j in jobs if j['phase']=='GG']
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(todo),4):
            if run.STOP.is_set():break
            for f in as_completed([pool.submit(run.run_one,j) for j in todo[start:start+4]]):f.result()
    print(json.dumps({'phase':'GG','valid':len(list((run.OUT/'validated').glob('*GG.json'))),
        'contract_failures':len(list((run.OUT/'failures').glob('*GG.json'))),
        'transport_blocks':len(list((run.OUT/'transport-blocks').glob('*.json')))}),flush=True)


if __name__=='__main__':main()
