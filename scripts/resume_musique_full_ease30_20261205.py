"""Manually audited transport recovery, with ORIGINAL90 total-attempt ceiling.

No prompts, inputs, algorithm, model, effort, or semantic outputs are revised.
Two verified no-output network failures are archived intact, not silently retried.
Provider-side token consumption for the failed requests remains unknown.
"""
import json
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent),'/private/tmp/activerank-wide-eval-deps-20261124']
import run_musique_full_ease30_20261204 as run

FAILED=('M27P','M28N')
BASE_VERIFY=run.verify


def audit_archive():
    p=BASE_VERIFY();items={}
    for job in FAILED:
        source=run.OUT/'calls'/job;dest=run.OUT/'transport-failure-archive'/job
        folder=dest if dest.exists() else source
        assert not (folder/'validated.json').exists()
        events=[json.loads(x) for x in (folder/'stdout.jsonl').read_text().splitlines() if x.strip()]
        assert not any(e.get('type')=='turn.completed' for e in events)
        assert any(e.get('type')=='turn.failed' and 'network error: error decoding response body' in e['error']['message'] for e in events)
        for e in events:
            if e.get('type','').startswith('item.'):
                assert e['type']=='item.completed' and e['item']['type']=='error'
                assert e['item']['message'] in run.native.STARTUP_WARNINGS
            else:assert e['type'] in ('thread.started','turn.started','error','turn.failed')
        request=run.load(folder/'request.json');workspace=run.OUT/'inputs'/job
        assert request['input_sha256']==run.sha(workspace/'input.json')
        assert request['model']==p['model'] and request['effort']==p['effort']
        items[job]=dict(files={f.name:run.sha(f) for f in folder.iterdir() if f.is_file()},
                        no_model_output_observed=True,failed_request_usage_unknown=True)
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True);source.rename(dest)
    amendment=dict(original_protocol_sha256=run.sha(run.OUT/'protocol.json'),
        recovery_script_sha256=run.sha(Path(__file__)),failures=items,
        action='One manually audited retry per listed job; no general automatic retry enabled; serial resume.',
        total_attempt_limit=90,active_call_limit=88,
        immutable='Original prompts, model, effort, evidence bytes, sample, ranking, source quotas and algorithms.',
        usage='Archived requests returned no model output or token receipt; their provider-side usage is unknown, not zero.')
    run.save(run.OUT/'transport-recovery-20261205.json',amendment)
    return amendment


def verified_budget():
    p=BASE_VERIFY();a=run.load(run.OUT/'transport-recovery-20261205.json')
    assert run.sha(run.OUT/'protocol.json')==a['original_protocol_sha256']
    assert run.sha(Path(__file__))==a['recovery_script_sha256']
    for job,item in a['failures'].items():
        for name,h in item['files'].items():assert run.sha(run.OUT/'transport-failure-archive'/job/name)==h
    archived=len(list((run.OUT/'transport-failure-archive').glob('*/started.json')))
    assert archived==2
    assert archived+len(list((run.OUT/'calls').glob('*/started.json')))<=90
    p['max_calls']=90-archived
    return p


if __name__=='__main__':
    audit_archive();run.verify=verified_budget
    try:
        run.run(workers=1)
        for job in FAILED:
            old=run.load(run.OUT/'transport-failure-archive'/job/'request.json')
            new=run.load(run.OUT/'calls'/job/'request.json')
            assert old==new,job
        verified_budget()
    except Exception as e:
        run.status('blocked',error=repr(e),recovery='manual verified-no-output retry; no further automatic retries')
        raise
