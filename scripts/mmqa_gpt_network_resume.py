"""Bounded recovery of exact no-output connection failures; no response resampling."""
import argparse
import json
from pathlib import Path
import threading
import time
import mmqa_gpt_http_resume as http

experiment=http.experiment
native=http.native
OUT=http.OUT
AMENDMENT=OUT/'protocol-amendment-bounded-network.json'
BASE_CALL=http.BASE_CALL
BASE_SUPPLEMENT=http.supplement
LOCK=threading.Lock()
ATTEMPTS=0
RETRIES=0
ERROR='Connection failed: error sending request'


def eligible(folder):
    assert not (folder/'validated.json').exists()
    assert experiment.load(folder/'failed.json')['error']=='CLI exit 1'
    events=[json.loads(s) for s in (folder/'stdout.jsonl').read_text().splitlines() if s.strip()]
    failed=[e for e in events if e.get('type')=='turn.failed']
    assert len(failed)==1 and failed[0]['error']['message']==ERROR
    assert not any(e.get('type')=='turn.completed' for e in events)
    for e in events:
        if e.get('type')=='error':assert e.get('message')==ERROR
        elif e.get('type','').startswith('item.'):
            item=e['item'];assert item['type']=='error' and item.get('message') in native.STARTUP_WARNINGS
        else:assert e.get('type') in ('thread.started','turn.started','turn.failed')


def archive(job):
    global RETRIES
    folder=OUT/'calls'/job;eligible(folder)
    with LOCK:
        prior=list((OUT/'network-retry-receipts').glob(job+'-r*.json'))
        assert len(prior)<2 and RETRIES<6, 'Bounded connection retry limit reached'
        number=len(prior)+1;RETRIES+=1
        target=OUT/'transport-attempt-archive'/f'{job}-connection-{number}'
        hashes=experiment.tree(folder);target.parent.mkdir(parents=True,exist_ok=True);folder.rename(target)
        experiment.write(OUT/'network-retry-receipts'/f'{job}-r{number}.json',{
            'job':job,'retry':number,'archive':str(target),'hashes':hashes,
            'request_sha256':hashes['request.json'],'model_content_received':False,
            'total_reserved_retries':RETRIES,'time':time.time()})
    return number


def call(job,workspace,prompt,reader=False):
    global ATTEMPTS
    while True:
        with LOCK:
            if not (OUT/'calls'/job/'started.json').exists():
                assert ATTEMPTS+5<288, 'Total cap includes initial five client reconnections'
                ATTEMPTS+=1
        try:return BASE_CALL(job,workspace,prompt,reader)
        except Exception:
            archive(job) # Raises immediately for model content, other errors, or exhausted cap.
            time.sleep(10)


def prepare():
    experiment.engine.verify();assert not AMENDMENT.exists()
    eligible(OUT/'calls/S05O2')
    assert all((f.parent/'validated.json').exists() or (f.parent/'failed.json').exists() for f in (OUT/'calls').glob('*/started.json'))
    index=experiment.load(OUT/'job-index/S05O2.json')
    assert experiment.tree(Path(index['workspace']))==index['input_hashes']
    experiment.write(AMENDMENT,{'code_sha256':experiment.sha(Path(__file__)),
        'https_amendment_sha256':experiment.sha(http.AMENDMENT),
        'rule':'Retry only exact Connection failed: error sending request with a failed turn and no agent, reasoning or tool item; preserve all failed traces and identical requests. Max2 per job, max6 total including the existing S05O2 failure. Never retry a received model output.',
        'total_benchmark_cap_including_known_client_retries':288,
        'timing':'After fixed first2 gate, before any coverage scoring; no model/prompt/ranking/budget changes.',
        'protocol_deviation':'Original no-retry policy amended for explicit bounded no-output network recovery; account every local attempt, plus5 prior client-reported reconnections. Not a claim about exact provider billing.'})
    archive('S05O2')
    source=OUT/'transport-blocks/S05O2.json';target=OUT/'resolved-transport-blocks/S05O2.json';source.rename(target)
    experiment.status({'status':'ready_to_resume','amendment':AMENDMENT.name,'max_connection_retries':6})
    print('Bounded network policy frozen; original failed trace preserved.',flush=True)


def supplement():
    receipts=list((OUT/'network-retry-receipts').glob('*.json'))
    for f in receipts:
        receipt=experiment.load(f)
        assert experiment.tree(Path(receipt['archive']))==receipt['hashes']
        assert experiment.sha(OUT/'calls'/receipt['job']/'request.json')==receipt['request_sha256']
    live=len(list((OUT/'calls').glob('*/started.json')))
    archived=len(list((OUT/'transport-attempt-archive').glob('*/started.json')))
    assert live+archived+5<=288
    experiment.write(OUT/'network-transport-audit.json',{'canonical_retry_accounting':True,
        'qualification_model_calls':2,'qualification_local_config_failures':1,
        'benchmark_cli_attempts':live+archived,'successful_model_response_receipts':len(list((OUT/'calls').glob('*/validated.json'))),
        'no_output_application_connection_retries':len(receipts),'initial_client_reported_reconnections':5,
        'total_accounted_benchmark_attempts':live+archived+5,'resampled_valid_responses':0,
        'note':'This audit supersedes the zero-retry/one-qualification fields in frozen base and initial HTTPS reports. All benchmark questions and available valid outputs retained; no response chosen by quality.'})
    BASE_SUPPLEMENT()


def resume():
    global ATTEMPTS,RETRIES
    amendment=experiment.load(AMENDMENT)
    assert experiment.sha(Path(__file__))==amendment['code_sha256']
    assert experiment.sha(http.AMENDMENT)==amendment['https_amendment_sha256']
    ATTEMPTS=len(list((OUT/'calls').glob('*/started.json')))+len(list((OUT/'transport-attempt-archive').glob('*/started.json')))
    RETRIES=len(list((OUT/'network-retry-receipts').glob('*.json')))
    http.capped_call=call;http.supplement=supplement
    http.resume()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','resume'])
    args=parser.parse_args();http.bind();globals()[args.command]()
