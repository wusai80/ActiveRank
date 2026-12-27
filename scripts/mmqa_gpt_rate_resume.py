"""One recorded HTTP429 recovery after ten minutes; no quota or account bypass."""
import argparse
import json
from pathlib import Path
import re
import time
import mmqa_gpt_stream_resume as stream

network = stream.network
experiment = stream.experiment
OUT = stream.OUT
AMENDMENT = OUT / 'protocol-amendment-single429.json'
JOB = 'S27O2'


def prepare():
    experiment.engine.verify()
    folder = OUT / 'calls' / JOB
    assert not AMENDMENT.exists() and not (folder / 'validated.json').exists()
    failure = experiment.load(folder / 'failed.json')
    started = experiment.load(folder / 'started.json')
    assert failure['error'] == 'CLI exit 1'
    ended = started['started_unix'] + failure['wall_seconds']
    assert time.time() - ended >= 600, 'Wait at least ten minutes after rate limiting'
    events = [json.loads(s) for s in (folder / 'stdout.jsonl').read_text().splitlines() if s.strip()]
    errors = [e['error']['message'] for e in events if e['type'] == 'turn.failed']
    assert len(errors) == 1 and re.fullmatch(r'exceeded retry limit, last status: 429 Too Many Requests, request id: [a-f0-9-]+', errors[0])
    begun = False
    for event in events:
        kind = event['type']
        if kind == 'turn.started':
            begun = True
        if kind == 'error':
            assert event['message'] == errors[0]
        elif kind.startswith('item.'):
            assert not begun and kind == 'item.completed'
            assert event['item']['type'] == 'error' and event['item']['message'] in network.native.STARTUP_WARNINGS
        else:
            assert kind in ('thread.started', 'turn.started', 'turn.failed')
    index = experiment.load(OUT / 'job-index' / (JOB + '.json'))
    assert experiment.tree(Path(index['workspace'])) == index['input_hashes']
    target = OUT / 'transport-attempt-archive' / (JOB + '-http429')
    experiment.write(AMENDMENT, {
        'code_sha256': experiment.sha(Path(__file__)), 'job': JOB,
        'stream_amendment_sha256': experiment.sha(stream.AMENDMENT),
        'archive': str(target), 'hashes': experiment.tree(folder),
        'failed_request_sha256': experiment.sha(folder / 'request.json'),
        'failed_at': ended, 'cooldown_seconds': 600,
        'allowance': 'One manual resumption of this exact no-output429 request after cooldown. No automatic429 loop, account change, provider change or quota bypass.',
        'limits': 'Existing six network retries remain exhausted; overall attempt cap288 unchanged. This explicitly adds one rate-limit recovery outside that network-error allowance.',
        'model_content_received': False, 'algorithm_and_inputs_unchanged': True,
    })
    folder.rename(target)
    (OUT / 'transport-blocks' / (JOB + '.json')).rename(OUT / 'resolved-transport-blocks' / (JOB + '-http429.json'))
    experiment.status({'status': 'ready_to_resume', 'amendment': AMENDMENT.name})
    print('One429 recovery prepared after ten-minute cooldown; original trace retained.', flush=True)


def resume():
    a = experiment.load(AMENDMENT)
    assert experiment.sha(Path(__file__)) == a['code_sha256']
    assert experiment.sha(stream.AMENDMENT) == a['stream_amendment_sha256']
    assert experiment.tree(Path(a['archive'])) == a['hashes']
    assert time.time() - a['failed_at'] >= a['cooldown_seconds']
    stream.resume()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'resume'])
    args = parser.parse_args()
    network.http.bind()
    network.eligible = stream.eligible
    globals()[args.command]()
