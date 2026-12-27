"""One transparent recovery of the locked-filter validation network failure."""
import argparse
import json
from pathlib import Path
import time

import mmqa_locked_filter_transfer10 as experiment

OUT = experiment.OUT
JOB = 'S31N'
AMENDMENT = OUT / 'protocol-amendment-resume-one.json'
ARCHIVE = OUT / 'transport-attempt-archive' / (JOB + '-original')
ERROR = 'stream disconnected before completion: Transport error: network error: error decoding response body'
BASE_CALL = experiment.native.call


def eligible(folder):
    assert not (folder / 'validated.json').exists(), 'Never resample a valid output'
    assert experiment.load(folder / 'failed.json')['error'] == 'CLI exit 1'
    events = [json.loads(s) for s in (folder / 'stdout.jsonl').read_text().splitlines() if s.strip()]
    assert sum(e.get('type') == 'turn.failed' for e in events) == 1
    for e in events:
        kind = e.get('type')
        if kind == 'error':
            assert e['message'] == ERROR
        elif kind == 'turn.failed':
            assert e['error']['message'] == ERROR
        elif kind == 'item.completed':
            assert e['item']['type'] == 'error'
            assert e['item']['message'] in experiment.native.STARTUP_WARNINGS
        else:
            assert kind in ('thread.started', 'turn.started'), 'Model content or unexpected event exists'


def prepare():
    assert not AMENDMENT.exists() and not ARCHIVE.exists()
    folder = OUT / 'calls' / JOB
    eligible(folder)
    for f in (OUT / 'calls').glob('*/started.json'):
        assert (f.parent / 'validated.json').exists() or (f.parent / 'failed.json').exists()
    protocol = experiment.load(OUT / 'protocol.json')
    for name, digest in protocol['input_hashes'].items():
        assert experiment.sha(Path(name)) == digest
    index = experiment.load(OUT / 'job-index' / (JOB + '.json'))
    assert experiment.tree(Path(index['workspace'])) == index['input_hashes']
    experiment.write(AMENDMENT, dict(
        authorization='Continue the user-authorized frozen-threshold validation; one-time no-output transport recovery disclosed in the progress update.',
        job=JOB, code_sha256=experiment.sha(Path(__file__)),
        original_protocol_sha256=experiment.sha(OUT / 'protocol.json'),
        original_failure_hashes=experiment.tree(folder), archive=str(ARCHIVE),
        preserved_valid_response_hashes={str(f.relative_to(OUT)): experiment.sha(f)
            for f in (OUT / 'calls').glob('*/validated.json')},
        original_model_content_received=False, additional_recovery_attempts=1,
        total_attempt_cap_including_archived=protocol['max_new_calls'] + 1,
        automatic_retries_after_recovery=0, created_unix=time.time(),
        change='Retry only the pinned failed request once using identical model, prompt, input and images; resume remaining questions. Preserve all prior results and the failed trace. Stop on any further transport failure.',
        known_outcomes='No current10 validation outcomes scored. Thresholds, rankings, prompts and assigned questions unchanged. Up to14 valid inference requests plus the preserved no-output failed attempt; total CLI attempts capped15.'))
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(ARCHIVE)
    experiment.status('ready_to_resume', initials_ready=4, valid_new_calls=2, recovery_job=JOB)


def call(job, workspace, prompt, reader=False):
    amendment = experiment.load(AMENDMENT)
    live = list((OUT / 'calls').glob('*/started.json'))
    archived = list((OUT / 'transport-attempt-archive').glob('*/started.json'))
    if not (OUT / 'calls' / job / 'started.json').exists():
        assert len(live) + len(archived) < amendment['total_attempt_cap_including_archived']
    if job == JOB:
        request = experiment.load(ARCHIVE / 'request.json')
        raw = (workspace / 'input.json').read_text()
        data = json.loads(raw)
        names = [r['file'] for r in data['images']]
        assert request['input_text'] == raw and request['core_prompt'] == prompt
        assert request['input_sha256'] == experiment.sha(workspace / 'input.json')
        assert request['attachment_order'] == names
        assert request['image_hashes'] == {n: experiment.sha(workspace / n) for n in names}
        assert request['command'] == experiment.native.command(workspace, [workspace / n for n in names])
    result = BASE_CALL(job, workspace, prompt, reader)
    if job == JOB:
        assert experiment.sha(OUT / 'calls' / job / 'request.json') == experiment.sha(ARCHIVE / 'request.json')
    return result


def resume():
    amendment = experiment.load(AMENDMENT)
    assert experiment.sha(Path(__file__)) == amendment['code_sha256']
    assert experiment.sha(OUT / 'protocol.json') == amendment['original_protocol_sha256']
    assert experiment.tree(ARCHIVE) == amendment['original_failure_hashes']
    eligible(ARCHIVE)
    for name, digest in amendment['preserved_valid_response_hashes'].items():
        assert experiment.sha(OUT / name) == digest
    experiment.native.call = call
    experiment.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'resume'])
    args = parser.parse_args()
    experiment.bind()
    globals()[args.command]()
