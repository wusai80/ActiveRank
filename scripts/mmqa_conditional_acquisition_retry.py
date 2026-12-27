"""One documented identical-input retry after a no-output transport failure."""
import json
import time
from pathlib import Path
import mmqa_conditional_acquisition_pilot as pilot


def main():
    out = pilot.OUT
    folder = out / 'calls/S22'
    archive = out / 'transport-failure-archive/S22'
    amendment = out / 'protocol-amendment-one-transport-retry.json'
    if not amendment.exists():
        assert not (folder / 'validated.json').exists()
        events = [json.loads(line) for line in (folder / 'stdout.jsonl').read_text().splitlines() if line.strip()]
        assert any(e.get('type') == 'turn.failed' for e in events)
        for e in events:
            if e.get('type') in ('error', 'turn.failed'):
                message = e.get('message') or e['error']['message']
                assert message == 'Connection failed: error sending request'
            elif e.get('type', '').startswith('item.'):
                assert e['item']['type'] == 'error' and e['item']['message'] in pilot.native.STARTUP_WARNINGS
            else:
                assert e.get('type') in ('thread.started', 'turn.started')
        request = pilot.load(folder / 'request.json')
        pilot.native.write(amendment, dict(reason='No model content; connection failed before response.',
            recovery_attempt_cap=1, total_attempt_cap=4, valid_response_cap=3,
            job='S22', request_sha256=pilot.native.sha(folder / 'request.json'),
            original_started=pilot.load(folder / 'started.json')['started_unix'],
            archived_hashes={f.name: pilot.native.sha(f) for f in folder.iterdir()},
            code_sha256=pilot.native.sha(Path(__file__)), automatic_retry=False,
            authorization='Continue the user-authorized optimization; preserve failed request and retry identical public evidence once.'))
        archive.parent.mkdir(parents=True)
        folder.rename(archive)
    a = pilot.load(amendment)
    assert pilot.native.sha(Path(__file__)) == a['code_sha256']
    for name, digest in a['archived_hashes'].items(): assert pilot.native.sha(archive / name) == digest
    wait = a['original_started'] + 90 - time.time()
    assert wait <= 0, f'Wait {wait:.0f}s before retry'
    assert not folder.exists(), 'Do not retry twice'
    pilot.run(22)
    assert pilot.native.sha(folder / 'request.json') == a['request_sha256'], 'Retry input changed'


if __name__ == '__main__': main()
