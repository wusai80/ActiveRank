"""Resume exact no-output HTTP body failures within the existing retry limits."""
import argparse
import json
from pathlib import Path
import mmqa_gpt_network_resume as network

experiment = network.experiment
OUT = network.OUT
AMENDMENT = OUT / 'protocol-amendment-empty-stream.json'
STREAM_ERROR = 'stream disconnected before completion: Transport error: network error: error decoding response body'


def eligible(folder):
    assert not (folder / 'validated.json').exists(), 'Never retry validated output'
    assert experiment.load(folder / 'failed.json')['error'] == 'CLI exit 1'
    events = [json.loads(s) for s in (folder / 'stdout.jsonl').read_text().splitlines() if s.strip()]
    failed = [e for e in events if e.get('type') == 'turn.failed']
    assert len(failed) == 1, 'Expected exactly one failed turn'
    error = failed[0]['error']['message']
    assert error in (network.ERROR, STREAM_ERROR), 'Failure outside frozen retry policy'
    turn_started = False
    for e in events:
        kind = e.get('type')
        if kind == 'turn.started':
            turn_started = True
        if kind == 'error':
            assert e.get('message') == error
        elif kind.startswith('item.'):
            item = e['item']
            assert not turn_started and kind == 'item.completed', 'Model content or post-start item received'
            assert item['type'] == 'error' and item['message'] in network.native.STARTUP_WARNINGS
        else:
            assert kind in ('thread.started', 'turn.started', 'turn.failed'), 'Unexpected content'


def prepare():
    experiment.engine.verify()
    assert not AMENDMENT.exists()
    blocks = list((OUT / 'transport-blocks').glob('*.json'))
    assert [f.name for f in blocks] == ['S10O1.json']
    assert all((f.parent / 'validated.json').exists() or (f.parent / 'failed.json').exists()
               for f in (OUT / 'calls').glob('*/started.json')), 'An attempt is still running'
    eligible(OUT / 'calls/S10O1')
    j = experiment.load(OUT / 'job-index/S10O1.json')
    assert experiment.tree(Path(j['workspace'])) == j['input_hashes']
    interim = experiment.ROOT / 'outputs/mmqa-gpt-interim10-20261123'
    experiment.write(AMENDMENT, {
        'code_sha256': experiment.sha(Path(__file__)),
        'network_amendment_sha256': experiment.sha(network.AMENDMENT),
        'additional_exact_no_output_error': STREAM_ERROR,
        'retry_limits_unchanged': {'per_job': 2, 'overall': 6, 'total_attempts': 288},
        'scope': 'Only explicitly failed requests with no model/reasoning/tool output; archive all traces and submit byte-identical requests. Never retry semantic results.',
        'user_instruction': 'Resume and wait for all results; preserve existing outputs and algorithm.',
        'interim_unblinding': {'authorized_by_user': True, 'questions': 10,
                              'report_path': str(interim), 'report_hashes': experiment.tree(interim),
                              'disclosure': 'These10 outcomes were examined before remaining inference. No prompt, model, algorithm, ordering or sample change; disclose in final report.'},
    })
    network.RETRIES = len(list((OUT / 'network-retry-receipts').glob('*.json')))
    network.archive('S10O1')
    blocks[0].rename(OUT / 'resolved-transport-blocks/S10O1.json')
    experiment.status({'status': 'ready_to_resume', 'amendment': AMENDMENT.name})
    print('Archived no-output failure; same request ready for bounded retry.', flush=True)


def resume():
    a = experiment.load(AMENDMENT)
    assert experiment.sha(Path(__file__)) == a['code_sha256']
    assert experiment.sha(network.AMENDMENT) == a['network_amendment_sha256']
    assert experiment.tree(Path(a['interim_unblinding']['report_path'])) == a['interim_unblinding']['report_hashes']
    network.resume()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'resume'])
    args = parser.parse_args()
    network.http.bind()
    network.eligible = eligible
    globals()[args.command]()
