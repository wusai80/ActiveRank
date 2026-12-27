"""Envelope-only compatibility amendment; immutable estimator/allocator unchanged."""
from pathlib import Path
import json
import mmqa_exploration_budget_pilot as pilot
from inspect_mmqa_library_structure import sha
from mmqa_need_guided import save


def estimate(job):
    result = pilot.transport.call(job['job_id'], pilot.WORK / job['job_id'], pilot.PROMPT, reader=True)['response']
    assert result['answers'] == [] and result['insufficient_evidence'] is True
    assert isinstance(result['uncertainty'], str)
    payload = pilot.load(pilot.OUT / 'inputs' / (job['job_id'] + '.json'))
    # The transport already checks these IDs are in the supplied preview. They
    # remain unused; queue.anchor_ids alone controls preservation floors.
    assert set(result['evidence_ids']) <= {d['id'] for d in payload['documents'] + payload['images']}
    solution = pilot.allocate(result, payload, {'table': 8, 'image': 8})
    pilot.direct.prefix(pilot.load(pilot.PARENT / 'pools.json')[job['qid']], solution['quotas'])
    save(pilot.OUT / 'estimates' / (job['qid'] + '.json'), {'call_id': job['job_id'], 'response': result})
    save(pilot.OUT / 'allocations' / (job['qid'] + '.json'), solution)


def main():
    path = pilot.OUT / 'protocol-amendment-envelope.json'
    if not path.exists():
        assert pilot.load(pilot.OUT / 'status.json')['phase'] == 'stopped'
        calls = {str(p.relative_to(pilot.OUT)): sha(p) for p in (pilot.OUT / 'calls').glob('*/validated.json')}
        save(path, {'reason': 'One estimator returned nonempty evidence_ids containing supplied preview IDs, while answers remained empty. The field is an unused reader-transport envelope. Accept only supplied IDs, keep them unused, and retain original response.',
                    'changes': 'Only the empty-evidence_ids envelope assertion is relaxed. Prompt, needs/queue schema, allocator, contexts, evaluation, call cap, and original code stay frozen.',
                    'original_status': pilot.load(pilot.OUT / 'status.json'),
                    'already_validated_calls': calls, 'new_inference_for_existing_responses': False,
                    'code': {str(Path(__file__).resolve()): sha(__file__)}})
    amendment = pilot.load(path)
    for name, digest in amendment['code'].items():
        assert sha(name) == digest
    for name, digest in amendment['already_validated_calls'].items():
        assert sha(pilot.OUT / name) == digest
    pilot.estimate = estimate
    pilot.run()


if __name__ == '__main__':
    main()
