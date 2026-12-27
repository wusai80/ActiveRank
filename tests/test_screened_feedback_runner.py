"""Exercise the paid-prefix buffer without making model requests."""
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import mmqa_gpt_b30_h36_screened26 as runner
from test_evidence_gated_budget import setup, plan


def harness(monkeypatch, tmp_path, quotas, actions):
    a, _, _, cfg = setup()
    a['state']['total_candidate_budget'] = 30
    a['state']['queue_lengths'] = {'text': 100, 'image': 100}
    a['plan'] = plan(a['state'], quotas)
    q = {'qid': 'test', 'index': 1}
    monkeypatch.setattr(runner, 'OUT', tmp_path)
    runner.write(tmp_path / 'initial/test.json', a)
    def evidence(q, depths):
        docs = [dict(id=f'T{k:02d}', library='text', rank=k, title='same', content='same')
                for k in range(1, depths['text'] + 1)]
        return {'question': 'test', 'documents': docs, 'images': []}, {}, {}
    monkeypatch.setattr(runner.engine, 'evidence', evidence)
    pending, finished, model_inputs = [], [], []
    def payload(q, allocation, commit):
        pending.append(deepcopy(commit))
        data, files, selected = evidence(q, commit['after'])
        data['new_observation_ids'] = [r['source'] + str(r['rank']) for r in commit['records']]
        return data, files, selected
    monkeypatch.setattr(runner, 'payload', payload)
    def screen(*args, **kwargs):
        return {'action': actions[min(len(pending) - 1, len(actions) - 1)]}
    monkeypatch.setattr(runner, 'screen_feedback', screen)
    monkeypatch.setattr(runner, 'finish', lambda *args: finished.append(args))
    def packet(q, job, data, files, prompt):
        work = tmp_path / 'work'
        work.mkdir(exist_ok=True)
        runner.write(work / 'input.json', data)
        model_inputs.append(deepcopy(data))
        return {'workspace': str(work), 'input_hashes': runner.tree(work)}
    monkeypatch.setattr(runner.engine, 'packet', packet)
    monkeypatch.setattr(runner.native, 'call', lambda *args: {'response': {}, 'trace_sha256': 'test'})
    monkeypatch.setattr(runner.engine, 'parse_allocation', lambda *args: {})
    monkeypatch.setattr(runner, 'gate_update', lambda old, proposed, commit, cfg: {
        'allocation': old, 'finish_without_more_feedback': True})
    p = dict(max_feedback_per_question=5, weak_pending_recheck=6,
             max_model_calls=130, min_seconds_between_request_starts=0, prompt='test')
    runner.run_question(q, p, cfg)
    return pending, finished, model_inputs


def test_deferred_records_are_in_next_real_model_call(monkeypatch, tmp_path):
    pending, finished, inputs = harness(monkeypatch, tmp_path, {'text': 10, 'image': 2}, ['defer', 'call'])
    assert [len(c['records']) for c in pending] == [2, 4]
    assert all(c['before'] == {'text': 2, 'image': 2} for c in pending)
    assert inputs[0]['new_observation_ids'] == ['text3', 'text4', 'text5', 'text6']
    assert len(inputs) == 1 and finished[0][3] == 1
    assert finished[0][2] == {'text': 6, 'image': 2}


@pytest.mark.parametrize('quotas,reason', [
    ({'text': 7, 'image': 2}, 'planned_prefix_complete_without_feedback'),
    ({'text': 28, 'image': 2}, 'cap_final_selection_without_feedback'),
])
def test_all_deferred_prefix_finishes_even_below_cap(monkeypatch, tmp_path, quotas, reason):
    pending, finished, inputs = harness(monkeypatch, tmp_path, quotas, ['defer'])
    assert not inputs
    assert len(finished) == 1 and finished[0][1] == quotas and finished[0][2] == quotas
    assert finished[0][3] == 0 and finished[0][4] == reason
    assert finished[0][5] == {'text': 2, 'image': 2}

