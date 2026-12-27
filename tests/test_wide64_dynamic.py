import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('wide64_runner', ROOT / 'scripts/mmqa_wide64_dynamic.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_payload_never_copies_question_metadata_or_answers(monkeypatch):
    q = dict(question='Which item?', qid='q', metadata=dict(intermediate_answers=['SECRET_GOLD']), answers=['SECRET_GOLD'])
    monkeypatch.setattr(runner, 'record_lists', lambda q: dict(text=[dict(id='T01', rank=1, doc_id='d', title='Doc', content='Public text')], image=[]))
    monkeypatch.setattr(runner, 'resources', lambda: (None, None, None, {'q': dict(title='Table', table_name='Name', header=['A'], rows=[['public']])}, None))
    data, _ = runner.evidence(q, dict(text=['T01'], image=[]))
    assert set(data) == {'question', 'documents', 'images'}
    assert 'SECRET_GOLD' not in json.dumps(data)


def test_uniform_comparator_free_skips_and_exact_aliases():
    rows = [dict(id=f'T{i}', rank=i, doc_id=str(i), action='read') for i in range(1, 20)]
    rows[2]['action'] = 'near_discard'
    rows[3]['action'] = 'exact_alias'
    rows[4]['action'] = 'low_match_discard'
    result = runner.uniform_selection(dict(text=rows, image=rows))
    assert result['paid_counts'] == dict(text=15, image=15)
    assert result['scan_depths'] == dict(text=18, image=18)
    assert '4' in result['selected_doc_ids']['text']
    assert '3' not in result['selected_doc_ids']['text']
    assert '5' not in result['selected_doc_ids']['text']


def test_retry_requires_positive_no_model_output_evidence(tmp_path):
    f = tmp_path / 'stdout.jsonl'
    assert not runner.definitely_no_model_output(tmp_path)
    f.write_text(json.dumps(dict(type='turn.failed', error=dict(message='Connection failed: closed'))) + '\n')
    assert runner.definitely_no_model_output(tmp_path)
    with f.open('a') as out:
        out.write(json.dumps(dict(type='item.completed', item=dict(type='agent_message', text='partial response'))) + '\n')
    assert not runner.definitely_no_model_output(tmp_path)


def test_partial_trace_does_not_authorize_retry(tmp_path):
    (tmp_path / 'stdout.jsonl').write_text('{"type":"thread.started"}\n{"type":')
    assert not runner.definitely_no_model_output(tmp_path)


def test_offline_initial_feature_conversion_matches_frozen_historical_checkpoint():
    root = ROOT / 'outputs/mmqa-single-gpt-scale36-20261123'
    p = root / 'inputs/S14P.json'
    payload = json.loads(p.read_text())
    expected = json.loads((root / 'initial/a02258722bb8396cf48f98384ef5953c.json').read_text())
    assert runner.features(payload, payload['frozen_requirements']) == expected['preview']
