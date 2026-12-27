"""The control must never inherit unseen evidence, including through history."""
from copy import deepcopy
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import mmqa_single_grok_rethink2 as run


def fixture():
    q = next(q for q in run.load(run.INITIAL / 'protocol.json')['questions'] if q['index'] == 17)
    return run.load(run.INITIAL / 'inputs/G17GG.json'), run.dynamic.initial(q)


def test_exact_heads_and_metadata_survive_reconsideration():
    base, a = fixture(); original = deepcopy(base)
    data = run.reconsideration_payload(base, a)
    assert base == original and all(data[k] == v for k, v in base.items())
    assert data['new_observation_ids'] == []


@pytest.mark.parametrize('field', ['documents', 'images', 'cheap_metadata_preview', 'native_title_catalog', 'observed_prefix_depths'])
def test_rejects_new_body_image_metadata_or_depth(field):
    base, a = fixture(); data = run.reconsideration_payload(base, a)
    data[field] = None
    with pytest.raises(AssertionError): run.validate_payload(data, base, a)


def test_rejects_dynamic_state_in_history():
    base, a = fixture()
    a['state'] = run.load(run.SOURCE / 'updates/D17R1.json')['allocation']['state']
    with pytest.raises(AssertionError): run.reconsideration_payload(base, a)


def test_rejects_hidden_extra_fields():
    base, a = fixture(); data = run.reconsideration_payload(base, a)
    data['dynamic_response'] = {'leak': True}
    with pytest.raises(AssertionError): run.validate_payload(data, base, a)
