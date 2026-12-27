"""Verify transport equivalence and reject the actual native-title failure mode."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from activeprobe.mmqa_parameter_contract import parse_parameters
from activeprobe.mmqa_parameter_contract_v2 import binding_catalog, parse_parameters_v2
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.conditioned_retrieval_plan import plan_static

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/mmqa-kimi-pro-coverage12-20261120'


def load(p):
    return json.loads(p.read_text())


def packet(job='K01'):
    data = load(RUN / 'jobs' / job / 'input.json')
    data['native_title_catalog'] = binding_catalog(data)
    response = load(RUN / 'jobs' / job / 'result.json')
    saved = load(RUN / 'validated' / f'{job}.json')
    config = load(ROOT / 'configs/mmqa-conditioned-budget-prototype-v2.json')
    converted = deepcopy(response)
    lookup = {title_key(r['title']): r['id'] for r in data['native_title_catalog']}
    for needs in converted['parameters']['hypotheses'].values():
        for params in needs.values():
            params['native_title_ids'] = [lookup[title_key(t)] for t in params.pop('entity_titles')]
    return data, response, converted, saved['preview'], config


def test_valid_frozen_responses_have_identical_states_parameters_and_plans():
    for path in sorted((RUN / 'validated').glob('K*.json')):
        data, old, new, preview, config = packet(path.stem)
        before = deepcopy(new)
        s1, p1 = parse_parameters(data, old, preview, config)
        s2, p2 = parse_parameters_v2(data, new, preview, config)
        assert s1 == s2
        # Normalized duplicate title spellings are equivalent routing keys.
        assert plan_static(s1, p1, preview, config) == plan_static(s2, p2, preview, config)
        assert new == before


@pytest.mark.parametrize('bad', [['Paul McCartney'], ['Sliding Doors'], ['T01'], ['NT999'], ['NT01', 'NT01'], [1]])
def test_rejects_unlisted_titles_evidence_ids_and_duplicates(bad):
    data, _, new, preview, config = packet()
    params = next(iter(next(iter(new['parameters']['hypotheses'].values())).values()))
    params['native_title_ids'] = bad
    with pytest.raises(ValueError, match='native title ID'):
        parse_parameters_v2(data, new, preview, config)


def test_body_and_table_cell_names_do_not_enter_catalog():
    data = load(RUN / 'jobs/K03/input.json')
    catalog = binding_catalog(data)
    assert 'Paul McCartney' in json.dumps(data)
    assert title_key('Paul McCartney') not in {title_key(r['title']) for r in catalog}
    data = load(RUN / 'jobs/K11/input.json')
    assert 'Sliding Doors' in json.dumps(data)
    assert title_key('Sliding Doors') not in {title_key(r['title']) for r in binding_catalog(data)}


def test_rejects_modified_catalog_or_legacy_field():
    data, old, new, preview, config = packet()
    with pytest.raises(ValueError, match='ID-only'):
        parse_parameters_v2(data, old, preview, config)
    data['native_title_catalog'][0]['title'] = 'Injected title'
    with pytest.raises(ValueError, match='exact visible-input catalog'):
        parse_parameters_v2(data, new, preview, config)
