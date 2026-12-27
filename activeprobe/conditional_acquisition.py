"""Validate bounded acquisition annotations without changing semantic truth."""
import hashlib
import json
from activeprobe.conditioned_prefix_budget import condition_maps


def state_hash(state, parameters):
    return hashlib.sha256(json.dumps([state, parameters], sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def validate_acquisition(state, parameters, observed, response):
    cells = condition_maps(state)
    expected = {(hid, rid) for hid, conds in cells.items() for rid, c in conds.items()
                if c['status'] in ('open', 'conflicted')}
    entries = response['acquisition']
    assert isinstance(entries, list)
    seen = set()
    docs = {r['id']: r for r in observed['documents']}
    state_ids = {r['id'] for r in state['records']}
    graph = {}
    for entry in entries:
        hid, rid = entry['hypothesis_id'], entry['requirement_id']
        key = hid, rid
        assert key in expected and key not in seen, 'Unexpected or repeated open need'
        seen.add(key)
        assert entry['mode'] in ('missing', 'conditional_cached')
        sources = {s for s, level in parameters['hypotheses'][hid][rid]['source_affinity'].items() if level != 'none'}
        assert set(entry['source_priority']) == sources, 'Changed eligible sources'
        assert all(v in ('lower', 'normal', 'higher') for v in entry['source_priority'].values())
        assert isinstance(entry['rationale'], str) and entry['rationale'].strip()
        assert isinstance(entry['cached_facts'], list) and isinstance(entry['blocked_by'], list)
        assert len(entry['blocked_by']) == len(set(entry['blocked_by']))
        if entry['mode'] == 'missing':
            assert not entry['cached_facts'] and not entry['blocked_by']
            continue
        assert entry['cached_facts'] and entry['blocked_by']
        assert all(v == 'normal' for v in entry['source_priority'].values())
        for dep in entry['blocked_by']:
            assert dep != rid and (hid, dep) in expected, 'Dependency must be another open frozen need'
        graph[key] = [(hid, dep) for dep in entry['blocked_by']]
        for fact in entry['cached_facts']:
            eid, quote, candidate = fact['evidence_id'], fact['quote'], fact['candidate']
            assert eid in state_ids and eid in docs, 'Fact must cite observed text/table'
            assert isinstance(quote, str) and len(quote.strip()) >= 8
            assert quote in docs[eid]['content'], 'Quote not verbatim in observed content'
            assert isinstance(candidate, str) and candidate.strip()
            assert candidate.casefold() in (docs[eid]['title'] + '\n' + docs[eid]['content']).casefold(), 'Candidate not in cited record'
    assert seen == expected, 'Incomplete acquisition annotations'
    def visit(node, path):
        assert node not in path, 'Cyclic dependency'
        for dep in graph.get(node, []):
            visit(dep, path | {node})
    for key in graph:
        visit(key, set())
    return dict(acquisition=entries, validated_against_observed_evidence=True,
                checkpoint_hash=state_hash(state, parameters), semantic_truth_verified=False,
                frozen_requirements_changed=False)


def weights(state, parameters, acquisition, config):
    if acquisition is None:
        return {}
    assert acquisition['validated_against_observed_evidence'] is True
    assert acquisition['checkpoint_hash'] == state_hash(state, parameters), 'Wrong acquisition checkpoint'
    result = {}
    for e in acquisition['acquisition']:
        for source, level in e['source_priority'].items():
            value = config['acquisition_priority_values'][level]
            if e['mode'] == 'conditional_cached':
                value *= config['conditional_acquisition_discount']
            assert 0 < value <= 2
            result[e['hypothesis_id'], e['requirement_id'], source] = value
    return result
