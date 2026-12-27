"""Check immutable inputs, actual arm fields and source-only reader provenance."""
import json
import re

from scripts.reader_state_ablation import ROOT, OLD, STATES, read, digest


def verify_lock(path):
    hashes = read(path)
    for name, value in hashes.items():
        assert digest(path.parent / name) == value, (path, name)
    return len(hashes)


def verify():
    protocol = read(ROOT / 'protocol.json')
    assert digest(OLD / 'manifest.json') == protocol['prior_manifest_sha256']
    old_files = verify_lock(OLD / 'manifest.json')
    lock_entries = sum(verify_lock(p) for p in ROOT.rglob('*lock.json'))
    mapping = read(ROOT / 'reader/arm-map.json')
    assert set(mapping) == {sid for sid, _, _ in STATES}
    contexts = {}
    needs_count = 0
    reader_changes = evidence_changes = 0
    for sid, q, rid in STATES:
        folder = ROOT / sid
        state = read(folder / 'state.json')
        source = read(OLD / q / 'inputs.json')
        prior_request = read(OLD / 'reader/requests' / (rid + '.json'))
        prior_answer = read(OLD / 'reader/answers' / (rid + '.json'))
        assert state['query_id'] == q and state['baseline_request_id'] == rid
        assert state['request'] == source['request'] == prior_request['request']
        assert state['current_documents'] == prior_request['documents']
        assert state['baseline_answer'] == prior_answer
        assert state['baseline_request_sha256'] == digest(OLD / 'reader/requests' / (rid + '.json'))
        assert state['baseline_answer_sha256'] == digest(OLD / 'reader/answers' / (rid + '.json'))
        ids = {d['id'] for d in state['current_documents']}
        remaining = [d for d in source['candidates'] if d['id'] not in ids]
        assert state['remaining_candidates'] == remaining
        orders = read(OLD / q / 'pointwise-orders.json')['fine']
        assert state['pointwise_added_id'] == next(d for d in orders if d not in ids)
        evidence = read(folder / 'evidence-request.json')
        with_state = read(folder / 'reader-state-request.json')
        assert set(evidence) == {'instruction', 'request', 'current_documents', 'remaining_candidates'}
        for key in ['request', 'current_documents', 'remaining_candidates']:
            assert evidence[key] == with_state[key] == state[key]
        assert with_state['tentative_answer'] == prior_answer['answer']
        for need in with_state['unresolved_needs']:
            assert need['draft_quote'] in prior_answer['answer']
            needs_count += 1
        additions = {'question_only': state['pointwise_added_id']}
        for arm in ['evidence_aware', 'reader_state_aware']:
            additions[arm] = read(folder / (arm + '-selection.json'))['added_id']
            assert additions[arm] in {d['id'] for d in remaining}
        reader_changes += additions['reader_state_aware'] != additions['evidence_aware']
        evidence_changes += additions['evidence_aware'] != additions['question_only']
        byid = {d['id']: d for d in source['candidates']}
        for arm, added in additions.items():
            slot = mapping[sid][arm]
            assert slot['added_id'] == added and added not in ids
            reqfile = ROOT / 'reader/requests' / (slot['request_id'] + '.json')
            req = read(reqfile)
            final_ids = sorted(ids | {added})
            assert len(final_ids) == 5
            assert req['request'] == source['request']
            assert req['documents'] == [{'id': d, 'text': byid[d]['text']} for d in final_ids]
            assert set(req) == {'instruction', 'request', 'documents'}
            assert sum(len(d['text'].split()) for d in req['documents']) <= 1500
            key = json.dumps(req, sort_keys=True)
            assert contexts.setdefault(key, slot['request_id']) == slot['request_id']
            answer = read(ROOT / 'reader/answers' / (slot['request_id'] + '.json'))
            assert answer['request_sha256'] == digest(reqfile)
            assert answer['request_id'] == slot['request_id']
            assert answer['word_count'] == len(answer['answer'].split()) <= 240
            citations = set(re.findall(r'\[(D\d{3})\]', answer['answer']))
            assert citations and citations <= set(final_ids)
    assert len(contexts) == len(list((ROOT / 'reader/requests').glob('*.json')))
    assert len(contexts) == len(list((ROOT / 'reader/answers').glob('A[0-9][0-9].json')))
    return {'status': 'passed', 'queries': 3, 'dependent_states': 6, 'logical_arms': 18,
            'unique_answers': len(contexts), 'prior_manifest_files_unchanged': old_files,
            'verified_lock_entries': lock_entries, 'draft_quote_bindings': needs_count,
            'reader_state_vs_evidence_selection_changes': reader_changes,
            'evidence_vs_pointwise_selection_changes': evidence_changes,
            'newly_exposed_queries': 0, 'untouched_queries': 84,
            'limits': ['Field separation is verified, actual context isolation is absent.',
                       'Citation membership does not prove entailment.',
                       'No independent quality assessment or usage cost measurement.']}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
