"""Verify fixed sampling, exact sources, locked native outputs and arm identities."""
import hashlib
import json
import re

from scripts.expanded_reader_needs import ROOT, ORIGINAL, LEDGER, REPO, SEED, read, digest


def verify_lock(p):
    entries = read(p)
    for n, h in entries.items():
        assert digest(p.parent / n) == h, (p, n)
    return len(entries)


def check_answer(reqfile, outfile):
    req, answer = read(reqfile), read(outfile)
    assert answer['request_sha256'] == digest(reqfile)
    assert answer['word_count'] == len(answer['answer'].split()) <= 240
    cites = set(re.findall(r'\[(D\d{3})\]', answer['answer']))
    assert cites and cites <= {d['id'] for d in req['documents']}
    assert sum(len(d['text'].split()) for d in req['documents']) <= 1600


def verify():
    protocol = read(ROOT / 'protocol.json')
    assert digest(LEDGER) == protocol['prior_ledger_sha256']
    assert digest(ORIGINAL / 'manifest.json') == protocol['original_manifest_sha256']
    old = read(LEDGER)
    sampled = sorted(old['untouched_queries'], key=lambda q: hashlib.sha256((SEED + q).encode()).hexdigest())[:8]
    assert sampled == protocol['sampling']['selected']
    ledger = read(ROOT / 'development-exclusions.json')
    assert ledger['newly_exposed_queries'] == sampled
    assert ledger['excluded_queries'] == old['excluded_queries'] + sampled
    assert ledger['untouched_queries'] == [q for q in old['untouched_queries'] if q not in sampled]
    assert len(set(ledger['excluded_queries'])) == 24
    assert len(set(ledger['untouched_queries'])) == ledger['untouched_queries_remaining'] == 76
    assert set(ledger['excluded_queries']) | set(ledger['untouched_queries']) == {p.stem for p in (ORIGINAL / 'inputs').glob('*.json')}
    seals = {'lancer-confirmation-20261115': verify_lock(ORIGINAL / 'manifest.json')}
    for directory in ['hard-query-pilot-20261115', 'reader-state-ablation-20261115',
                      'sufficient-evidence-error-probe-20261115', 'conditional-rank-paired-reader-20261115']:
        seals[directory] = verify_lock(REPO / 'outputs' / directory / 'manifest.json')
    hashes = sum(verify_lock(p) for p in ROOT.rglob('*lock.json'))
    mappings = read(ROOT / 'final/arm-map.json')
    contexts = {}
    stops = state_changes = ordinary_matches = 0
    for i, q in enumerate(sampled, 1):
        sid = f'Q{i:02d}'; p = ROOT / sid
        inp = read(p / 'inputs.json')
        original = read(ORIGINAL / 'inputs' / (q + '.json'))
        assert inp['query_id'] == q and inp['request'] == original['request']
        sources = sorted(original['candidates'], key=lambda d: d['source_ranks']['qwen3'])[:12]
        assert len(inp['candidates']) == 12
        for j, (src, actual) in enumerate(zip(sources, inp['candidates']), 1):
            assert actual == dict(src, id=f'D{j:03d}')
            assert inp['id_map'][actual['id']] == src['id']
        initial = read(p / 'initial-request.json')
        assert initial['request'] == inp['request']
        assert initial['documents'] == [{'id': d['id'], 'text': d['text']} for d in inp['candidates'][:4]]
        check_answer(p / 'initial-request.json', p / 'initial-answer.json')
        draft = read(p / 'initial-answer.json')['answer']
        e = read(p / 'evidence-request.json'); s = read(p / 'state-request.json')
        assert set(e) == {'instruction', 'request', 'current_documents', 'remaining_candidates'}
        for k in e:
            assert s[k] == e[k]
        assert e['request'] == inp['request']
        assert e['current_documents'] == initial['documents']
        assert e['remaining_candidates'] == inp['candidates'][4:]
        assert s['tentative_answer'] == draft and s['diagnosis'] == read(p / 'diagnosis.json')
        additions = {'review_only': 'STOP', 'ordinary_next': 'D005',
                     'evidence_aware': read(p / 'evidence-choice.json')['added_id'],
                     'state_aware': read(p / 'state-choice.json')['added_id']}
        stops += additions['state_aware'] == 'STOP'
        state_changes += additions['state_aware'] != additions['evidence_aware']
        ordinary_matches += additions['state_aware'] == 'D005'
        byid = {d['id']: d for d in inp['candidates']}
        for arm, added in additions.items():
            assert added == 'STOP' or added in {d['id'] for d in inp['candidates'][4:]}
            slot = mappings[sid][arm]
            assert slot['added_id'] == added
            reqfile = ROOT / 'final/requests' / (slot['request_id'] + '.json')
            req = read(reqfile)
            assert set(req) == {'instruction', 'request', 'documents', 'tentative_answer'}
            assert req['request'] == inp['request'] and req['tentative_answer'] == draft
            expected = initial['documents'] + ([] if added == 'STOP' else [{'id': added, 'text': byid[added]['text']}])
            assert req['documents'] == expected
            key = json.dumps(req, sort_keys=True)
            assert contexts.setdefault(key, slot['request_id']) == slot['request_id']
            check_answer(reqfile, ROOT / 'final/answers' / (slot['request_id'] + '.json'))
    assert set(mappings) == {f'Q{i:02d}' for i in range(1, 9)}
    assert len(contexts) == len(list((ROOT / 'final/requests').glob('*.json'))) == len(list((ROOT / 'final/answers').glob('F[0-9][0-9].json')))
    return {'status': 'passed', 'queries': 8, 'source_passages': 96, 'initial_answers': 8,
            'final_logical_arms': 32, 'unique_final_answers': len(contexts), 'native_answer_artifacts': 8 + len(contexts),
            'state_vs_evidence_selection_changes': state_changes, 'state_vs_ordinary_matches': ordinary_matches,
            'stop_queries': stops, 'verified_hash_entries': hashes, 'prior_manifest_entries_unchanged': seals,
            'newly_exposed_queries': 8, 'untouched_remaining': 76,
            'limitations': ['Structural checks do not certify semantic accuracy or independent quality.',
                            'Shared conversation is not actual selector information isolation.']}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
