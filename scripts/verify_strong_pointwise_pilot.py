"""Verify frozen native pilot artifacts; never read evaluation labels.

Structural checks cannot certify semantic quality, independence or phase timing.
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'outputs/strong-pointwise-pilot-20261115'
ORIGINAL = REPO / 'outputs/lancer-confirmation-20261115'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_lock(base, filename):
    entries = read(base / filename)
    for name, expected in entries.items():
        assert sha(base / name) == expected, (base, name)
    return len(entries)


def verify():
    frozen = read(ROOT / 'sample-lock.json')
    protocol = read(ROOT / 'protocol.json')
    assert sha(ROOT / 'protocol.json') == frozen['protocol_sha256']
    population = read(ORIGINAL / 'population-lock.json')['query_ids']
    previous = read(REPO / 'outputs/lancer-confirmation-readiness-20261115/self-pilot-exclusions.json')['excluded_queries']
    assert set(previous) == set(frozen['previously_exposed'])
    remaining = set(population) - set(previous)
    expected = sorted(remaining, key=lambda q: hashlib.sha256((protocol['sampling']['seed'] + q).encode()).hexdigest())[:8]
    assert frozen['sample'] == expected
    original_files = check_lock(ORIGINAL, 'manifest.json')
    previous_seals = {name: check_lock(REPO / 'outputs' / name, 'manifest.json')
                      for name in ['lancer-self-pilot-20261115', 'conditional-replacement-pilot-20261115']}
    assessment = read(ROOT / 'assessment.json')
    audits = {x['query_id']: x for x in assessment['queries']}
    assert set(audits) == set(expected) and len(assessment['queries']) == 8
    rows = []
    for q in expected:
        p = ROOT / q
        assert sha(p / 'inputs.json') == frozen['input_sha256'][q]
        source = read(ORIGINAL / 'inputs' / (q + '.json'))
        x = read(p / 'inputs.json')
        mapping = read(p / 'id-map.json')
        assert set(x) == {'request', 'candidates'}
        assert x['request'] == source['request']
        original_docs = {d['id']: d for d in source['candidates']}
        docs = {d['id']: d for d in x['candidates']}
        assert len(x['candidates']) == len(docs) == len(mapping) == 100
        assert set(mapping.values()) == set(original_docs)
        for i, d in enumerate(x['candidates'], 1):
            assert d['id'] == f'D{i:03d}'
            original = original_docs[mapping[d['id']]]
            assert {k: v for k, v in d.items() if k != 'id'} == {k: original[k] for k in d if k != 'id'}
        ratings = read(p / 'ratings.json')
        assert set(ratings) == set(docs)
        assert all(type(s) is int and 0 <= s <= 5 for s in ratings.values())
        a = sorted(ratings, key=lambda d: (-ratings[d], docs[d]['source_ranks']['qwen3']))[:10]
        assert a == read(p / 'baseline.json')
        proposal = read(p / 'proposal.json')
        removed, added = proposal['remove'], proposal['add']
        assert len(removed) == len(added) <= 2
        assert len(set(removed)) == len(removed) and len(set(added)) == len(added)
        assert set(removed) <= set(a) and set(added) <= set(docs) - set(a)
        for d, span in proposal['supporting_spans']:
            assert span and span in docs[d]['text']
        replacements = dict(zip(removed, added))
        b = [replacements.get(d, d) for d in a]
        contexts = read(p / 'contexts.json')
        assert len(set(b)) == 10
        for arm, ids in [('A', a), ('B', b)]:
            assert contexts[arm] == {'request': x['request'], 'selected_ids': ids, 'documents': [{'id': d, 'text': docs[d]['text']} for d in ids]}
        answers = read(p / 'answers.json')
        same = a == b
        assert answers['shared_identical_context'] == same
        assert answers['limit'] == (50 if q == 'multi_news-test-2767' else 240)
        if same:
            assert answers['A'] == answers['B']
            assert audits[q]['classification'] == 'no-op'
        else:
            assert audits[q]['removed'] == removed and audits[q]['added'] == added
        for arm, ids in [('A', a), ('B', b)]:
            assert 0 < len(answers[arm].split()) <= answers['limit']
            cites = set(re.findall(r'\[(D\d{3})\]', answers[arm]))
            assert cites and cites <= set(ids)
        for lock in ['pointwise-lock.json', 'selection-lock.json', 'answer-lock.json']:
            check_lock(p, lock)
        cutoff = ratings[a[-1]]
        rows.append({'query_id': q, 'replacements': len(added), 'unique_answers': 1 if same else 2,
                     'candidate_scores_ge_3': sum(s >= 3 for s in ratings.values()),
                     'unselected_scores_ge_3': sum(s >= 3 and d not in a for d, s in ratings.items()),
                     'baseline_zero_score_documents': sum(ratings[d] == 0 for d in a),
                     'cutoff_score': cutoff, 'pool_ties_at_cutoff': sum(s == cutoff for s in ratings.values()),
                     'words': {arm: len(answers[arm].split()) for arm in ['A', 'B']},
                     'context_characters_not_tokens_or_cost': {arm: sum(len(d['text']) for d in contexts[arm]['documents']) for arm in ['A', 'B']}})
    counts = dict(Counter(audits[q]['classification'] for q in expected))
    for name in protocol['assessment']['classification']:
        key = name.replace(' ', '_').replace('-', '_')
        assert assessment['overall'][key] == counts.get(name, 0)
    if (ROOT / 'development-exclusions.json').exists():
        ledger = read(ROOT / 'development-exclusions.json')
        assert set(ledger['excluded_queries']) == set(previous) | set(expected)
        assert set(ledger['untouched_queries']) == set(population) - set(ledger['excluded_queries'])
        assert len(ledger['untouched_queries']) == 90
    sealed_files = check_lock(ROOT, 'manifest.json') if (ROOT / 'manifest.json').exists() else None
    return {'status': 'passed', 'queries': 8, 'native_document_scores': 800,
            'changed_context_pairs': sum(r['replacements'] > 0 for r in rows),
            'unique_answers': sum(r['unique_answers'] for r in rows),
            'classification_counts': counts, 'original_manifest_files_verified': original_files,
            'previous_pilot_manifest_files_verified': previous_seals,
            'pilot_manifest_files_verified': sealed_files, 'rows': rows,
            'not_verified_by_code': ['semantic truth or net utility', 'independent calls or blind grading', 'phase timing', 'token usage or equal total cost']}


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
