"""Structural verification of the paired native reader run, never gold scoring."""
import json
import re
from pathlib import Path

from activeprobe.conditional_rank_v2 import rank_exchanges, additive_control, score_exchange
from scripts.conditional_rank_paired_reader import (REPO, SOURCE, OLD, OUT, INSTRUCTION,
                                                   read, sha, verify_lock)


def verify():
    for folder, lock in [(SOURCE, 'manifest.json'), (OLD, 'manifest.json'), (OUT, 'input-lock.json')]:
        verify_lock(folder, lock)
    for name, expected in read(OUT / 'code-provenance.json').items():
        assert sha(REPO / name) == expected
    mapping = read(OUT / 'arm-map.json')
    predictions = read(OUT / 'predictions.json')
    assert list(mapping) == read(OUT / 'protocol.json')['queries']
    used, shared_primary = set(), 0
    for q, arms in mapping.items():
        packet = read(SOURCE / q / 'features.json')
        docs = {d['id']: d for d in packet['documents']}
        base = packet['baseline_ids']
        old = read(OLD / q / 'proposal.json')
        expected = {'pointwise': base, 'conditional_v2': rank_exchanges(packet)['selected_ids'],
                    'same_feature_additive': additive_control(packet)['selected_ids'],
                    'historical_swap': score_exchange(packet, old['remove'], old['add'])['selected_ids']}
        assert set(arms) == set(expected)
        shared_primary += arms['pointwise'] == arms['conditional_v2']
        for arm, request_id in arms.items():
            used.add(request_id)
            request = read(OUT / 'requests' / (request_id + '.json'))
            ids = sorted(expected[arm], key=lambda d: (docs[d]['prior_rank'], d))
            assert len(set(ids)) == 10
            assert request == {'instruction': INSTRUCTION, 'request': packet['request'],
                               'documents': [{'id': d, 'text': docs[d]['text']} for d in ids]}
            pred = score_exchange(packet, [d for d in base if d not in ids], [d for d in expected[arm] if d not in base])
            assert predictions[q][arm] == {'removed': pred['removed'], 'added': pred['added'],
                                            'proxy_delta': pred['delta'],
                                            'changed_atoms': [a for a in pred['atoms'] if a['delta'] != [0., 0.]]}
    requests = {p.stem: read(p) for p in (OUT / 'requests').glob('R*.json')}
    assert used == set(requests) and len(used) == 7
    assert len({json.dumps(v, sort_keys=True) for v in requests.values()}) == 7
    answer_paths = sorted((OUT / 'answers').glob('R[0-9][0-9].json'))
    assert {p.stem for p in answer_paths} == used
    words = {}
    for path in answer_paths:
        request_id = path.stem
        answer = read(path)
        assert answer['request_id'] == request_id
        assert answer['request_sha256'] == sha(OUT / 'requests' / path.name)
        words[request_id] = len(answer['answer'].split())
        assert words[request_id] == answer['word_count'] and 0 < words[request_id] <= 240
        cites = set(re.findall(r'\[(D\d{3})\]', answer['answer']))
        assert cites and cites <= {d['id'] for d in requests[request_id]['documents']}
        verify_lock(OUT / 'answers', request_id + '-lock.json')
    review = read(OUT / 'assessment.json')
    assert len(review['comparisons']) == 4
    for row in review['comparisons']:
        assert row['baseline_answer'] == mapping[row['query_id']]['pointwise']
        assert row['alternative_answer'] == mapping[row['query_id']][row['arm']]
        baseline_docs = {d['id'] for d in requests[row['baseline_answer']]['documents']}
        alternative_docs = {d['id'] for d in requests[row['alternative_answer']]['documents']}
        assert set(row['source_support']['added']) == alternative_docs - baseline_docs
        assert set(row['source_support']['lost']) == baseline_docs - alternative_docs
    # A fresh answer now expresses the difference despite unchanged evidence.
    assert read(OLD / 'multi_news-test-13/contexts.json')['A']['documents'] == requests['R07']['documents']
    # Check that the recorded wording issue is actually in the locked answer.
    assert "Clapper's approval" in read(OUT / 'answers/R01.json')['answer']
    d14 = next(d['text'] for d in requests['R01']['documents'] if d['id'] == 'D014')
    assert 'reviewed the points' in d14 and 'approved' not in d14
    if (OUT / 'manifest.json').exists():
        verify_lock(OUT, 'manifest.json')
    return {'status': 'passed', 'queries': 3, 'unique_new_answers': len(answer_paths),
            'logical_arm_slots': sum(len(a) for a in mapping.values()),
            'identical_primary_comparisons': shared_primary, 'shared_context_reuses': 5,
            'distinct_contrasts_against_pointwise': 4, 'words': words,
            'source_and_prediction_bindings_verified': True,
            'semantic_or_independent_quality_certified': False,
            'new_query_exposures': 0, 'untouched_queries_remaining': 90}


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
