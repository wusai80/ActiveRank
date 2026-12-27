"""Replay the hard-query pilot and validate provenance, without reading gold."""
import copy
import hashlib
import json
import re
from pathlib import Path

from activeprobe.conditional_rank_v2 import rank_exchanges
from scripts.hard_query_pilot_io import ROOT, read

REPO = ROOT.parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_lock(path):
    hashes = read(path)
    for name, value in hashes.items():
        assert digest(path.parent / name) == value, (path, name)
    return len(hashes)


def main():
    protocol = read(ROOT / 'protocol.json')
    for name, value in protocol['code_sha256'].items():
        assert digest(REPO / name) == value
    seals = {}
    for directory in ['lancer-confirmation-20261115', 'strong-pointwise-pilot-20261115',
                      'conditional-rank-dev-20261115', 'conditional-rank-audit-20261115',
                      'conditional-rank-paired-reader-20261115']:
        seals[directory] = verify_lock(REPO / 'outputs' / directory / 'manifest.json')
    lock_entries = sum(verify_lock(p) for p in ROOT.rglob('*lock.json') if p.name != 'preview-lock.json')
    preview = read(ROOT / 'preview-lock.json')
    assert preview['screening_protocol_sha256'] == digest(ROOT / 'screening-protocol.json')
    assert preview['ranking_sha256'] == digest(ROOT / 'screening-ranking.json')
    ledger = read(ROOT / 'development-exclusions.json')
    assert preview['shortlist'] == ledger['newly_exposed_queries']
    excluded, untouched = map(set, [ledger['excluded_queries'], ledger['untouched_queries']])
    original = REPO / 'outputs/lancer-confirmation-20261115/inputs'
    assert len(excluded) == 16 and len(untouched) == 84 and not excluded & untouched
    assert excluded | untouched == {p.stem for p in original.glob('*.json')}
    arm_map = read(ROOT / 'reader/arm-map.json')
    unique = {}
    atoms = routes = joint_routes = 0
    for q in protocol['selected_queries']:
        p = ROOT / q
        inputs = read(p / 'inputs.json')
        source = read(original / (q + '.json'))
        originals = sorted(source['candidates'], key=lambda d: d['source_ranks']['qwen3'])[:20]
        id_map = read(p / 'id-map.json')
        assert inputs['request'] == source['request']
        assert len(inputs['candidates']) == 20
        for i, (d, old) in enumerate(zip(inputs['candidates'], originals), 1):
            assert d['id'] == f'D{i:03d}' and id_map[d['id']] == old['id']
            assert d == dict(old, id=d['id'])
        scores, orders = read(p / 'ratings.json'), read(p / 'pointwise-orders.json')
        for mode, high in [('coarse', 5), ('fine', 100)]:
            assert all(type(s[mode]) is int and 0 <= s[mode] <= high for s in scores.values())
            assert orders[mode] == sorted(scores, key=lambda d: (-scores[d][mode], int(d[1:])))
        features = read(p / 'features.json')
        assert features['request'] == inputs['request']
        assert features['documents'] == [{'id': d['id'], 'text': d['text'],
                'prior_rank': d['source_ranks']['qwen3']} for d in inputs['candidates']]
        assert features['baseline_ids'] == orders['coarse'][:4]
        replay = rank_exchanges(features)
        assert replay == read(p / 'conditional-k4.json')
        large = copy.deepcopy(features)
        large['baseline_ids'] = orders['coarse'][:10]
        large['budget'].update(max_documents=10, max_source_words=3000)
        assert rank_exchanges(large) == read(p / 'conditional-k10-diagnostic.json')
        selections = read(p / 'selections-k4.json')
        assert selections == {'ordinary_qwen': [f'D{i:03d}' for i in range(1, 5)],
                'pointwise_llm': orders['coarse'][:4], 'pointwise_fine': orders['fine'][:4],
                'conditional_v2': replay['selected_ids'],
                'direct_llm_set': read(p / 'direct-set.json')['selected_ids']}
        byid = {d['id']: d for d in features['documents']}
        for atom in features['atoms']:
            atoms += 1
            for route in atom['routes']:
                routes += 1
                joint_routes += len(route['requires']) > 1
                for quote in route['quotes']:
                    assert quote['text'] in byid[quote['document_id']]['text']
        for arm, ids in selections.items():
            assert len(ids) == len(set(ids)) == 4
            rid = arm_map[q][arm]
            reqfile = ROOT / 'reader/requests' / (rid + '.json')
            req = read(reqfile)
            assert req['request'] == inputs['request']
            assert req['documents'] == [{'id': d, 'text': byid[d]['text']}
                    for d in sorted(ids, key=lambda d: byid[d]['prior_rank'])]
            assert sum(len(d['text'].split()) for d in req['documents']) <= 1200
            key = json.dumps(req, sort_keys=True)
            assert unique.setdefault(key, rid) == rid
            answer = read(ROOT / 'reader/answers' / (rid + '.json'))
            assert answer['request_sha256'] == digest(reqfile)
            assert answer['request_id'] == rid
            assert answer['word_count'] == len(answer['answer'].split()) <= 240
            citations = set(re.findall(r'\[(D\d{3})\]', answer['answer']))
            assert citations and citations <= set(ids)
    assert len(unique) == 11
    assert len(list((ROOT / 'reader/answers').glob('H[0-9][0-9].json'))) == 11
    print(json.dumps({'status': 'passed', 'prior_manifest_entries': seals,
          'verified_lock_entries': lock_entries, 'queries': 3, 'logical_arms': 15,
          'unique_answers': 11, 'atoms': atoms, 'routes': routes, 'joint_routes': joint_routes,
          'untouched_queries': 84, 'selection_replays': 6,
          'checks_do_not_establish': ['semantic correctness', 'independent quality judgement',
            'score calibration', 'equal total model cost']}, indent=2))


if __name__ == '__main__':
    main()
