"""Fixed perturbation audit; preserve evidence, old annotations and answers."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from activeprobe.conditional_rank import rank_exchanges

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / 'outputs/conditional-rank-dev-20261115'
OUT = REPO / 'outputs/conditional-rank-audit-20261115'


def read(p):
    return json.loads(p.read_text())


def write_or_check(p, value):
    if p.exists():
        assert read(p) == value, p
    else:
        with p.open('x') as f:
            f.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def variants(packet):
    for i, atom in enumerate(packet['atoms']):
        for factor in [.5, 2.]:
            p = copy.deepcopy(packet)
            p['atoms'][i]['importance'] *= factor
            yield 'importance', {'atom': atom['id'], 'factor': factor}, p
        p = copy.deepcopy(packet)
        cloned = copy.deepcopy(atom)
        cloned['id'] += '-duplicate-probe'
        for r in cloned['routes']:
            r['id'] += '-duplicate-probe'
        p['atoms'].append(cloned)
        yield 'semantic_duplicate', {'atom': atom['id']}, p
        for j, route in enumerate(atom['routes']):
            p = copy.deepcopy(packet)
            p['atoms'][i]['routes'].pop(j)
            yield 'route_omission', {'atom': atom['id'], 'route': route['id']}, p
            if len(route['requires']) > 1:
                p = copy.deepcopy(packet)
                p['atoms'][i]['routes'][j]['support'] = [0., 1.]
                yield 'joint_uncertainty', {'atom': atom['id'], 'route': route['id']}, p


def main():
    for name, expected in read(SOURCE / 'manifest.json').items():
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == expected, name
    rows = []
    for q in read(OUT / 'protocol.json')['queries']:
        packet = read(SOURCE / q / 'features.json')
        original = rank_exchanges(packet)
        assert original == read(SOURCE / q / 'ranking.json')
        for kind, modification, p in variants(packet):
            result = rank_exchanges(p)
            chosen = result['chosen']
            rows.append({'query_id': q, 'probe': kind, 'modification': modification,
                         'decision': result['decision'],
                         'action_changed': result['decision'] != original['decision'],
                         'selection_changed': set(result['selected_ids']) != set(original['selected_ids']),
                         'removed': chosen['removed'], 'added': chosen['added'],
                         'chosen_proxy_delta': chosen['delta'],
                         'best_exchange_proxy_delta': result['ranked_exchanges'][0]['delta']})
    counts = {}
    for kind in sorted({r['probe'] for r in rows}):
        subset = [r for r in rows if r['probe'] == kind]
        counts[kind] = {'probes': len(subset), 'selection_changes': sum(r['selection_changed'] for r in subset),
                        'action_changes': sum(r['action_changed'] for r in subset),
                        'selection_changes_by_query': dict(Counter(r['query_id'] for r in subset if r['selection_changed']))}
    summary = {'status': 'completed_fixed_perturbation_audit', 'counts': counts,
               'total_probes': len(rows),
               'duplicate_invariance_passed': counts['semantic_duplicate']['selection_changes'] == 0,
               'new_answers': 0, 'official_gold_used': False, 'new_query_exposures': 0,
               'untouched_remaining': 90,
               'interpretation': 'Sensitivity of the same elicited proxy to annotation changes; not actual answer-quality effects. Omission/uncertainty probes deliberately alter the representation and are not ground truth.'}
    write_or_check(OUT / 'sensitivity.json', rows)
    write_or_check(OUT / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
