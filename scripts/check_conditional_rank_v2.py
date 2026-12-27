"""Recheck exact-clone invariance and retain all other sensitivity results."""
import hashlib
import json
from collections import Counter

from activeprobe.conditional_rank_v2 import rank_exchanges, materialize
from audit_conditional_rank_sensitivity import SOURCE, OUT, REPO, read, write_or_check, variants


def main():
    for name, expected in read(SOURCE / 'manifest.json').items():
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == expected
    code_seal = read(SOURCE / 'verification.json')['code_sha256']
    assert hashlib.sha256((REPO / 'activeprobe/conditional_rank.py').read_bytes()).hexdigest() == code_seal['activeprobe/conditional_rank.py']
    rows, bases = [], []
    for q in read(OUT / 'protocol.json')['queries']:
        packet = read(SOURCE / q / 'features.json')
        original = rank_exchanges(packet)
        assert original['selected_ids'] == read(SOURCE / q / 'ranking.json')['selected_ids']
        assert not original['exact_duplicate_merges']
        materialize(packet, original)
        bases.append({'query_id': q, 'decision': original['decision'], 'selected_ids': original['selected_ids']})
        for kind, modification, p in variants(packet):
            assert p['documents'] == packet['documents']
            result = rank_exchanges(p)
            if kind == 'semantic_duplicate':
                assert len(result['exact_duplicate_merges']) == 1
                assert result['selected_ids'] == original['selected_ids']
                assert result['chosen']['delta'] == original['chosen']['delta']
                assert result['ranked_exchanges'] == original['ranked_exchanges']
            rows.append({'query_id': q, 'probe': kind, 'modification': modification,
                         'decision': result['decision'],
                         'selection_changed': set(result['selected_ids']) != set(original['selected_ids']),
                         'removed': result['chosen']['removed'], 'added': result['chosen']['added'],
                         'proxy_delta': result['chosen']['delta']})
    counts = {k: {'probes': sum(r['probe'] == k for r in rows),
                  'selection_changes': sum(r['probe'] == k and r['selection_changed'] for r in rows)}
              for k in sorted({r['probe'] for r in rows})}
    summary = {'status': 'exact_duplicate_fix_verified', 'original_decisions': bases,
               'counts': counts, 'exact_duplicate_invariance_passed': True,
               'old_v1_code_and_outputs_preserved': True,
               'not_fixed': ['Paraphrase or differently split fact equivalence', 'Subjective weights and support bounds',
                             'Missing or incorrect semantic routes', 'Prediction of actual answer utility'],
               'new_answers': 0, 'new_query_exposures': 0}
    write_or_check(OUT / 'v2-sensitivity.json', rows)
    write_or_check(OUT / 'v2-summary.json', summary)
    print(json.dumps({k: summary[k] for k in ['status', 'counts', 'exact_duplicate_invariance_passed', 'not_fixed']}, indent=2))


if __name__ == '__main__':
    main()
