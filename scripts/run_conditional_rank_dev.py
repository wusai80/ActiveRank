"""Replay sealed development features; no model calls, answers or gold labels."""
import hashlib
import json
from pathlib import Path

from activeprobe.conditional_rank import additive_control, materialize, rank_exchanges, score_exchange

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / 'outputs/strong-pointwise-pilot-20261115'
OUT = REPO / 'outputs/conditional-rank-dev-20261115'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_or_check(p, value):
    if p.exists():
        assert read(p) == value, f'Replay differs from sealed result: {p}'
    else:
        with p.open('x') as f:
            f.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    for directory, filename in [(SOURCE, 'manifest.json'), (OUT, 'annotation-lock.json')]:
        for name, expected in read(directory / filename).items():
            assert sha(directory / name) == expected, name
    rows = []
    for q in read(OUT / 'protocol.json')['queries']:
        p = OUT / q
        features = read(p / 'features.json')
        source = read(SOURCE / q / 'inputs.json')
        source_docs = {d['id']: d for d in source['candidates']}
        assert features['request'] == source['request']
        assert features['baseline_ids'] == read(SOURCE / q / 'baseline.json')
        for d in features['documents']:
            assert d['text'] == source_docs[d['id']]['text']
            assert d['prior_rank'] == source_docs[d['id']]['source_ranks']['qwen3']
        result = rank_exchanges(features)
        prior = read(SOURCE / q / 'proposal.json')
        old_score = score_exchange(features, prior['remove'], prior['add'])
        control = additive_control(features)
        write_or_check(p / 'ranking.json', result)
        write_or_check(p / 'prior-proposal-score.json', old_score)
        write_or_check(p / 'additive-control.json', control)
        write_or_check(p / 'reader-input.json', materialize(features, result))
        rows.append({'query_id': q, 'decision': result['decision'],
                     'selected_ids': result['selected_ids'],
                     'prior_swap': {'remove': prior['remove'], 'add': prior['add']},
                     'prior_swap_proxy_delta': old_score['delta'],
                     'prior_swap_accepted_by_rule': old_score['within_budget'] and old_score['removal_review_complete'] and old_score['delta'][0] > features['decision_margin'] + 1e-12,
                     'best_available_proxy_delta': result['ranked_exchanges'][0]['delta'],
                     'changed_atom_details': [r for r in old_score['atoms'] if r['delta'] != [0., 0.]],
                     'evaluated_exchanges': result['evaluated_exchanges'],
                     'search_complete': result['search_complete'],
                     'additive_control_same_set': set(control['selected_ids']) == set(features['baseline_ids']),
                     'baseline_source_words': result['chosen']['before_source_words'],
                     'selected_source_words': result['chosen']['after_source_words']})
    summary = {'status': 'completed_posthoc_development_replay', 'queries': 3,
               'local_source_records': 33, 'native_atomic_obligations': 54,
               'native_evidence_routes': 59, 'external_model_calls': 0,
               'new_answers': 0, 'newly_exposed_queries': 0, 'untouched_queries_remaining': 90,
               'rows': rows, 'actual_answer_quality_measured': False,
               'native_inference_usage': None, 'equal_total_cost_established': False,
               'independent_test': False, 'new_algorithm_novelty_established': False,
               'limitations': [
                   'Feature definitions and support intervals were authored after inspecting these cases and historical results; this is development, not validation.',
                   'Only the old baseline plus its old proposed addition were searched. No claim about all100 candidates or globally optimal selection.',
                   'Heuristic support intervals and completeness of the atomic inventory are not calibrated or independently reviewed.',
                   'Source quote checks certify literal presence, not entailment or historical truth.',
                   'No multimodal inputs in this replay. Joint-route behavior also has synthetic tests; those are not empirical gains.',
                   'Singleton control reuses LLM semantic annotations; it is not a cheap ordinary-method baseline.',
                   'No savings or quality gain are established by abstaining; the semantic annotation itself has nonzero unmeasured cost.']}
    write_or_check(OUT / 'summary.json', summary)
    print(json.dumps({'decisions': [{k: r[k] for k in ['query_id', 'decision', 'prior_swap_proxy_delta', 'best_available_proxy_delta', 'evaluated_exchanges', 'additive_control_same_set']} for r in rows]}, ensure_ascii=False, indent=2))
    if (OUT / 'manifest.json').exists():
        for name, expected in read(OUT / 'manifest.json').items():
            assert sha(OUT / name) == expected


if __name__ == '__main__':
    main()
