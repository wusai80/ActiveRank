#!/usr/bin/env python3
"""Score sealed in-conversation selections without revising them."""
import hashlib
import json
import math
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.federated_fusion_v13 import metrics

BASE = ROOT / 'outputs/federated-fusion-v13'
OUT = ROOT / 'outputs/federated-fusion-v13-self-diagnostic'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def independent_ndcg(order, labels):
    discount = [1 / math.log2(i + 2) for i in range(5)]
    actual = math.fsum((2 ** labels[cid] - 1) * d for cid, d in zip(order, discount))
    best = math.fsum((2 ** g - 1) * d for g, d in zip(sorted(labels.values(), reverse=True), discount))
    return actual / best if best else 0.0


def main():
    lock = read(OUT / 'selection-lock.json')
    for name, expected in lock['files'].items():
        assert sha(ROOT / name) == expected, name
    for name, expected in read(OUT / 'input-lock.json').items():
        assert sha(ROOT / name) == expected, name
    prior = read(BASE / 'delivery-seal.json')
    for name, expected in prior['artifact_files'].items():
        assert sha(ROOT / name) == expected, name
    sample = read(OUT / 'sample.json')
    original_packets = read(BASE / 'public-six/packets.json')
    expected = sorted(original_packets, key=lambda p: hashlib.sha256((sample['seed'] + ':' + p['query_id']).encode()).hexdigest())[:4]
    assert sample['query_ids'] == [p['query_id'] for p in expected] == lock['query_ids']
    packets = read(OUT / 'packets.json')
    assert packets == [{'query_id': p['query_id'], 'question': p['question'], 'candidates': [
        {k: c[k] for k in ['id', 'source', 'rank', 'text']} for c in p['candidates']]} for p in expected]
    # This is the first stage permitted to open per-query evaluation data.
    labels = read(BASE / 'source-aware/labels.json')
    baselines = read(BASE / 'public-six/baseline-results.json')
    results = []
    cases = []
    for p in packets:
        qid = p['query_id']
        candidates = {c['id']: c for c in p['candidates']}
        lab = {cid: labels[qid][cid] for cid in candidates}
        choice = read(OUT / 'selections' / (qid + '.json'))
        selected = choice['selected_ids']
        assert len(selected) == len(set(selected)) == 5
        assert set(selected) <= set(candidates)
        assert choice['read_input_positions'] == list(range(1, 61))
        assert selected == [p['candidates'][i-1]['id'] for i in choice['selected_input_positions']]
        order = selected + [cid for cid in candidates if cid not in selected]
        ours = metrics(order, lab, 5)
        rows = [r for r in baselines if r['query_id'] == qid]
        assert len(rows) == 6
        rankings = {'current_assistant_direct': order, **{r['method']: r['ranking'] for r in rows}}
        for method, ranking in rankings.items():
            scored = metrics(ranking, lab, 5)
            assert abs(scored['ndcg'] - independent_ndcg(ranking, lab)) < 1e-12
            if method != 'current_assistant_direct':
                assert scored == next(r for r in rows if r['method'] == method)['metrics']['5']
            picked = ranking[:5]
            results.append({'query_id': qid, 'method': method, 'selected_ids': picked,
                            'selected_grades': [lab[cid] for cid in picked], 'metrics_at_5': scored,
                            'selected_source_count': len({candidates[cid]['source'] for cid in picked}),
                            'exact_unique_selected_texts': len({candidates[cid]['text'] for cid in picked})})
        mini = next(r for r in rows if r['method'] == 'minilm_cosine')
        cases.append({'query_id': qid, 'question': p['question'], 'positive_candidates': sum(g > 0 for g in lab.values()),
                      'current_assistant_ndcg5': ours['ndcg'], 'minilm_ndcg5': mini['metrics']['5']['ndcg'],
                      'difference': ours['ndcg'] - mini['metrics']['5']['ndcg'],
                      'evidence_sufficiency_recorded_before_labels': choice['evidence_sufficiency'],
                      'shared_selected_ids_with_minilm': len(set(selected) & set(mini['ranking'][:5]))})
    methods = list(rankings)
    summary = {'query_ids': sample['query_ids'], 'planned_queries': 4, 'valid_direct_selections': 4,
               'candidate_occurrences_read': 240, 'external_api_calls': 0, 'answer_generation_calls': 0,
               'independent_model_runs': False, 'whole_document_labels_for_truncated_views': True,
               'no_positive_cases_retained': sum(c['positive_candidates'] == 0 for c in cases),
               'macro_metrics_at_5': {method: {metric: math.fsum(r['metrics_at_5'][metric] for r in results if r['method'] == method) / 4
                                               for metric in ['ndcg', 'mean_relevance', 'recall_positive']} for method in methods},
               'vs_minilm_ndcg5': {'wins': sum(c['difference'] > 1e-12 for c in cases),
                                  'ties': sum(abs(c['difference']) <= 1e-12 for c in cases),
                                  'losses': sum(c['difference'] < -1e-12 for c in cases)},
               'cases': cases,
               'limitations': ['Four development queries, no inference of general superiority.',
                               'Same conversation, aggregate baseline results previously known.',
                               'Whole-document model-generated relevance is not answer-quality evaluation.',
                               'Exact five required even when insufficient evidence; no abstention comparison.',
                               'No same-model relevance-only control or independent service snapshot.']}
    audit = {'passed': True, 'sealed_decisions_verified': 4, 'exact_original_candidate_views': 240,
             'all_four_cases_scored_no_replacement': True, 'independent_ndcg_formula_agreement': True,
             'original_baseline_metrics_recomputed': 24, 'prior_v13_delivery_files_unchanged': len(prior['artifact_files']),
             'selection_lock_sha256': sha(OUT / 'selection-lock.json'), 'analysis_script_sha256': sha(Path(__file__)),
             'evaluated_utc': datetime.now(timezone.utc).isoformat()}
    write(OUT / 'results.json', results)
    write(OUT / 'summary.json', summary)
    write(OUT / 'audit.json', audit)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
