"""Frozen-output replay of explicit-title prefix endpoints; zero inference."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.conditioned_retrieval_plan import plan_static as old_plan
from activeprobe.conditioned_bound_prefix_plan import plan_static, action_candidates
from activeprobe.conditioned_prefix_budget import action_candidates as old_candidates

OUT = ROOT / 'outputs/mmqa-bound-endpoint-audit-20261122'
SOURCES = {
    'diagnostic8': ROOT / 'outputs/mmqa-methods-diagnostic8-20261120',
    'kimi6': ROOT / 'outputs/mmqa-kimi-new6-v2-20261120',
    'grok12': ROOT / 'outputs/mmqa-coverage-expansion12-20261120',
}


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name, data):
    with (OUT / name).open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    protocol = load(OUT / 'protocol.json')
    assert sha(ROOT / protocol['algorithm']) == protocol['algorithm_sha256']
    input_hashes = {}
    predictions = []
    defaults_replayed = 0
    for dataset, source in SOURCES.items():
        manifest = source / 'report-delivery-manifest.json'
        for rel, digest in load(manifest).items():
            assert sha(source / rel) == digest, source / rel
        input_hashes[str(manifest)] = sha(manifest)
        cfg_path = (source / 'allocator-config.json' if dataset == 'diagnostic8'
                    else ROOT / 'configs/mmqa-conditioned-budget-prototype-v2.json')
        cfg = load(cfg_path)
        input_hashes[str(cfg_path)] = sha(cfg_path)
        for file in sorted((source / 'allocations').rglob('*.json')):
            saved = load(file)
            if 'state' in saved:
                state, preview = saved['state'], saved['preview']
            else:
                snapshot = source / 'parameters' / file.name
                cached = load(snapshot)
                state, preview = cached['state'], cached['preview']
                input_hashes[str(snapshot)] = sha(snapshot)
            input_hashes[str(file)] = sha(file)
            for arm, values in saved['plans'].items():
                params = values['parameters']
                original = old_plan(state, params, preview, cfg)
                assert original == values['plan'], (dataset, file.name, arm)
                candidate = plan_static(state, params, preview, cfg)
                default = arm in ('fixed', 'llm_state_default')
                if default:
                    assert candidate == original
                    defaults_replayed += 1
                q = candidate['quotas']
                assert sum(q.values()) <= state['total_candidate_budget']
                assert all(state['observed_prefix_depths'][s] <= k <= state['queue_lengths'][s]
                           for s, k in q.items())
                for step in candidate['steps']:
                    a = step['selected']
                    assert a['raw_cost'] == a['end_rank'] - step['planned_depths_before'][a['source']]
                old_ends = {(a['source'], a['end_rank']) for a in old_candidates(state, params, preview)}
                new_ends = {(a['source'], a['end_rank']) for a in action_candidates(state, params, preview)}
                assert old_ends <= new_ends
                predictions.append({'dataset': dataset, 'qid': saved['qid'],
                    'budget': state['total_candidate_budget'], 'arm': arm, 'default_control': default,
                    'original_plan': original, 'candidate_plan': candidate,
                    'new_initial_endpoints': sorted(new_ends - old_ends)})
    # Freeze every decision before loading official supports for scoring.
    write('predictions.json', predictions)
    write('prediction-lock.json', {'algorithm': protocol['algorithm_sha256'],
        'script_sha256': sha(Path(__file__)), 'inputs': input_hashes,
        'predictions_sha256': sha(OUT / 'predictions.json')})
    with gzip.open(ROOT / 'data/mmqa/MMQA_dev.jsonl.gz', 'rt') as f:
        questions = {q['qid']: q for q in map(json.loads, f)}
    rankings = {name: load(source / 'rankings.json') for name, source in SOURCES.items()}
    rows = []
    for pred in predictions:
        rank = rankings[pred['dataset']][pred['qid']]
        orders = {'text': rank['text'], 'image': rank['image_clip']}
        support = {s: {x['doc_id'] for x in questions[pred['qid']]['supporting_context']
                       if x['doc_part'] == s} for s in orders}
        row = {k: v for k, v in pred.items() if k not in ('original_plan', 'candidate_plan')}
        for label in ('original', 'candidate'):
            plan = pred[label + '_plan']; quotas = plan['quotas']
            covered = (all(support[s] <= set(orders[s][:quotas[s]]) for s in orders)
                       if plan['action'] != 'review' else None)
            row[label] = {'quotas': quotas, 'action': plan['action'], 'covered': covered}
        rows.append(row)
    summaries = []
    for dataset, budget, arm in sorted({(r['dataset'], r['budget'], r['arm']) for r in rows}):
        subset = [r for r in rows if (r['dataset'], r['budget'], r['arm']) == (dataset, budget, arm)]
        summaries.append({'dataset': dataset, 'budget': budget, 'arm': arm, 'n': len(subset),
            'original_covered': sum(r['original']['covered'] is True for r in subset),
            'candidate_covered': sum(r['candidate']['covered'] is True for r in subset),
            'quota_changes': sum(r['original']['quotas'] != r['candidate']['quotas'] for r in subset),
            'gains': [r['qid'] for r in subset if r['candidate']['covered'] is True and r['original']['covered'] is False],
            'losses': [r['qid'] for r in subset if r['candidate']['covered'] is False and r['original']['covered'] is True]})
    write('results.json', rows)
    write('summary.json', {'new_model_calls': 0, 'plans_replayed': len(predictions),
        'default_plans_identical': defaults_replayed, 'groups': summaries,
        'interpretation_limit': 'Post-hoc development repair and historical regression replay; not fresh heldout validation.'})
    print(json.dumps(summaries))


if __name__ == '__main__':
    main()
