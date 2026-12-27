"""Label-only offline budget diagnostic on frozen queues; never an allocator.

Computes feasible quota intervals analytically. No LLM, encoder, query rewrite,
parameter fitting or replay of B8 model decisions at other budgets.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-budget-headroom34-20261120'
ORIGINAL = ROOT / 'outputs/mmqa-allocation-suitability-20261117/rankings.json'
DEV = ROOT / 'data/mmqa/MMQA_dev.jsonl.gz'
GROUPS = ROOT / 'outputs/mmqa-population-budget-offline-20261119/group-folds-audit.json'
COHORTS = {
    'prior16_grok': ('mmqa-active-fusion-20261119', 'delivery-manifest.json', 16),
    'new12_grok': ('mmqa-coverage-expansion12-20261120', 'report-delivery-manifest.json', 12),
    'new6_kimi': ('mmqa-kimi-new6-v2-20261120', 'report-delivery-manifest.json', 6),
}
CATEGORIES = ('uniform_sufficient', 'allocation_opportunity', 'prefix_unreachable')


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, data):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')


def support_depths(question, rankings):
    result = {}
    for source, key in [('text', 'text'), ('image', 'image_clip')]:
        order = rankings[key]
        assert len(order) == len(set(order)), 'Duplicate queue records'
        wanted = {r['doc_id'] for r in question['supporting_context'] if r['doc_part'] == source}
        assert wanted, 'Not a native text-image question'
        positions = {doc: i + 1 for i, doc in enumerate(order)}
        result[source] = max(positions[d] for d in wanted) if wanted <= positions.keys() else None
    return result


def classify(depths, budget, floor=2):
    assert budget >= 2 * floor and budget % 2 == 0 and floor >= 1
    present = all(v is not None for v in depths.values())
    minimum = sum(max(floor, v) for v in depths.values()) if present else None
    feasible = minimum is not None and minimum <= budget
    uniform = present and all(v <= budget // 2 for v in depths.values())
    low = max(floor, depths['text']) if feasible else None
    high = budget - max(floor, depths['image']) if feasible else None
    category = 'uniform_sufficient' if uniform else 'allocation_opportunity' if feasible else 'prefix_unreachable'
    return {'category': category, 'uniform_covered': uniform, 'annotation_feasible': feasible,
            'minimum_budget': minimum, 'text_quota_interval_at_full_budget': [low, high] if feasible else None,
            'needs_more_source': ('text' if depths['text'] > budget // 2 else 'image') if category == 'allocation_opportunity' else None,
            'oracle_raw_record_saving_if_feasible': budget - minimum if feasible else None,
            'missing_support_from_corpus': not present}


def best_shared_split(rows, budget, floor):
    """Interval overlap sweep, using labels: descriptive upper bound only."""
    events = Counter({floor: 0, budget - floor + 1: 0})
    for r in rows:
        interval = r['text_quota_interval_at_full_budget']
        if interval:
            lo, hi = interval
            events[lo] += 1
            events[hi + 1] -= 1
    points = sorted(events)
    count = 0
    segments = []
    for i, start in enumerate(points[:-1]):
        count += events[start]
        end = min(points[i + 1] - 1, budget - floor)
        if start <= end:
            segments.append({'text_quota_interval': [start, end], 'covered': count})
    best = max(s['covered'] for s in segments)
    return {'covered': best, 'optimal_text_quota_intervals': [s['text_quota_interval'] for s in segments if s['covered'] == best],
            'label_optimized_not_deployable_result': True}


def summarize(rows, budget, floor):
    counts = Counter(r['category'] for r in rows)
    oracle = sum(r['annotation_feasible'] for r in rows)
    best = best_shared_split(rows, budget, floor)
    return {'n': len(rows), 'categories': {c: counts[c] for c in CATEGORIES},
            'annotation_feasible': oracle,
            'allocation_opportunity_fraction': counts['allocation_opportunity'] / len(rows) if rows else None,
            'opportunity_directions': dict(Counter(r['needs_more_source'] for r in rows if r['category'] == 'allocation_opportunity')),
            'best_shared_split_audit_only': best,
            'oracle_gain_over_uniform': oracle - counts['uniform_sufficient'],
            'oracle_gain_over_best_shared_split': oracle - best['covered'],
            'oracle_raw_savings_across_feasible_only': sum(r['oracle_raw_record_saving_if_feasible'] or 0 for r in rows),
            'missing_support_questions': sum(r['missing_support_from_corpus'] for r in rows)}


def main():
    assert not OUT.exists()
    inputs = [ORIGINAL, DEV, GROUPS]
    assert sha(DEV) == '2e348ca574b2dc368e84671709689070f943a59f2e08e6b6e374705deb712d31'
    rewritten, cohorts, checks = {}, {}, {}
    for cohort, (folder, manifest, n) in COHORTS.items():
        root = ROOT / 'outputs' / folder
        for filename, digest in load(root / manifest).items():
            assert sha(root / filename) == digest, (cohort, filename)
        rankings = load(root / 'rankings.json')
        assert len(rankings) == n and not rewritten.keys() & rankings.keys()
        rewritten.update(rankings)
        cohorts.update({q: cohort for q in rankings})
        inputs += [root / manifest, root / 'rankings.json']
        checks[cohort] = len(load(root / manifest))
    assert len(rewritten) == 34
    original = load(ORIGINAL)
    population = {q: r for q, r in original.items() if 'text' in r and 'image_clip' in r}
    assert len(population) == 84 and rewritten.keys() <= population.keys()
    groups = {r['qid']: r['group'] for r in load(GROUPS)}
    # Commit scope before computing any outcomes. No query filtering by results.
    save('protocol.json', {
        'created_unix': time.time(), 'main_population': 'All34 existing need-rewritten questions, distinct union16+12+6; mixed Grok/Kimi development cohorts, not held out.',
        'primary_budgets': [4, 6, 8], 'primary_initial_floor_per_source': 2,
        'sensitivity_initial_floor_per_source': 1,
        'sensitivity_note': 'Floor1 changes the current2+2 observation protocol; diagnostic only, never pooled with primary results.',
        'comparisons': 'Original versus need-rewritten queues on same34. Remaining50 original-query queues reported separately, with no claim that their rewritten queues exist.',
        'class_definitions': {'uniform_sufficient': 'All annotated text/image support within half the budget per source.',
            'allocation_opportunity': 'Uniform misses support but some contiguous prefix allocation with the initial floor covers it.',
            'prefix_unreachable': 'Every permitted split misses at least one annotated support record.'},
        'feasibility': 'max(floor,text_depth)+max(floor,image_depth)<=budget; full-budget text-quota interval [max(floor,text_depth), budget-max(floor,image_depth)].',
        'static_reference': 'Label-optimized shared split via interval-overlap sweep; not a trained/deployable baseline or LLM performance.',
        'forbidden_claims': ['No new LLM/encoder calls or retraining.', 'No reuse of B8 decisions as B4/B6 performance.', 'Annotation upper bounds are not semantic sufficiency, runtime predictions, or QA accuracy.', 'Candidate count is not token cost.', 'Difficulty-selected cases are diagnostics, not representative efficacy estimates.'],
        'new_llm_calls': 0, 'new_embedding_calls': 0, 'ranking_changes': False,
        'inputs': {str(p): sha(p) for p in inputs},
        'code': {str(Path(__file__)): sha(Path(__file__)), str(ROOT / 'tests/test_mmqa_budget_headroom34.py'): sha(ROOT / 'tests/test_mmqa_budget_headroom34.py')},
        'source_manifest_verified_files': checks})
    save('sample-lock.json', {'qids': sorted(rewritten), 'cohorts': cohorts,
                             'remaining50': sorted(population.keys() - rewritten.keys())})
    with gzip.open(DEV, 'rt') as f:
        questions = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in population}
    assert len(questions) == 84
    rows = []
    for qid in sorted(population):
        methods = {'original': population[qid]}
        if qid in rewritten:
            methods['need_rewritten'] = rewritten[qid]
        for method, ranks in methods.items():
            depths = support_depths(questions[qid], ranks)
            for floor in (2, 1):
                for budget in (4, 6, 8):
                    rows.append({'qid': qid, 'cohort': cohorts.get(qid, 'remaining50'), 'group': groups[qid],
                        'method': method, 'budget': budget, 'floor': floor, 'support_depths': depths,
                        **classify(depths, budget, floor)})
    summary = {}
    scopes = ['all34', *COHORTS, 'remaining50']
    for scope in scopes:
        summary[scope] = {}
        for method in ('original', 'need_rewritten'):
            if scope == 'remaining50' and method == 'need_rewritten': continue
            summary[scope][method] = {}
            for floor in (2, 1):
                summary[scope][method][f'floor{floor}'] = {}
                for budget in (4, 6, 8):
                    subset = [r for r in rows if r['budget'] == budget and r['floor'] == floor and r['method'] == method and
                              ((scope == 'all34' and r['cohort'] != 'remaining50') or r['cohort'] == scope)]
                    summary[scope][method][f'floor{floor}'][str(budget)] = summarize(subset, budget, floor)
    transitions = {}
    for budget in (4, 6, 8):
        counts = Counter()
        pairs = []
        for qid in sorted(rewritten):
            r = {v['method']: v for v in rows if v['qid'] == qid and v['floor'] == 2 and v['budget'] == budget}
            counts[(r['original']['category'], r['need_rewritten']['category'])] += 1
            pairs.append({'qid': qid, 'from': r['original']['category'], 'to': r['need_rewritten']['category']})
        transitions[str(budget)] = {'matrix': [{'original': a, 'rewritten': b, 'count': n} for (a, b), n in sorted(counts.items())], 'pairs': pairs}
    diagnostics = []
    for row in rows:
        if row['method'] == 'need_rewritten' and row['floor'] == 2 and row['category'] == 'allocation_opportunity':
            diagnostics.append(dict(row, question=questions[row['qid']]['question'],
                diagnostic_only=True, not_for_model_input=True))
    remaining_groups = {groups[q] for q in population.keys() - rewritten.keys()}
    prior_groups = {groups[q] for q in rewritten}
    save('rows-audit-only.json', rows)
    save('summary.json', summary)
    save('retrieval-transitions.json', transitions)
    save('allocation-opportunities-audit-only.json', diagnostics)
    save('remaining-pool.json', {'questions': 50, 'resource_groups': len(remaining_groups),
        'group_disjoint_questions_from_prior34': sum(groups[q] not in prior_groups for q in population.keys() - rewritten.keys()),
        'group_disjoint_groups_from_prior34': len(remaining_groups - prior_groups),
        'need_rewritten_rankings_available': False, 'pristine_holdout_claim': False})
    # Independent prefix-set verification; exhaustive quota search only in audit,
    # never used as a runtime allocation policy or to fit parameters.
    checked = 0
    for row in rows:
        qid, b, floor = row['qid'], row['budget'], row['floor']
        ranks = rewritten[qid] if row['method'] == 'need_rewritten' else population[qid]
        support = {s: {r['doc_id'] for r in questions[qid]['supporting_context'] if r['doc_part'] == s} for s in ('text', 'image')}
        covers = lambda k: support['text'] <= set(ranks['text'][:k]) and support['image'] <= set(ranks['image_clip'][:b-k])
        successful = [k for k in range(floor, b-floor+1) if covers(k)]
        assert row['uniform_covered'] == covers(b//2)
        assert row['annotation_feasible'] == bool(successful)
        assert row['text_quota_interval_at_full_budget'] == ([min(successful), max(successful)] if successful else None)
        checked += 1
    for scope, methods in summary.items():
        for method, floors in methods.items():
            for fl, budgets in floors.items():
                for b, result in budgets.items():
                    assert sum(result['categories'].values()) == result['n']
                    assert result['categories']['uniform_sufficient'] <= result['best_shared_split_audit_only']['covered'] <= result['annotation_feasible']
    for section in ('inputs', 'code'):
        for filename, digest in load(OUT / 'protocol.json')[section].items(): assert sha(filename) == digest
    save('execution-audit.json', {'independent_prefix_set_checks': checked, 'unique_need_rewritten_queries': 34,
        'original_population_queries': 84, 'all_count_partitions_valid': True, 'input_and_code_hashes_unchanged': True,
        'no_new_llm_or_embedding_calls': True, 'no_runtime_quota_search': True})
    save('delivery-manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'all34': summary['all34'], 'remaining50_original': summary['remaining50'],
                      'diagnostic_rows': len(diagnostics), 'prefix_checks': checked}, ensure_ascii=False))


if __name__ == '__main__':
    main()
