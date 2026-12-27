"""Frozen-queue development budget selection, no new model inference."""
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import mmqa_budget_headroom34 as prior

ROOT = prior.ROOT
SOURCE = prior.OUT
OUT = ROOT / 'outputs/mmqa-budget-8-12-16-20261120'
BUDGETS = (8, 12, 16)
load, sha = prior.load, prior.sha


def save(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def subset(rows, scope, method, budget):
    return [r for r in rows if r['method'] == method and r['budget'] == budget and (
        scope == 'all84' or (scope == 'all34' and r['cohort'] != 'remaining50') or r['cohort'] == scope)]


def main():
    assert not OUT.exists()
    for name, digest in load(SOURCE / 'report-delivery-manifest.json').items():
        assert sha(SOURCE / name) == digest, name
    for section in ('inputs', 'code'):
        for filename, digest in load(SOURCE / 'protocol.json')[section].items():
            assert sha(filename) == digest, filename
    save('protocol.json', {
        'created_unix': time.time(), 'requested_budgets': list(BUDGETS), 'initial_floor_per_source': 2,
        'primary_scope': 'All34 frozen need-rewritten queues, same queries at every budget.',
        'secondary_scopes': 'Original queues on same34, all84 and remaining50; all three rewriting cohorts separately.',
        'selection_rule_before_outcomes': 'On primary34 need-rewritten queues: maximize oracle coverage minus label-optimized best shared split; then maximize oracle minus uniform; then prefer smaller budget. Report every requested budget and ties, with other populations as sensitivity only.',
        'selection_limit': 'Select a development diagnostic budget, not the budget where actual LLM performance is best. No new actual allocator or answer results at12/16.',
        'metadata_horizon_note': 'Current routing metadata exposes ranks only through8. Audit counts opportunity cases needing support beyond8; this is a signal-visibility limitation, not a hard raw-reading limit.',
        'labels': 'Only offline support-depth and coverage bounds; no label-conditioned inference or runtime quota search.',
        'new_llm_calls': 0, 'new_embedding_calls': 0, 'ranking_changes': False,
        'inputs': {str(p): sha(p) for p in [SOURCE / 'report-delivery-manifest.json', SOURCE / 'rows-audit-only.json', prior.ORIGINAL, prior.DEV]},
        'code': {str(p): sha(p) for p in [Path(__file__), Path(prior.__file__)]}})
    base = [r for r in load(SOURCE / 'rows-audit-only.json') if r['floor'] == 2 and r['budget'] == 8]
    assert len(base) == 118 and len({(r['qid'], r['method']) for r in base}) == 118
    rows = []
    for old in base:
        for budget in BUDGETS:
            row = {k: old[k] for k in ('qid', 'cohort', 'group', 'method', 'support_depths')}
            row.update(budget=budget, floor=2, **prior.classify(old['support_depths'], budget, 2))
            row['support_beyond_metadata_rank8'] = any(d is not None and d > 8 for d in old['support_depths'].values())
            rows.append(row)
    summary = {}
    split_checks = 0
    for scope in ['all34', *prior.COHORTS, 'remaining50', 'all84']:
        summary[scope] = {}
        for method in ('original', 'need_rewritten'):
            if scope in ('remaining50', 'all84') and method == 'need_rewritten': continue
            summary[scope][method] = {}
            for budget in BUDGETS:
                selected = subset(rows, scope, method, budget)
                result = prior.summarize(selected, budget, 2)
                result['opportunities_beyond_metadata_rank8'] = sum(r['category'] == 'allocation_opportunity' and r['support_beyond_metadata_rank8'] for r in selected)
                result['opportunity_resource_groups'] = len({r['group'] for r in selected if r['category'] == 'allocation_opportunity'})
                # Independent verification of interval sweep at every quota.
                counts = {k: sum(r['text_quota_interval_at_full_budget'] is not None and r['text_quota_interval_at_full_budget'][0] <= k <= r['text_quota_interval_at_full_budget'][1] for r in selected) for k in range(2, budget-1)}
                best = result['best_shared_split_audit_only']
                assert max(counts.values()) == best['covered']
                assert {k for lo, hi in best['optimal_text_quota_intervals'] for k in range(lo, hi+1)} == {k for k, count in counts.items() if count == max(counts.values())}
                result['shared_split_coverage_audit_only'] = {str(k): v for k, v in counts.items()}
                summary[scope][method][str(budget)] = result
                split_checks += 1
    primary = summary['all34']['need_rewritten']
    chosen = max(BUDGETS, key=lambda b: (primary[str(b)]['oracle_gain_over_best_shared_split'], primary[str(b)]['oracle_gain_over_uniform'], -b))
    per_scope = {scope: {method: max(BUDGETS, key=lambda b: (values[str(b)]['oracle_gain_over_best_shared_split'], values[str(b)]['oracle_gain_over_uniform'], -b)) for method, values in methods.items()} for scope, methods in summary.items()}
    # Rebuild coverage directly from official support sets and full frozen queues.
    original = load(prior.ORIGINAL)
    rewritten = {}
    for folder, _, _ in prior.COHORTS.values(): rewritten.update(load(ROOT / 'outputs' / folder / 'rankings.json'))
    with gzip.open(prior.DEV, 'rt') as f:
        qs = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in original}
    coverage_checks = 0
    for row in rows:
        qid, budget = row['qid'], row['budget']
        ranks = rewritten[qid] if row['method'] == 'need_rewritten' else original[qid]
        assert prior.support_depths(qs[qid], ranks) == row['support_depths']
        support = {s: {r['doc_id'] for r in qs[qid]['supporting_context'] if r['doc_part'] == s} for s in ('text', 'image')}
        def covers(k):
            return support['text'] <= set(ranks['text'][:k]) and support['image'] <= set(ranks['image_clip'][:budget-k])
        passing = [k for k in range(2, budget-1) if covers(k)]
        assert row['uniform_covered'] == covers(budget//2)
        assert row['annotation_feasible'] == bool(passing)
        assert row['text_quota_interval_at_full_budget'] == ([min(passing), max(passing)] if passing else None)
        coverage_checks += 1
    # Budget8 must reproduce the previous audit exactly for all old scopes.
    old_summary = load(SOURCE / 'summary.json')
    for scope, methods in old_summary.items():
        for method, floors in methods.items():
            for key, value in floors['floor2']['8'].items():
                assert summary[scope][method]['8'][key] == value, (scope, method, key)
    opportunities = [dict(r, question=qs[r['qid']]['question'], not_for_model_input=True) for r in rows if r['method'] == 'need_rewritten' and r['category'] == 'allocation_opportunity']
    transitions = {}
    for first, second in ((8, 12), (12, 16)):
        before = {r['qid']: r for r in subset(rows, 'all34', 'need_rewritten', first)}
        after = {r['qid']: r for r in subset(rows, 'all34', 'need_rewritten', second)}
        counts = Counter((before[q]['category'], after[q]['category']) for q in before)
        transitions[f'{first}_to_{second}'] = [{'before': a, 'after': b, 'count': n} for (a, b), n in sorted(counts.items())]
    save('rows-audit-only.json', rows)
    save('summary.json', summary)
    save('allocation-opportunities-audit-only.json', opportunities)
    save('budget-transitions.json', transitions)
    save('budget-selection.json', {'recommended_development_budget': chosen, 'selection_rule': load(OUT / 'protocol.json')['selection_rule_before_outcomes'],
        'per_scope_sensitivity': per_scope, 'actual_llm_effectiveness_measured': False,
        'not_held_out': True, 'new_llm_calls': 0})
    for section in ('inputs', 'code'):
        for filename, digest in load(OUT / 'protocol.json')[section].items(): assert sha(filename) == digest
    save('execution-audit.json', {'independent_support_prefix_checks': coverage_checks, 'shared_split_sweep_checks': split_checks,
        'budget8_reproduced_prior_audit': True, 'hashes_unchanged': True, 'new_llm_calls': 0})
    save('delivery-manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'primary34': primary, 'remaining50_original': summary['remaining50']['original'],
        'all84_original': summary['all84']['original'], 'selection': load(OUT / 'budget-selection.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
