"""Descriptive allocation geometry on frozen data; no fitted policy or LLM calls.

Two cohorts retain separate retrieval/filter conditions. Gold-derived feasible
intervals describe headroom only and are not available to an online allocator.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-allocation-regularity-20261125'
BUDGET = 30
HORIZON = 36


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, obj):
    with (OUT / name).open('x') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def geometry(rows, field, budget):
    details, categories = [], Counter()
    for row in rows:
        raw = row[field]
        need = {s: None if raw[s] is None else max(2, raw[s]) for s in ('text', 'image')}
        interval = None
        if any(v is None or v > HORIZON for v in need.values()):
            category = 'unreachable_under_frozen_queue_or_filter'
        elif sum(need.values()) > budget:
            category = 'insufficient_total_budget'
        else:
            # Integer quotas, at least two per source, per-source horizon cap.
            lo = max(need['text'], budget - HORIZON)
            hi = min(budget - need['image'], HORIZON)
            interval = dict(min_text=lo, max_text=hi, integer_choices=hi-lo+1)
            text_equal = budget // 2
            if need['text'] <= text_equal and need['image'] <= budget-text_equal:
                category = 'equal_split_covers'
            elif need['text'] > text_equal:
                category = 'recoverable_text_deficit'
            else:
                category = 'recoverable_image_deficit'
            # Directly enumerate quota outcomes as an independent check of the
            # algebra, only in this oracle audit, never as an online method.
            enumerated = [t for t in range(max(2, budget-HORIZON), min(HORIZON, budget-2)+1)
                          if t >= need['text'] and budget-t >= need['image']]
            assert enumerated == list(range(lo, hi+1))
        categories[category] += 1
        details.append(dict(qid=row['qid'], needs=need, category=category, feasible_text_interval=interval))
    feasible = [r for r in details if r['feasible_text_interval'] is not None]
    summary = dict(n=len(rows), categories=dict(categories), feasible=len(feasible),
        median_unused_budget_at_minimum=median(budget-sum(r['needs'].values()) for r in feasible),
        at_least_11_feasible_integer_splits=sum(r['feasible_text_interval']['integer_choices']>=11 for r in feasible),
        at_most_3_feasible_integer_splits=sum(r['feasible_text_interval']['integer_choices']<=3 for r in feasible))
    return summary, details


def main():
    assert not OUT.exists()
    OUT.mkdir()
    sources = {
        'raw256': ROOT/'outputs/mmqa-offline256-coverage-20261125/per-question-depths.json',
        'filtered64': ROOT/'outputs/mmqa-wide64-allocation-gap-20261125/per-question.json',
        'posthoc_fixed': ROOT/'outputs/mmqa-offline256-coverage-20261125/posthoc-global-fixed-audit.json'}
    pins = {str(p.relative_to(ROOT)): digest(p) for p in [*sources.values(), Path(__file__)]}
    write('protocol.json', dict(posthoc_descriptive=True, new_llm_calls=0, budget=BUDGET, horizon=HORIZON,
        inputs_sha256=pins, purpose='Describe robust allocation geometry, not propose per-case patches.',
        cautions=['Gold ranks are evaluation-only; no online predictability established.',
                  '64 uses frozen per-question filters;256 uses raw original-query rankings. Do not pool effect sizes.',
                  'Both cohorts have already been examined; recurrence is descriptive, not held-out confirmation.',
                  'Necessary annotated support coverage is not answer accuracy or exhaustive semantic sufficiency.',
                  'For two sources at fixed B, a feasible equal-split miss has only one deficient source by arithmetic. This is not an empirical discovery.']))
    results, details = {}, {}
    for name, field in [('raw256','required_depths'),('filtered64','minimum_paid')]:
        results[name], details[name] = geometry(load(sources[name]), field, BUDGET)
    assert results['raw256']['feasible'] == 98
    assert results['filtered64']['feasible'] == 27
    assert results['raw256']['categories']['equal_split_covers'] == 75
    assert results['filtered64']['categories']['equal_split_covers'] == 20
    rows = load(sources['raw256'])
    def covered(t, i):
        return {r['qid'] for r in rows if max(2,r['required_depths']['text'])<=t
                and max(2,r['required_depths']['image'])<=i}
    equal = covered(15,15)
    fixed = load(sources['posthoc_fixed'])['budgets']['30']
    fixed_checks = []
    for q in fixed['best_quotas']:
        selected = covered(q['text'],q['image'])
        assert len(selected) == q['covered'] == 79
        fixed_checks.append(dict(text=q['text'],image=q['image'],covered=len(selected),
            gains_over_equal=sorted(selected-equal),losses_vs_equal=sorted(equal-selected),
            gains=len(selected-equal),losses=len(equal-selected)))
    results['posthoc_best_fixed_tradeoffs_raw256'] = fixed_checks
    results['raw256_budget_sensitivity'] = {
        str(b):geometry(rows,'required_depths',b)[0] for b in (8,12,16,20,30)}
    actual = load(sources['filtered64'])
    method_gaps = {}
    for method in ('static','dynamic'):
        categories = Counter()
        for r in actual:
            if not r['oracle_covered']:
                continue
            deficient = [s for s in ('text','image') if r['minimum_paid'][s]>r['methods'][method]['paid'][s]]
            assert (not deficient) == r['methods'][method]['covered']
            categories['covered' if not deficient else '+'.join(deficient)+'_short'] += 1
        method_gaps[method] = dict(categories)
    results['actual64_within_oracle_feasible_subset'] = method_gaps
    results['interpretation'] = {
        'observed':'Many feasible questions accept a broad quota interval; remaining misses require query-dependent direction, not a global preference for images or text.',
        'modeling_target':'Estimate a joint distribution over sufficient reading depths conditioned on question needs and permitted observations; choose quotas maximizing the probability of joint sufficiency under B. Do not assume source independence or substitute summed relevance for joint sufficiency.',
        'not_established':['Whether permitted scores or previews predict the missing-source direction.',
                           'Whether LLM need/relationship judgments add value beyond ordinary statistics.',
                           'Whether real feedback improves that estimate on unseen questions.'],
        'validation_rule':'Develop on exposed cases, freeze features/model/parameters, then compare on untouched questions with ordinary controls and all failures retained. Do not tune on individual gold ranks. No new training or rollout performed.'}
    write('per-question-intervals.json', details)
    write('summary.json', results)
    assert all(digest(ROOT/p)==h for p,h in pins.items())
    print(json.dumps({k:v for k,v in results.items() if k in ('raw256','filtered64','actual64_within_oracle_feasible_subset')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
