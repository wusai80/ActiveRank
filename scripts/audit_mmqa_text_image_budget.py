"""Independent actual-prefix scoring and grouped uncertainty for frozen pilot."""
import json
from collections import Counter
import numpy as np
import mmqa_text_image_budget as experiment
from inspect_mmqa_library_structure import records, DEV, sha


def main():
    e = experiment
    protocol = e.verify()
    results = e.load(e.OUT/'evaluation/results.json')
    summary = e.load(e.OUT/'evaluation/summary.json')
    rankings = e.load(e.SOURCE/'rankings.json')
    qs = {q['qid']: q for q in records(DEV)}
    jobs = e.load(e.OUT/'jobs.json')
    checks = 0
    for row in results:
        qid = row['qid']
        support = {s['doc_id'] for s in qs[qid]['supporting_context']}
        for budget in row['budgets'].values():
            for arm, quota in budget['allocations'].items():
                selected = set(rankings[qid]['text'][:quota['text']] + rankings[qid]['image_clip'][:quota['image']])
                assert (support <= selected) == budget['covered'][arm]
                checks += 1
        job = next(j for j in jobs if j['qid'] == qid)
        trace = e.transport.validate_trace(e.OUT/'calls'/job['job_id']/'stdout.jsonl', e.WORK/job['job_id'], reader=True)
        assert trace['response'] == row['response']
    groups = sorted({r['group'] for r in results})
    rng = np.random.default_rng(20261117)
    draws = rng.integers(0, len(groups), size=(5000, len(groups)))
    denominators = np.array([sum(r['group'] == g for r in results) for g in groups])
    report = {'actual_prefix_checks': checks, 'raw_traces_revalidated': len(results),
              'quota_responses_unmodified': True, 'groups': len(groups), 'budgets': {},
              'uncertainty': '5000 connected-document-group bootstrap draws, resampling groups with replacement and recomputing ratio over sampled query counts. Exploratory descriptive intervals; references are cross-fitted and not refit in each bootstrap. Not a confirmatory significance claim.',
              'audit_script_sha256': sha(__file__)}
    for b in e.BUDGETS:
        bs = str(b)
        delta = {}
        for arm in ['uniform', 'crossfit_fixed', 'statistical_greedy']:
            sums = np.array([sum(int(r['budgets'][bs]['covered']['llm_with_prior'])-int(r['budgets'][bs]['covered'][arm]) for r in results if r['group'] == g) for g in groups])
            samples = sums[draws].sum(axis=1)/denominators[draws].sum(axis=1)
            delta[arm] = {'difference_percentage_points': float(100*sums.sum()/len(results)),
                          'group_bootstrap_percentile95_percentage_points': (100*np.quantile(samples,[.025,.975])).tolist()}
        feasible = [r for r in results if r['budgets'][bs]['oracle_feasible']]
        missed = [r for r in feasible if not r['budgets'][bs]['covered']['llm_with_prior']]
        shortfall = Counter()
        for r in missed:
            quota = r['budgets'][bs]['allocations']['llm_with_prior']
            shortfall['+'.join(lib for lib, d in zip(e.LIBS,r['depths']) if quota[lib] < d)] += 1
        report['budgets'][bs] = {'differences': delta, 'feasible': len(feasible),
            'llm_covered_feasible': sum(r['budgets'][bs]['covered']['llm_with_prior'] for r in feasible),
            'feasible_miss_shortfall_source': dict(shortfall), 'feasible_missed_qids': [r['qid'] for r in missed],
            'llm_wins_vs_crossfit_fixed': [r['qid'] for r in results if r['budgets'][bs]['covered']['llm_with_prior'] and not r['budgets'][bs]['covered']['crossfit_fixed']],
            'llm_losses_vs_crossfit_fixed': [r['qid'] for r in results if not r['budgets'][bs]['covered']['llm_with_prior'] and r['budgets'][bs]['covered']['crossfit_fixed']]}
        assert len(feasible) == summary['budgets'][bs]['oracle']
    e.save(e.OUT/'independent-audit.json', report)
    e.save(e.OUT/'audit-manifest.json', {str(p.relative_to(e.OUT)): sha(p) for p in e.OUT.rglob('*') if p.is_file()})
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
