"""Score frozen ordinary baselines while Kimi image transport is unavailable.

No substitute LLM outputs and no zero-filled model scores. This leaves the
full experiment evaluable when valid fresh model outputs become available.
"""
import json
from pathlib import Path
from run_mmqa_methods_diagnostic8 import run as r


def main():
    p = r.verify()
    for key in ('D01N', 'D02N'):
        assert not (r.OUT / 'jobs' / key / 'result.json').exists()
        assert not (r.OUT / 'jobs' / key / 'visual-receipt.json').exists()
    frozen = r.load(r.OUT / 'ordinary-baselines.json')
    fit = r.load(r.OUT / 'baseline-fit-audit-only.json')
    groups = {x['qid']: x['group'] for x in r.load(r.ROOT / 'outputs/mmqa-population-budget-offline-20261119/group-folds-audit.json')}
    qids = {q['qid'] for q in p['questions']}
    excluded = {groups[q] for q in qids}
    assert excluded == set(fit['excluded_groups'])
    assert not excluded & set(fit['train_groups'])
    depth_rows = [x for x in r.load(r.audit.OUT / 'rows-audit-only.json') if x['method'] == 'original' and x['budget'] == 8 and x['floor'] == 2]
    training = [x for x in depth_rows if x['group'] not in excluded]
    assert len(training) == 72 and {x['qid'] for x in training} == set(fit['train_qids'])
    for source in ('text', 'image'):
        bins = [.5] * 13
        for x in training:
            d = x['support_depths'][source]
            bins[min(d, 13)-1 if d is not None else 12] += 1
        assert [v/sum(bins) for v in bins] == fit['distributions'][source]
    for b in r.BUDGETS:
        assert r.statistical_quotas_with_floor(fit['distributions'], b, 2) == frozen[str(b)]['statistical_logcdf']
        # Independent training-only split check, never test-label optimization.
        scores = {k: sum(x['support_depths']['text'] is not None and x['support_depths']['image'] is not None and x['support_depths']['text'] <= k and x['support_depths']['image'] <= b-k for x in training) for k in range(2, b-1)}
        best = max(scores.values())
        k = min((k for k, score in scores.items() if score == best), key=lambda k: (abs(2*k-b), k))
        assert frozen[str(b)]['trained_fixed'] == {'text': k, 'image': b-k}
    r.write(r.OUT / 'ordinary-inference-lock.json', {'predictions_sha256': r.sha(r.OUT / 'ordinary-baselines.json'),
        'fit_sha256': r.sha(r.OUT / 'baseline-fit-audit-only.json'), 'rankings_sha256': r.sha(r.OUT / 'rankings.json'),
        'predictions_were_in_prepared_manifest_before_any_app_call': True,
        'model_outputs_available': 0})
    qs = {q['qid']: q for q in r.parent.records(r.parent.DEV) if q['qid'] in qids}
    ranks = r.load(r.OUT / 'rankings.json'); rows = []; checks = 0
    for b in r.BUDGETS:
        for arm, quota in frozen[str(b)].items():
            for q in p['questions']:
                qid = q['qid']; metric = r.parent.coverage(qs[qid], ranks[qid], quota, b)
                supports = {s: {v['doc_id'] for v in qs[qid]['supporting_context'] if v['doc_part'] == s} for s in ('text', 'image')}
                selected = {'text': set(ranks[qid]['text'][:quota['text']]), 'image': set(ranks[qid]['image_clip'][:quota['image']])}
                independent = all(supports[s] <= selected[s] for s in supports)
                assert metric['covered'] == independent
                assert metric['support_recall'] == sum(len(supports[s] & selected[s]) for s in supports)/sum(map(len, supports.values()))
                rows.append({'qid': qid, 'budget': b, 'arm': arm, 'quotas': quota, **metric})
                checks += 1
    summary = {str(b): {arm: dict(r.parent.summarize([x for x in rows if x['budget'] == b and x['arm'] == arm]),
        quota=quota, selected_raw_records=b*len(qids), new_model_calls=0) for arm, quota in frozen[str(b)].items()} for b in r.BUDGETS}
    r.write(r.OUT / 'ordinary-evaluation/results.json', rows)
    r.write(r.OUT / 'ordinary-evaluation/summary.json', summary)
    r.write(r.OUT / 'ordinary-evaluation/validation.json', {'independent_support_set_checks': checks,
        'training_questions': len(training), 'test_group_exclusion_verified': True, 'training_only_best_split_reproduced': True,
        'statistical_distributions_and_quotas_reproduced': True, 'test_labels_used_to_fit_baselines': False,
        'baseline_predicted_before_app_results': True, 'script_sha256': r.sha(Path(__file__))})
    print(json.dumps(summary))


if __name__ == '__main__': main()
