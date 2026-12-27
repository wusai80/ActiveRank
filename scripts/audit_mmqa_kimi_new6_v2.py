"""Independent file/plan/coverage checks after the Kimi new-six inference lock."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mmqa_kimi_new6_v2 as run


def audit():
    p = run.verify()
    out = run.OUT
    for name, digest in run.load(out / 'inference-lock.json').items():
        assert run.sha(out / name) == digest, name
    for name, digest in run.load(out / 'delivery-manifest.json').items():
        assert run.sha(out / name) == digest, name
    sample = run.load(out / 'sample-lock.json')
    qids = {q['qid'] for q in p['questions']}
    assert len(qids) == 6 and not qids & set(sample['prior28'])
    groups = {r['qid']: r['group'] for r in run.load(run.ROOT / 'outputs/mmqa-population-budget-offline-20261119/group-folds-audit.json')}
    assert len({groups[q] for q in qids}) == 6
    assert not {groups[q] for q in qids} & {groups[q] for q in sample['prior28']}
    ranks = run.load(out / 'rankings.json')
    affinity = run.load(out / 'affinity-traces-no-labels.json')
    counts = {'tasks': 0, 'valid_tasks': 0, 'failed_tasks': 0, 'replayed_plans': 0,
              'title_bindings': 0, 'quota_differences_between_parameter_arms': 0}
    for file in sorted((out / 'job-index').glob('*.json')):
        job = run.load(file); key = job['job']; qid = job['qid']
        counts['tasks'] += 1
        assert (out / 'ui-launches' / f'{key}.json').exists()
        assert run.load(out / 'ui-completions' / f'{key}.json')['completed'] is True
        valid = out / 'validated' / f'{key}.json'
        if not valid.exists():
            assert (out / 'failures' / f'{key}.json').exists()
            counts['failed_tasks'] += 1
            continue
        counts['valid_tasks'] += 1
        data = run.load(out / 'jobs' / key / 'input.json')
        response = run.load(out / 'jobs' / key / 'result.json')
        if job['stage'] == 'needs':
            run.validate_conditional_response(response, data)
        elif job['stage'] == 'queries':
            run.validate_queries(response, data)
        else:
            preview = run.archived_preview(data, ranks[qid], affinity[qid])
            state, params = run.parse_parameters_v2(data, response, preview, run.load(run.CONFIG))
            saved = run.load(out / 'allocations' / f'{qid}.json')
            assert saved['state'] == state and saved['preview'] == preview
            for needs in response['parameters']['hypotheses'].values():
                counts['title_bindings'] += sum(len(v['native_title_ids']) for v in needs.values())
            for arm, values in [('fixed', run.fixed_parameters(state)), ('kimi_parameters', params)]:
                replay = run.plan_static(state, values, preview, run.load(run.CONFIG))
                assert saved['plans'][arm]['plan'] == replay
                if replay['action'] != 'review':
                    k = replay['quotas']
                    assert sum(k.values()) <= 8 and min(k.values()) >= 2
                    assert saved['plans'][arm]['selected_ids'] == ranks[qid]['text'][:k['text']] + ranks[qid]['image_clip'][:k['image']]
                counts['replayed_plans'] += 1
            counts['quota_differences_between_parameter_arms'] += saved['plans']['fixed']['plan'].get('quotas') != saved['plans']['kimi_parameters']['plan'].get('quotas')
    assert counts['tasks'] <= 18
    qs = {q['qid']: q for q in run.parent.records(run.parent.DEV) if q['qid'] in qids}
    original = run.load(run.parent.ORIGINAL)
    rows = run.load(out / 'evaluation/results.json')
    byqid = {q: {r['arm']: r for r in rows if r['qid'] == q} for q in qids}
    for row in rows:
        if row['arm'] != 'original_uniform_4_4' and row['qid'] not in ranks:
            assert row['covered'] is None
            continue
        ranking = original[row['qid']] if row['arm'] == 'original_uniform_4_4' else ranks[row['qid']]
        quota = {'text': 4, 'image': 4} if row['arm'] == 'original_uniform_4_4' else row['quotas']
        supports = {s: {r['doc_id'] for r in qs[row['qid']]['supporting_context'] if r['doc_part'] == s} for s in ('text', 'image')}
        orders = {'text': ranking['text'], 'image': ranking['image_clip']}
        depths = {s: max([orders[s].index(d) + 1 for d in supports[s]]) if supports[s] <= set(orders[s]) else None for s in supports}
        assert row['support_depths'] == depths
        minimum = sum(max(2, d) for d in depths.values()) if all(d is not None for d in depths.values()) else None
        assert row['minimum_budget_with_initial2_each'] == minimum
        assert row['annotation_feasible'] == (minimum is not None and minimum <= 8)
        if quota is None:
            assert row['covered'] is None
        else:
            selected = {s: set(orders[s][:quota[s]]) for s in supports}
            assert row['covered'] == all(supports[s] <= selected[s] for s in supports)
            assert row['support_recall'] == sum(len(supports[s] & selected[s]) for s in supports) / sum(map(len, supports.values()))
    paired = {}
    for first, second in [('original_uniform_4_4', 'need_uniform_4_4'), ('need_uniform_4_4', 'kimi_parameters'), ('fixed', 'kimi_parameters')]:
        pairs = [(q, r[first], r[second]) for q, r in byqid.items() if r[first]['covered'] is not None and r[second]['covered'] is not None]
        paired[f'{first}_to_{second}'] = {'completed_pairs': len(pairs),
            'gains': [q for q, a, b in pairs if not a['covered'] and b['covered']],
            'losses': [q for q, a, b in pairs if a['covered'] and not b['covered']]}
    costs = {}
    for arm in ('fixed', 'kimi_parameters'):
        allocated = [r for r in rows if r['arm'] == arm and r.get('quotas') is not None]
        costs[arm] = {'allocated_questions': len(allocated),
            'selected_raw_records': sum(sum(r['quotas'].values()) for r in allocated),
            'uniform_raw_records_same_questions': 8 * len(allocated),
            'early_stops': [{'qid': r['qid'], 'quotas': r['quotas'], 'covered': r['covered']} for r in allocated if sum(r['quotas'].values()) < 8],
            'app_exact_tokens': None,
            'excludes_original_rewrite_preview_and_metadata': True}
    report = {'counts': counts, 'independently_checked_coverage_rows': len(rows), 'paired': paired,
              'costs': costs, 'audit_script_sha256': run.sha(Path(__file__)),
              'limits': 'App UI and visual receipts are not an exhaustive machine tool/session trace. Coverage is annotated support, not answer accuracy or semantic sufficiency. Six exposed-development questions; no held-out superiority claim.'}
    run.write(out / 'execution-audit.json', report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    audit()
