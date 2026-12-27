"""Replay the static plans and independently verify frozen diagnostic outcomes."""
import json
from pathlib import Path
from run_mmqa_methods_diagnostic8 import run as r


def main():
    p = r.verify()
    for name, digest in r.load(r.OUT / 'inference-lock.json').items(): assert r.sha(r.OUT / name) == digest
    for name, digest in r.load(r.OUT / 'delivery-manifest.json').items(): assert r.sha(r.OUT / name) == digest
    compat = r.load(r.OUT / 'runtime-compatibility.json')
    assert r.sha(r.ROOT / compat['adapter']) == compat['adapter_sha256']
    fits = r.load(r.OUT / 'baseline-fit-audit-only.json')
    groupfile = r.ROOT / 'outputs/mmqa-population-budget-offline-20261119/group-folds-audit.json'
    groups = {x['qid']: x['group'] for x in r.load(groupfile)}
    test_qids = {q['qid'] for q in p['questions']}
    assert len(test_qids) == 8 and len({groups[q] for q in test_qids}) == 8
    assert not set(fits['train_groups']) & {groups[q] for q in test_qids}
    assert all(groups[q] not in fits['excluded_groups'] for q in fits['train_qids'])
    ranks = r.load(r.OUT / 'rankings.json')
    ordinary = r.load(r.OUT / 'ordinary-baselines.json')
    plans_checked, valid, failed = 0, 0, 0
    for file in (r.OUT / 'job-index').glob('*.json'):
        job = r.load(file); key, qid = job['job'], job['qid']
        valid_path = r.OUT / 'validated' / f'{key}.json'
        failure_path = r.OUT / 'failures' / f'{key}.json'
        if not valid_path.exists() and not failure_path.exists():
            assert job['stage'] == 'needs' or (r.OUT / 'failures' / f'{r.jid("needs", job["index"])}.json').exists()
            continue
        assert r.load(r.OUT / 'ui-completions' / f'{key}.json')['completed']
        if failure_path.exists(): failed += 1; continue
        valid += 1
        data = r.load(r.OUT / 'jobs' / key / 'input.json')
        response = r.load(r.OUT / 'jobs' / key / 'result.json')
        if job['stage'] == 'needs':
            r.app.validate_conditional_response(response, data)
            continue
        budget = int(job['stage'][1:])
        preview = r.features(data, data['frozen_requirements'])
        state, params = r.app.parse_parameters_v2(data, response, preview, r.config())
        saved = r.load(r.OUT / 'allocations' / str(budget) / f'{qid}.json')
        assert state == saved['state'] and preview == saved['preview']
        for arm, parameters in [('llm_state_default', r.app.fixed_parameters(state)), ('llm_parameters', params)]:
            plan = r.app.plan_static(state, parameters, preview, r.config())
            assert plan == saved['plans'][arm]['plan']
            if plan['action'] != 'review':
                k = plan['quotas']; assert min(k.values()) >= 2 and sum(k.values()) <= budget
                assert saved['plans'][arm]['selected_ids'] == ranks[qid]['text'][:k['text']] + ranks[qid]['image_clip'][:k['image']]
            plans_checked += 1
    qs = {q['qid']: q for q in r.parent.records(r.parent.DEV) if q['qid'] in test_qids}
    rows = r.load(r.OUT / 'evaluation/results.json')
    for row in rows:
        qid, budget, quota = row['qid'], row['budget'], row['quotas']
        support = {s: {v['doc_id'] for v in qs[qid]['supporting_context'] if v['doc_part'] == s} for s in ('text', 'image')}
        orders = {'text': ranks[qid]['text'], 'image': ranks[qid]['image_clip']}
        depths = {s: max(orders[s].index(doc) + 1 for doc in ids) for s, ids in support.items()}
        assert row['support_depths'] == depths
        assert row['annotation_feasible'] == (sum(max(2, d) for d in depths.values()) <= budget)
        if quota is None:
            assert row['covered'] is None
            continue
        if row['arm'] in ordinary[str(budget)]: assert quota == ordinary[str(budget)][row['arm']]
        selected = {s: set(orders[s][:quota[s]]) for s in support}
        assert row['covered'] == all(support[s] <= selected[s] for s in support)
        assert row['support_recall'] == sum(len(support[s] & selected[s]) for s in support) / sum(map(len, support.values()))
    paired = {}; costs = {}; cases = []
    for budget in r.BUDGETS:
        b = str(budget); paired[b] = {}; costs[b] = {}
        byqid = {q: {row['arm']: row for row in rows if row['qid'] == q and row['budget'] == budget} for q in test_qids}
        for arm in ('llm_state_default', 'llm_parameters'):
            complete = [v[arm] for v in byqid.values() if v[arm]['quotas'] is not None]
            costs[b][arm] = {'allocated': len(complete), 'selected_raw_records': sum(sum(x['quotas'].values()) for x in complete),
                'full_budget_same_completed_questions': budget * len(complete), 'early_stops': [{'qid': x['qid'], 'quotas': x['quotas'], 'covered': x['covered']} for x in complete if sum(x['quotas'].values()) < budget], 'exact_billed_tokens': None}
        for first, second in [('trained_fixed', 'llm_parameters'), ('statistical_logcdf', 'llm_parameters'), ('llm_state_default', 'llm_parameters')]:
            pairs = [(q, v[first], v[second]) for q, v in byqid.items() if v[first]['covered'] is not None and v[second]['covered'] is not None]
            paired[b][first + '_to_' + second] = {'pairs': len(pairs), 'gains': sorted(q for q, a, z in pairs if not a['covered'] and z['covered']),
                'losses': sorted(q for q, a, z in pairs if a['covered'] and not z['covered']), 'quota_changes': sum(a['quotas'] != z['quotas'] for q, a, z in pairs)}
        for q in p['questions']:
            v = byqid[q['qid']]
            cases.append(dict(q, budget=budget, support_depths=v['trained_fixed']['support_depths'],
                methods={a: {'quotas': x['quotas'], 'covered': x['covered']} for a, x in v.items()}))
    r.write(r.OUT / 'execution-audit.json', {'valid_model_outputs': valid, 'failed_model_outputs': failed, 'preserved_pre_input_transport_failures': 2,
        'replayed_static_plans': plans_checked, 'independent_coverage_rows': len(rows), 'baseline_training_group_isolation_verified': True,
        'paired': paired, 'costs': costs, 'audit_script_sha256': r.sha(Path(__file__)),
        'limits': 'Label-selected diagnostic; same original queues. UI receipts are not exhaustive machine tool audit. Raw records are not total tokens. No QA or online dynamic feedback tested.'})
    r.write(r.OUT / 'case-diagnostics.json', cases)
    print(json.dumps({'valid_model_outputs': valid, 'failed_model_outputs': failed, 'replayed_static_plans': plans_checked, 'paired': paired, 'costs': costs}))


if __name__ == '__main__': main()
