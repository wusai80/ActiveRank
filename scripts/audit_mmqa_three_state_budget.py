"""Audit group isolation, replayable statistical cards, scope and LLM quotas."""
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax

import mmqa_three_state_budget as run
from inspect_mmqa_library_structure import sha
from mmqa_need_guided import save


def main():
    out = run.OUT; load = run.load; protocol = run.verify()
    assert load(out / 'status.json')['phase'] == 'completed'
    for name, digest in load(out / 'manifest.json').items():
        assert sha(out / name) == digest
    exclusions = load(out / 'exclusion-audit.json')
    for name, digest in exclusions['sources'].items():
        assert sha(name) == digest
    data = load(out / 'dataset-audit-only.json')
    by_key = {(r['qid'], r['library']): r for r in data}
    model = load(out / 'statistical-model.json')
    groups = {s: {tuple(r['group']) for r in data if r['split'] == s} for s in ('train', 'calibration', 'test')}
    for a, b in [('train', 'calibration'), ('train', 'test'), ('calibration', 'test')]:
        assert groups[a].isdisjoint(groups[b])
    # Replay each forecast from frozen coefficients and permitted input features.
    x = (np.array([r['features'] for r in data]) - np.array(model['mean'])) / np.array(model['scale'])
    raw = np.zeros((len(data), 9))
    raw[:, np.array(model['classes']) - 1] = softmax(x @ np.array(model['coef']).T + np.array(model['intercept']), axis=1)
    prior = np.array([model['queue_priors'][r['library']] for r in data])
    replay = (1 - model['prior_mix_alpha']) * raw + model['prior_mix_alpha'] * prior
    assert np.allclose(replay, [r['probabilities'] for r in data], atol=1e-10)
    selection = {r['qid']: r for r in load(out / 'selection-audit-only.json')}
    assert not set(selection) & set(exclusions['excluded_qids'])
    calls = []; cases = []
    rows = {r['qid']: r for r in load(out / 'evaluation/results.json')}
    for j in load(out / 'jobs.json'):
        qid = j['qid']; job = j['job_id']; directory = out / 'calls' / job
        start = load(directory / 'started.json'); validated = load(directory / 'validated.json')
        assert start['model'] == protocol['model'] and start['prompt'] == protocol['prompt']
        payload = load(out / 'inputs' / (job + '.json'))
        assert start['input_sha256'] == sha(out / 'inputs' / (job + '.json'))
        assert sha(directory / 'stdout.jsonl') == validated['trace_sha256']
        trace = run.transport.validate_trace(directory / 'stdout.jsonl', run.WORK / job, True)
        assert trace['response'] == validated['response'] == rows[qid]['response']
        assert trace['opened_images'] == 2
        assert set(payload) == {'question', 'budget_records', 'candidate_horizon_per_source', 'libraries',
                                'retrieval_description', 'documents', 'images', 'statistical_reference'}
        assert len(payload['documents']) == len(payload['images']) == 2
        for lib in run.LIBS:
            record = by_key[qid, lib]; assert record['split'] == 'test'
            p = record['probabilities']; ref = payload['statistical_reference'][lib]
            assert ref['state_probabilities'] == run.probability.three_states(p)
            assert ref['probability_complete_by_depth_0_to_8'] == run.probability.cdf(p)
            for extra in (1, 2, 4, 6):
                assert ref['conditional_recovery_if_currently_incomplete'][str(extra)] == run.probability.recovery_probability(p, 2, extra)
        assert rows[qid]['allocations']['llm_with_statistics'] == validated['response']['quotas']
        for arm, quotas in rows[qid]['allocations'].items():
            assert sum(quotas.values()) == 8
            assert rows[qid]['all_support'][arm] == all(quotas[lib] >= by_key[qid, lib]['depth'] for lib in run.LIBS)
        calls.append(validated['session_id'])
        cases.append({'qid': qid, 'question': payload['question'], 'stratum': selection[qid]['sample_stratum'],
                      'true_states_audit_only': {lib: run.STATES[run.label_state(by_key[qid, lib]['depth'])] for lib in run.LIBS},
                      'depths_audit_only': rows[qid]['required_depths_audit_only'],
                      'quotas': rows[qid]['allocations'], 'all_support': rows[qid]['all_support'],
                      'llm_sources': validated['response']['sources'], 'llm_reason': validated['response']['allocation_reason']})
    assert len(calls) == len(set(calls)) == protocol['call_cap']
    summary = load(out / 'evaluation/summary.json')
    statistical = load(out / 'statistical-test-evaluation.json')
    paired = {}
    for baseline in ('statistical', 'fixed_1_7', 'fixed_2_6', 'fixed_4_4'):
        paired[baseline] = {'wins': [r['qid'] for r in cases if r['all_support']['llm_with_statistics'] and not r['all_support'][baseline]],
                            'losses': [r['qid'] for r in cases if not r['all_support']['llm_with_statistics'] and r['all_support'][baseline]]}
    test_qids = sorted({r['qid'] for r in data if r['split'] == 'test'})
    full_test_counts = {'statistical': 0, 'fixed_1_7': 0, 'fixed_2_6': 0, 'fixed_4_4': 0, 'any_budget8_prefix_feasible': 0}
    for qid in test_qids:
        depth = {lib: by_key[qid, lib]['depth'] for lib in run.LIBS}
        allocations = {'statistical': run.probability.statistical_quotas({lib: by_key[qid, lib]['probabilities'] for lib in run.LIBS}),
                       'fixed_1_7': {'table': 1, 'image': 7}, 'fixed_2_6': {'table': 2, 'image': 6}, 'fixed_4_4': {'table': 4, 'image': 4}}
        for arm, quota in allocations.items():
            full_test_counts[arm] += all(quota[lib] >= depth[lib] for lib in run.LIBS)
        full_test_counts['any_budget8_prefix_feasible'] += sum(depth.values()) <= 8
    report = {'audit_passed': True, 'group_isolation': {s: len(v) for s, v in groups.items()},
              'statistical_cards_replayed_from_train_fitted_coefficients': True,
              'all_model_reads_restricted_to_previews_and_advisory_statistics': True,
              'final_quotas_are_unmodified_llm_outputs': True, 'new_calls': len(calls),
              'summary': summary, 'statistical_full_test': statistical, 'paired_coverage': paired,
              'descriptive_statistical_allocation_full90_test': full_test_counts,
              'pilot_fixed_baseline_reaches_feasible_ceiling': max(summary['all_support_counts'][a] for a in ('fixed_1_7', 'fixed_2_6', 'fixed_4_4')) == summary['feasible_questions'],
              'interpretation_limits': [
                  'This is an internal grouped holdout within an already inventoried dataset, not a new independent benchmark.',
                  'Global probability-score improvements do not imply minority-state discrimination; inspect class recalls.',
                  'One outside8 test question cannot establish reliable detection of unrecoverable searches.',
                  'Official support IDs are evaluation proxies; alternate sufficient evidence is possible.',
                  'The LLM sample is support-label-stratified; its probability and allocation scores are diagnostic.',
                  'No LLM-without-statistics arm here; comparison with statistical allocation measures the whole hybrid decision, not isolated calibration causality.',
                  'If a fixed baseline reaches the feasible ceiling on the selected pilot, it cannot demonstrate allocation gains; it can still detect regressions and assess state judgments.',
                  'All arms use exactly8 records for a matched-budget comparison. Global stopping with unused budget is not implemented; source-level sufficiency is judged separately.',
                  'No answer accuracy has been measured.'],
              'cases': cases}
    save(out / 'interpretation-audit.json', report)
    save(out / 'audit-manifest.json', {'interpretation-audit.json': sha(out / 'interpretation-audit.json'), str(Path(__file__).resolve()): sha(__file__)})
    print(json.dumps({k: v for k, v in report.items() if k not in ('cases', 'statistical_full_test', 'summary')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
