"""Post-lock descriptive audit; never changes model outputs or primary scores."""
from collections import Counter
from math import comb
from pathlib import Path
import json
import mmqa_grok_paired35_b12 as run


def main():
    out = run.OUT
    assert (out / 'inference-lock.json').exists()
    for name, digest in run.load(out / 'inference-lock.json').items():
        assert run.sha(out / name) == digest, name
    rows = run.load(out / 'evaluation/results.json')
    by = {(r['qid'], r['arm']): r for r in rows}
    protocol = run.load(out / 'protocol.json')
    questions = protocol['questions']
    pairs = run.load(out / 'paired-comparisons.json')
    diagnostics = []
    arms = ['uniform', 'preset_4_8', 'KK_bound', 'KG_bound', 'GG_bound']
    for q in questions:
        records = {arm: by[q['qid'], arm] for arm in arms}
        diagnostics.append({
            **q,
            'support_depths': records['uniform']['support_depths'],
            'annotation_feasible': records['uniform']['annotation_feasible'],
            'arms': {a: {k: r[k] for k in ('quotas', 'covered', 'support_recall')}
                     for a, r in records.items()},
        })
    head_changes = {}
    traces = {}
    for phase in ('KG', 'GG'):
        head_changes[phase] = {}
        for left, right in [('default', 'parameters'), ('parameters', 'bound')]:
            ids = [q['qid'] for q in questions
                   if by[q['qid'], phase + '_' + left]['quotas'] is not None
                   and by[q['qid'], phase + '_' + right]['quotas'] is not None]
            changed = [qid for qid in ids if
                       by[qid, phase + '_' + left]['quotas'] != by[qid, phase + '_' + right]['quotas']]
            outcome_changes = [qid for qid in ids if
                               by[qid, phase + '_' + left]['covered'] != by[qid, phase + '_' + right]['covered']]
            head_changes[phase][left + '_to_' + right] = {
                'n': len(ids), 'quota_changes': changed, 'coverage_changes': outcome_changes}
        phase_traces = []
        for f in sorted((out / 'allocations' / phase).glob('*.json')):
            allocation = run.load(f)
            plan = allocation['plans']['bound']['plan']
            steps = plan['steps']
            phase_traces.append({
                'qid': allocation['qid'], 'action': plan['action'], 'reason': plan['reason'],
                'quotas': plan.get('quotas'),
                'step_reasons': dict(Counter(s['reason'] for s in steps)),
                'zero_proxy_raw_records': sum(s['selected']['raw_cost'] for s in steps
                                              if s['reason'] == 'zero_proxy_explore_one_not_sufficiency'),
            })
        traces[phase] = phase_traces
    usage = {}
    for phase in ('N', 'KG', 'GG'):
        receipts = [run.load(out / 'calls' / run.load(f)['job'] / 'validated.json')
                    for f in (out / 'job-index').glob('*.json') if run.load(f)['phase'] == phase]
        counters = Counter()
        for receipt in receipts:
            counters.update({k: v for k, v in receipt.get('usage', {}).items()
                             if isinstance(v, (int, float))})
        usage[phase] = {'calls': len(receipts), 'reported_usage_fields': dict(counters),
                        'raw_image_reads': sum(r['opened_images'] for r in receipts)}
    failures = []
    for f in sorted((out / 'failures').glob('*.json')):
        failure = run.load(f)
        packet = run.load(out / 'inputs' / f.name)
        response = run.load(out / 'calls' / failure['job'] / 'validated.json')['response']
        failures.append({**failure, 'question': packet['question'],
                         'nonliteral_spans': [r.get('question_span') for r in response.get('requirements', [])
                                              if r.get('question_span', '') not in packet['question']]})
    paired_counts = {}
    for name, pair in pairs.items():
        paired_counts[name] = {}
        for scope, result in pair.items():
            right_count = result['wins_right']
            left_count = result['losses_right']
            discordant = right_count + left_count
            # Descriptive only: exploratory, selected budget, multiple comparisons.
            pvalue = (min(1.0, 2 * sum(comb(discordant, k) for k in range(min(left_count, right_count) + 1))
                          / (2 ** discordant)) if discordant else 1.0)
            left, right = name.split('_to_')
            common = [q['qid'] for q in questions if scope == 'all_assigned' or
                      (by[q['qid'], left]['quotas'] is not None and by[q['qid'], right]['quotas'] is not None)]
            paired_counts[name][scope] = {**result,
                'covered_left': sum(by[qid, left]['covered'] is True for qid in common),
                'covered_right': sum(by[qid, right]['covered'] is True for qid in common),
                'descriptive_exact_discordance_p_two_sided': pvalue}
    run.write(out / 'post-lock-diagnostics.json', {
        'cases': diagnostics, 'head_changes': head_changes, 'bound_traces': traces,
        'paired_counts': paired_counts, 'failure_details': failures,
        'cost': {'by_phase': usage,
                 'note': 'Provider-reported fields only. Cache/reasoning fields may overlap input/output accounting; do not add all fields or infer billing. Kimi App actual usage unavailable.'},
        'scope': 'Post-lock diagnostics; no output repairs, label-based reruns, semantic relabeling or primary score changes.'})
    print(json.dumps({'head_changes': head_changes, 'paired_counts': paired_counts,
                      'cost': usage, 'failure_details': failures}, ensure_ascii=False))


if __name__ == '__main__':
    main()
