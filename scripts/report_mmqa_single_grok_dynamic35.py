"""Post-lock coverage/trajectory/cost diagnostics, no semantic score repairs."""
from collections import Counter
import json
import mmqa_single_grok_dynamic35 as run


def main():
    out = run.OUT
    for name, digest in run.load(out / 'inference-lock.json').items():
        assert run.sha(out / name) == digest, name
    p = run.load(out / 'protocol.json')
    rows = run.load(out / 'evaluation/results.json')
    by = {(r['qid'], r['arm']): r for r in rows}
    cases = []; initial_usage = Counter(); new_usage = Counter(); new_images = 0
    for q in p['questions']:
        qid = q['qid']; terminal = run.load(out / 'terminal' / (qid + '.json'))
        initial = run.initial(q)
        static = by[qid, 'single_llm_static']; dynamic = by[qid, 'single_llm_dynamic']
        depths = static['support_depths']
        previous_quota = static['quotas']
        trajectory = []
        for turn in range(1, 4):
            f = out / 'updates' / f"D{q['index']:02d}R{turn}.json"
            if not f.exists(): break
            u = run.load(f); a = u['allocation']; plan = a['plan']; seen = a['state']['observed_prefix_depths']
            observed_statuses = Counter(c['status'] for h in a['state']['hypotheses'] for c in h['conditions'])
            remaining = {s: max(0, depths[s]-seen[s]) for s in seen}
            trajectory.append({
                'turn': turn, 'new_records': u['commit']['records'], 'observed_depths': seen,
                'new_proposal': plan.get('quotas'), 'previous_proposal': previous_quota,
                'proposal_changed': plan.get('quotas') != previous_quota,
                'action': plan['action'], 'reason': plan['reason'],
                'observed_condition_statuses': dict(observed_statuses),
                'annotated_remaining_depths_audit_only': remaining,
                'annotation_still_reachable_after_committed_reads_audit_only': sum(seen.values())+sum(remaining.values()) <= 12,
                'forecast_step_reasons': dict(Counter(s['reason'] for s in plan.get('steps', []))),
            })
            previous_quota = plan.get('quotas')
        cases.append({**q, 'static': static, 'dynamic': dynamic, 'terminal': terminal,
                      'trajectory': trajectory,
                      'final_quota_changed': initial is not None and terminal['quotas'] != static['quotas']})
        for phase in ('N', 'GG'):
            f = run.SOURCE / 'calls' / f"G{q['index']:02d}{phase}" / 'validated.json'
            if f.exists(): initial_usage.update(run.load(f).get('usage') or {})
    receipts = list((out / 'calls').glob('*/validated.json'))
    for f in receipts:
        r = run.load(f); new_usage.update(r.get('usage') or {}); new_images += r['opened_images']
    common = [c for c in cases if c['static']['quotas'] is not None and c['dynamic']['quotas'] is not None]
    saved = [c for c in common if c['static']['covered'] is True and c['dynamic']['covered'] is True
             and sum(c['dynamic']['quotas'].values()) < sum(c['static']['quotas'].values())]
    early = [c for c in common if c['terminal']['reason'] != 'budget_exhausted_selected_final_batch'
             and c['terminal']['updates'] > 0]
    win_indices = [c['index'] for c in cases if c['dynamic']['covered'] is True and c['static']['covered'] is not True]
    loss_indices = [c['index'] for c in cases if c['static']['covered'] is True and c['dynamic']['covered'] is not True]
    diagnosis = {
        'cases': cases,
        'aggregate': {
            'all_assigned': len(cases), 'common_completed': len(common),
            'coverage_win_indices': win_indices, 'coverage_loss_indices': loss_indices,
            'quota_changed_indices_common': [c['index'] for c in common if c['final_quota_changed']],
            'new_early_stop_indices': [c['index'] for c in early],
            'new_early_stops_with_annotated_coverage': [c['index'] for c in early if c['dynamic']['covered'] is True],
            'covered_in_both_and_fewer_selected_indices': [c['index'] for c in saved],
            'selected_records_saved_on_these_cases': sum(sum(c['static']['quotas'].values())-sum(c['dynamic']['quotas'].values()) for c in saved),
            'common_static_selected_records': sum(sum(c['static']['quotas'].values()) for c in common),
            'common_dynamic_selected_records': sum(sum(c['dynamic']['quotas'].values()) for c in common),
        },
        'cost': {
            'shared_initial_model_calls_attributed_to_each_arm': 67,
            'new_dynamic_calls': len(receipts), 'new_dynamic_image_exposures': new_images,
            'initial_usage_fields': dict(initial_usage), 'additional_dynamic_usage_fields': dict(new_usage),
            'note': 'Provider fields may overlap; do not add cache/reasoning to input/output or infer billing. Final selected batch at cap is materialized, with no QA reader or extra update call. Fewer selected records do not imply fewer total model tokens.'},
        'interpretation_limits': ['Exposed35, previously chosen B12; diagnostic only.',
                                  'One stochastic run and no same-old-evidence reconsideration control; a gain is policy-level, not isolated proof of the causal value of new information.',
                                  'Annotated coverage is not answer accuracy; alternative evidence may exist.',
                                  'Need descriptions are shared/frozen, so this does not test revising initially missing needs.'],
    }
    run.write(out / 'trajectory-diagnostics.json', diagnosis)
    print(json.dumps({'aggregate': diagnosis['aggregate'], 'cost': diagnosis['cost']}, ensure_ascii=False))


if __name__ == '__main__': main()
