"""Attribute observed inference usage without inventing dollar prices or rerun costs."""
import json
from collections import Counter

from scripts.isolated_reader_state import ROOT, read, dump


def total(names):
    tokens = Counter(); seconds = 0; unknown_usage = []
    for name in sorted(set(names)):
        record = read(ROOT / 'calls' / name / 'record.json')
        seconds += record['elapsed_seconds']
        usage = record.get('usage')
        if usage is None:
            unknown_usage.append(name)
        for key, value in (usage or {}).items():
            if isinstance(value, int): tokens[key] += value
    return {'observed_call_references': len(set(names)), 'tokens': dict(tokens),
            'sum_call_seconds_not_wall_time': round(seconds, 3), 'missing_usage_calls': unknown_usage}


def main():
    mapping = read(ROOT / 'final-arm-map.json')
    attribution = {}
    initials = [p.name for p in (ROOT / 'calls').glob('initial-T*')]
    for arm in ['review_only', 'ordinary_next', 'evidence_aware', 'state_aware']:
        names = list(initials)
        for sid, arms in mapping.items():
            slot = arms.get(arm, {})
            if 'job' in slot: names.append(slot['job'])
            if arm in ['evidence_aware', 'state_aware']:
                role = 'evidence' if arm == 'evidence_aware' else 'state'
                name = 'select-' + sid + '-' + role
                if (ROOT / 'calls' / name / 'record.json').exists(): names.append(name)
        attribution[arm] = total(names)
    physical = total([p.name for p in (ROOT / 'calls').iterdir() if p.is_dir()])
    record = {'physical_benchmark_execution': physical, 'per_method_observed_call_attribution': attribution,
              'warning': 'Methods reference shared initial and sometimes final calls. Do not sum method totals as actual billed usage. Reused outputs are not independently measured reruns; cache and latency on a rerun may differ.',
              'token_accounting': 'reasoning_output_tokens is separately reported usage metadata, not added to output_tokens. No price conversion applied.',
              'common_initial': 'Each method includes all ten initial reports and self-reported needs as common workflow cost.',
              'judge_cost': {'model': 'Kimi K3 进阶', 'input_tokens': None, 'output_tokens': None, 'cost_usd': None},
              'dollar_cost': None, 'equal_total_cost_test': False, 'preflight_excluded_from_benchmark_totals': True}
    dump(ROOT / 'cost-attribution.json', record)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
