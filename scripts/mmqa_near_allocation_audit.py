"""Local causal probes on frozen near-miss states; no production edits or LLM calls.

Counterfactual parameter changes are diagnostic, not fitted policies.
"""
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.conditioned_bound_prefix_plan import plan_static
from activeprobe.cheap_queue_metadata import title_key

OUT = ROOT / 'outputs/mmqa-near-allocation-audit-20261124'


def load(path):
    return json.loads(path.read_text())


def snapshot(plan):
    steps = plan['steps']
    zero = [s for s in steps if s['reason'] == 'zero_proxy_explore_one_not_sufficiency']
    return dict(action=plan['action'], reason=plan['reason'], quotas=plan['quotas'],
                steps=len(steps), reasons=dict(Counter(s['reason'] for s in steps)),
                zero_gain_allocated_records=sum(s['selected']['raw_cost'] for s in zero),
                positive_gain_allocated_records=sum(s['selected']['raw_cost'] for s in steps if s not in zero))


def main():
    OUT.mkdir(exist_ok=False)
    distance = load(ROOT / 'outputs/mmqa-filter-transfer-posthoc020-085-20261124/evidence-distance.json')
    selected = [q for q in distance['questions'] if q['index'] in (11, 13, 14, 15, 22, 31, 36)]
    cfg = load(ROOT / 'outputs/mmqa-locked-filter-transfer10-20261124/allocator-config.json')
    cfg['metadata_horizon'] = 36
    cases = []
    for q in selected:
        old = q['batch'] == 'calibration26'
        folder = ROOT / 'outputs' / ('mmqa-gpt-b30-h36-screened26-20261123' if old else 'mmqa-locked-filter-transfer10-20261124')
        filename = folder / ('initial' if old else 'valid-subset/allocations-b30') / (q['qid'] + '.json')
        a = load(filename)
        state, params, preview = a['state'], a['parameters'], a['preview']
        assert state['total_candidate_budget'] == 30
        plan = plan_static(state, params, preview, cfg)
        assert plan == a['plan'], q['index']
        cases.append(dict(question=q, snapshot_file=str(filename), snapshot=a, baseline=snapshot(plan)))
    variants = {}
    for alpha in (.2, .8):
        c = deepcopy(cfg)
        c['alpha'] = alpha
        variants[f'alpha_{alpha}'] = c
    for name, weights in [('rank_heavy', (.8, .1, .1)), ('scope_heavy', (.1, .8, .1)),
                          ('cross_heavy', (.1, .1, .8)), ('no_rank', (0, .5, .5))]:
        c = deepcopy(cfg)
        c['feature_weights'] = dict(zip(('rank_affinity', 'scope_match', 'cross_source_match'), weights))
        variants[name] = c
    for auxiliary in (.2, .8):
        c = deepcopy(cfg)
        c['affinity_values']['auxiliary'] = auxiliary
        variants[f'auxiliary_{auxiliary}'] = c
    probes = []
    for case in cases:
        a, q = case['snapshot'], case['question']
        for name, c in variants.items():
            probes.append(dict(index=q['index'], variant=name,
                result=snapshot(plan_static(a['state'], a['parameters'], a['preview'], c))))
        # Remove an artificial rank-30 cutoff without changing source order.
        expanded = deepcopy(a['preview'])
        for rows in expanded.values():
            for row in rows:
                if row['rank'] > 30:
                    row['need_affinities'] = {rid: 61/(60+row['rank']) for rid in row['need_affinities']}
        probes.append(dict(index=q['index'], variant='remove_rank30_cutoff',
            result=snapshot(plan_static(a['state'], a['parameters'], expanded, cfg))))
        if q['index'] == 36:
            for level in ('auxiliary', 'none'):
                p = deepcopy(a['parameters'])
                p['hypotheses']['H1']['R2']['source_affinity']['text'] = level
                probes.append(dict(index=36, variant='tree_logo_text_affinity_' + level,
                    result=snapshot(plan_static(a['state'], p, a['preview'], cfg))))
            # Explicit diagnostic of a missed native title/table alias.
            # Exact prefix + club suffix only; no gold rank or title lookup.
            table = load(folder / 'common-tables.json')[q['qid']]
            keys = {title_key(c) for row in table['rows'] for c in row if isinstance(c, str)}
            patched = deepcopy(a['preview'])
            changes = []
            for source, rows in patched.items():
                for row in rows:
                    key = title_key(row['title'])
                    variants_key = [key[:-len(suffix)] for suffix in (' f c', ' a f c') if key.endswith(suffix)]
                    if row['table_match_count'] == 0 and any(k in keys for k in variants_key):
                        row['table_match_count'] = 1
                        changes.append(dict(source=source, rank=row['rank'], title=row['title']))
            probes.append(dict(index=36, variant='club_suffix_scope_cue', changed_cues=changes,
                result=snapshot(plan_static(a['state'], a['parameters'], patched, cfg))))
    payload = dict(new_llm_calls=0, frozen_inputs_reproduced=True, production_files_changed=False,
                   scope='Near support gaps only. Frozen initial allocation, not fresh dynamic feedback. Post-hoc diagnostic probes, not recommended fitted coefficients.',
                   baseline_config=cfg, cases=cases, probes=probes)
    (OUT / 'audit.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    for case in cases:
        index = case['question']['index']
        print('QUESTION', index, 'BASE', json.dumps(case['baseline']))
        for probe in probes:
            if probe['index'] == index:
                print(probe['variant'], probe['result']['quotas'], probe['result']['zero_gain_allocated_records'])
                if 'changed_cues' in probe:
                    print(probe['changed_cues'])


if __name__ == '__main__':
    main()
