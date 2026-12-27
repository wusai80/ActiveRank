"""Offline B30 comparison: total selected records / total controller tokens."""
from pathlib import Path
import json
import hashlib
import sys
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-records-per-token-20261129'
METHODS = [
 ('equal_fixed_prefix', 'Equal quotas', 'initial'),
 ('best_global_fixed_prefix', 'Calibrated fixed quotas', 'initial'),
 ('llm_initial_fixed_prefix', 'Initial-LLM fixed', 'initial'),
 ('static_jump', '+ Cheap jumping', 'initial'),
 ('candidate_only', '+ Candidate feedback', 'feedback'),
 ('candidate_stop', '+ Stopping', 'feedback'),
 ('joint_dynamic', 'EASE (full)', 'feedback'),
 ('gme_fixed_top30', 'GME Top-30 (filtered)', 'initial'),
 ('gme_adaptive_k', 'Adaptive-k + GME (filtered)', 'initial'),
 ('gme_raw_fixed_top30', 'GME Top-30 (raw)', 'none'),
 ('gme_raw_adaptive_k', 'Adaptive-k + GME (raw)', 'none'),
]
def main():
    source = ROOT / 'outputs/mmqa-validation100-run-20261127/summary.json'
    cost_source = ROOT / 'outputs/mmqa-selected-records-tokens-20261129/per-question.json'
    summary = json.loads(source.read_text())
    costs = json.loads(cost_source.read_text())
    totals = {stage: sum(x['controller_tokens'] for x in costs if x['method'] == method)
              for stage, method in [('initial', 'llm_initial_fixed_prefix'), ('feedback', 'joint_dynamic')]}
    totals['none'] = 0
    rows = []
    for method, label, stage in METHODS:
        count = summary['stats'][method]['selected_total']
        tokens = totals[stage]
        rows.append(dict(method=method, label=label, selected_records=count,
                         controller_tokens=tokens, cost_stage=stage,
                         records_per_1k_tokens=1000*count/tokens if tokens else None))
    result = dict(questions=100, budget=30, metric='1000 * sum(selected records) / sum(controller input + output tokens)',
                  rows=rows, new_llm_calls=0,
                  notes=['Final-context selected records, not controller observations.',
                         'Filtered controls and cheap jumping inherit shared initial planning costs.',
                         'Feedback variants inherit the same joint feedback cost.',
                         'Raw-pool baselines have zero controller tokens: ratios are undefined, not zero.',
                         'Reader and encoder costs are excluded. Cached input and reasoning output are included subsets.'],
                  source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,cost_source]})
    OUT.mkdir(exist_ok=True)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    sys.path.insert(0,str(ROOT/'paper/sigir'))
    from render_records_per_token import render
    render(result,OUT)
    print(json.dumps(rows,indent=2))
if __name__ == '__main__': main()
