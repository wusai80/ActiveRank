"""Independent frozen-snapshot probes. No model calls or counterfactual QA."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.conditioned_prefix_budget import choose_prefix
from activeprobe.mmqa_conditioned_adapter import archived_state, archived_preview, fixed_parameters

OUT = ROOT/'outputs/mmqa-conditioned-budget-prototype-v2'
RUNS = [ROOT/'outputs/mmqa-metadata-expansion14-20261119',
        ROOT/'outputs/mmqa-metadata-routing-pilot-20261119']
ACTIVE = ROOT/'outputs/mmqa-active-fusion-20261119'
CONFIG = ROOT/'configs/mmqa-conditioned-budget-prototype-v2.json'


def load(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    assert not OUT.exists(), 'Use an explicit new output for any revised probe'
    for run, manifest in [(r, 'final-delivery-manifest.json') for r in RUNS]+[(ACTIVE, 'delivery-manifest.json')]:
        for name, digest in load(run/manifest).items():
            assert sha(run/name) == digest, (run, name)
    files = [CONFIG, Path(__file__), ROOT/'activeprobe/conditioned_prefix_budget.py',
             ROOT/'activeprobe/mmqa_conditioned_adapter.py', ROOT/'tests/test_conditioned_prefix_budget.py',
             ACTIVE/'rankings.json', ACTIVE/'affinity-traces-no-labels.json',
             ROOT/'configs/mmqa-llm-conditioned-budget-v2.design.json']
    files.extend(r/'final-delivery-manifest.json' for r in RUNS)
    protocol = {'frozen_unix': time.time(), 'new_model_calls': 0,
        'parameters': 'Explicit equal-weight untrained head and generic fixed adapter from archived needs. No newly LLM-generated source parameters.',
        'population': 'All accepted selector snapshots from expansion14 and prior2, kept as separate cohorts.',
        'independence': 'Every snapshot uses its own OLD observed prefix and OLD semantic report. Decisions are NOT chained into a new rollout.',
        'not_evaluated': ['QA performance of new allocations', 'causal benefit of new LLM parameters',
                          'generalization', 'trained calibration', 'runtime speed or billed token savings'],
        'label_policy': 'No gold answers, support labels, prior QA scores or downstream reader answers are loaded by the probe.',
        'files_sha256': {str(f.relative_to(ROOT)): sha(f) for f in files}}
    save(OUT/'protocol.json', protocol)
    config = load(CONFIG); rankings = load(ACTIVE/'rankings.json'); affinities = load(ACTIVE/'affinity-traces-no-labels.json')
    rows = []; frozen_inputs = {}
    for run in RUNS:
        for step_path in sorted((run/'steps').glob('*/*.json')):
            step = load(step_path); qid = step_path.parent.name
            payload_path = run/'inputs'/(step['job_id']+'.json'); payload = load(payload_path)
            for f in (step_path, payload_path): frozen_inputs[str(f.relative_to(ROOT))] = sha(f)
            state = archived_state(payload, step['response'])
            params = fixed_parameters(state)
            preview = archived_preview(payload, rankings[qid], affinities[qid])
            before = json.dumps([state, params, preview, config], sort_keys=True)
            decision = choose_prefix(state, params, preview, config)
            assert before == json.dumps([state, params, preview, config], sort_keys=True), 'Mutated snapshot'
            if decision['action'] == 'extend':
                selected = decision['selected']
                assert selected['raw_cost'] == selected['end_rank']-state['observed_prefix_depths'][selected['source']]
                assert sum(decision['planned_prefix_depths'].values()) <= state['total_candidate_budget']
                assert all(n <= 3 for n in Counter(a['source'] for a in decision['candidates']).values())
            rows.append({'cohort': 'expansion14' if run == RUNS[0] else 'prior2',
                         'qid': qid, 'snapshot_step': int(step_path.stem), 'archived_job_id': step['job_id'],
                         'old_controller': step['controller'], 'decision': decision})
    assert len(rows) == 55 and len({r['qid'] for r in rows}) == 16
    summary = {}
    for cohort in ('expansion14', 'prior2'):
        rs = [r for r in rows if r['cohort'] == cohort]
        extended = [r for r in rs if r['decision']['action'] == 'extend']
        summary[cohort] = {
            'questions': len({r['qid'] for r in rs}), 'independent_snapshots': len(rs),
            'action_counts': dict(Counter(r['decision']['action'] for r in rs)),
            'multi_record_actions': sum(r['decision']['committed_raw_cost'] > 1 for r in extended),
            'different_next_source_from_archived_controller': sum(
                r['old_controller'].get('source') != r['decision']['selected']['source']
                for r in extended if r['old_controller']['action'] == 'read_one'),
            'zero_proxy_explorations': sum(r['decision']['reason'] == 'uncalibrated_zero_proxy_explore_one' for r in rs),
            'qa_measured': False}
    findings = []
    for qid, turn in [('3ff4156642ad08a76fd1c7e83fc702f7', 1), ('ab244647b971a6d46b9b7a53de5b12e5', 4)]:
        row = next(r for r in rows if r['qid'] == qid and r['snapshot_step'] == turn)
        findings.append({'qid': qid, 'snapshot_step': turn, 'old_source': row['old_controller'].get('source'),
                         'new_action': row['decision']['action'],
                         'planned_prefix_depths': row['decision'].get('planned_prefix_depths'),
                         'counterfactual_qa_known': False})
    for name, digest in {**protocol['files_sha256'], **frozen_inputs}.items():
        assert sha(ROOT/name) == digest, name
    save(OUT/'snapshot-inputs.json', frozen_inputs)
    save(OUT/'decisions.json', rows)
    save(OUT/'summary.json', {'cohorts': summary, 'named_development_snapshots': findings,
        'new_model_calls': 0, 'newly_llm_generated_parameters': False,
        'all_input_snapshots_unchanged': True, 'qa_improvement_claim': False,
        'next_requirement': 'Calibrate the gain head and validate a fresh LLM parameter contract before any matched online QA comparison.'})
    save(OUT/'delivery-manifest.json', {str(f.relative_to(OUT)): sha(f) for f in sorted(OUT.rglob('*')) if f.is_file()})
    print(json.dumps(load(OUT/'summary.json'), ensure_ascii=False))


if __name__ == '__main__': main()
