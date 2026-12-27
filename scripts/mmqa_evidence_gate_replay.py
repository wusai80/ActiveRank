"""Replay an evidence gate only along observed trajectories, then freeze/finish.

No model calls. No old feedback is reused after a different decision. Lock all
selection predictions before reading labels; this remains a post-hoc study.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.evidence_gated_budget import gate_update
from activeprobe.observed_budget_loop import commit_batch
from activeprobe.budget_failure_recovery import validate_final_prefix
from mmqa_gpt_interim26_audit import score

OUT = ROOT / 'outputs/mmqa-evidence-gate-replay26-20261123'
BASES = {model: ROOT / ('outputs/mmqa-single-' + model + '-scale36-2026112' + ('3' if model == 'gpt' else '2'))
         for model in ('gpt', 'grok')}
INPUTS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return json.loads(path.read_text())


def write(name, obj):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def replay(base, q, config):
    original = read(base / 'terminal/dynamic' / (q['qid'] + '.json'))
    first = base / 'initial' / (q['qid'] + '.json')
    if not first.exists():
        assert original['fallback']
        return dict(quotas=original['quotas'], feedback_calls=0,
                    reason='unchanged_initial_fallback', audits=[], stopped_at_gate=False)
    allocation = read(first)
    audits = []
    for turn in range(1, 5):
        committed = commit_batch(allocation['state'], allocation['plan'], 2)
        if committed['action'] == 'stop' or not committed['requires_model_update']:
            assert committed['after'] == original['quotas']
            return dict(quotas=committed['after'], feedback_calls=turn - 1,
                        reason='same_original_trajectory', audits=audits, stopped_at_gate=False)
        assert turn <= 3
        job = f"S{q['index']:02d}D{turn}"
        path = base / 'updates' / (job + '.json')
        if not path.exists():
            assert original['fallback'] and original['feedback_calls'] == turn
            assert original['committed_before_final_selection'] == committed['after']
            quotas = validate_final_prefix(original['quotas'], committed['after'],
                                           allocation['state']['total_candidate_budget'], allocation['state']['queue_lengths'])
            return dict(quotas=quotas, feedback_calls=turn,
                        reason='unchanged_feedback_fallback', audits=audits, stopped_at_gate=False)
        saved = read(path)
        assert saved['commit'] == committed, 'Would reuse feedback from a different input prefix'
        result = gate_update(allocation, saved['allocation'], committed, config)
        audits.append(dict(job=job, decision=result['decision'], **result['audit']))
        if result['finish_without_more_feedback']:
            retained = result['allocation']
            final = commit_batch(retained['state'], retained['plan'], retained['state']['total_candidate_budget'])
            assert final['after'] == retained['plan']['quotas']
            return dict(quotas=final['after'], feedback_calls=turn,
                        reason='gate_retains_previous_plan_and_finishes', audits=audits,
                        stopped_at_gate=True, no_later_feedback_reused=True)
        allocation = result['allocation']
    raise AssertionError('Replay failed to terminate')


def main():
    OUT.mkdir(exist_ok=False)
    membership = read(ROOT / 'outputs/mmqa-gpt-interim26-20261123/pre-scoring-lock.json')['qids']
    questions = [q for q in read(BASES['gpt'] / 'protocol.json')['questions'] if q['qid'] in membership]
    assert len(questions) == 26
    config = read(BASES['gpt'] / 'allocator-config.json')
    assert config == read(BASES['grok'] / 'allocator-config.json')
    assert sha(BASES['gpt'] / 'rankings.json') == sha(BASES['grok'] / 'rankings.json')
    for path in [Path(__file__), ROOT / 'activeprobe/evidence_gated_budget.py',
                 ROOT / 'tests/test_evidence_gated_budget.py', ROOT / 'configs/mmqa-evidence-gated-v1.json']:
        INPUTS[str(path.relative_to(ROOT))] = sha(path)
    write('protocol.json', dict(qids=membership, n=26, models=['gpt', 'grok'], budget=12,
          method='Evidence-gated update; first rejected update executes prior valid plan and terminates feedback.',
          design='Post-hoc same-trajectory replay. Previously viewed outcomes informed the design; not held-out evaluation.',
          labels_used_by_gate=False, new_model_calls=0,
          counterfactual_boundary='No saved LLM output after the first gated decision is reused. The preserved prefix is selected without a further reader.'))
    predictions = []
    for model, base in BASES.items():
        for q in questions:
            result = replay(base, q, config)
            write(f"decisions/{model}/{q['qid']}.json", result)
            predictions.append(dict(model=model, **q, **{k: v for k, v in result.items() if k != 'audits'}))
    write('predictions.json', predictions)
    write('selection-lock.json', dict(input_hashes=INPUTS,
          predictions_sha256=sha(OUT / 'predictions.json'), all_selections_finished_before_labels=True))

    # Evaluation starts here. This data is never passed to the gate.
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in membership}
    ranks = read(BASES['gpt'] / 'rankings.json')
    prior_rows = json.loads((ROOT / 'outputs/mmqa-gpt-interim26-20261123/results.json').read_text())
    baseline = {(r['model'], r['arm'], r['qid']): r for r in prior_rows}
    rows = [dict(r, **score(labels[r['qid']], ranks[r['qid']], r['quotas'])) for r in predictions]
    summary = {}
    for model in BASES:
        part = [r for r in rows if r['model'] == model]
        decisions = [json.loads((OUT / 'decisions' / model / (r['qid'] + '.json')).read_text()) for r in part]
        audit = [a for d in decisions for a in d['audits']]
        pairs = {}
        for arm in ('static', 'dynamic'):
            pairs[arm] = dict(wins=[r['qid'] for r in part if r['covered'] and not baseline[model, arm, r['qid']]['covered']],
                              losses=[r['qid'] for r in part if not r['covered'] and baseline[model, arm, r['qid']]['covered']],
                              quota_changes=sum(r['quotas'] != baseline[model, arm, r['qid']]['quotas'] for r in part))
        summary[model] = dict(n=len(part), covered=sum(r['covered'] for r in part),
            feasible=sum(r['annotation_feasible'] for r in part),
            selected_raw_records=sum(sum(r['quotas'].values()) for r in part),
            counterfactual_feedback_calls=sum(r['feedback_calls'] for r in part),
            gate_finished_queries=sum(r['stopped_at_gate'] for r in part),
            audited_feedback_decisions=len(audit),
            accepted_changed_quotas=sum(a['decision'] == 'accept' and a['previous_quotas'] != a['proposed_quotas'] for a in audit),
            rejection_reasons=dict(Counter(reason for a in audit for reason in a['reasons'])),
            paired=pairs)
    write('evaluation/results.json', rows)
    write('evaluation/summary.json', summary)
    assert all(sha(ROOT / name) == digest for name, digest in INPUTS.items())
    write('audit.json', dict(source_inputs_unchanged=True, predictions_locked_before_scoring=True,
          further_model_outputs_reused_after_gate_divergence=0, new_model_calls=0,
          semantic_truth_verified=False, predicted_feedback_counts_are_not_new_executed_calls=True))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
