"""Independent post-evaluation checks; never runs inference or changes selections."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-validation100-run-20261127'
load = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    # The evaluator must already have sealed and scored all100 questions.
    finalizer = load(OUT / 'evaluation-finalizer-status.json')
    assert finalizer['stage'] == 'evaluated_awaiting_report'
    completion = load(OUT / 'completion-audit.json')
    assert completion['all_methods_sealed_before_official_labels']
    assert completion['selection_lock_sha256'] == sha(OUT / 'all-selection-lock.json')
    proto = load(OUT / 'protocol.json')
    summary = load(OUT / 'summary.json')
    rows = load(OUT / 'results100.json')
    byid = {r['qid']: r for r in rows}
    expected = {q['qid'] for q in proto['questions']}
    assert len(rows) == len(byid) == len(expected) == 100
    assert set(byid) == expected
    for name, digest in load(OUT / 'all-selection-lock.json').items():
        assert sha(OUT / 'all-selections' / name) == digest
    for name, digest in load(OUT / 'ours-selection-lock.json').items():
        assert sha(OUT / name) == digest
    frozen = load(ROOT / 'outputs/mmqa-eight-gain-mechanisms-20261126/frozen-method-manifest.json')
    for name, digest in frozen['hashes'].items():
        assert sha(ROOT / name) == digest
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        gold = {q['qid']: q['supporting_context'] for line in f
                if (q := json.loads(line))['qid'] in expected}
    checked = 0
    for qid, row in byid.items():
        sel = load(OUT / 'all-selections' / f'{qid}.json')
        truth = {(r['doc_part'], r['doc_id']) for r in gold[qid]
                 if r['doc_part'] in ('text', 'image')}
        assert truth
        for method, plan in sel['methods'].items():
            actual = {(source, docid) for source, docs in plan['selected_doc_ids'].items() for docid in docs}
            covered = not (truth - actual)
            assert covered == row['outcomes'][method]
            assert abs(len(truth & actual) / len(truth) - row['details'][method]['recall']) < 1e-12
            ids = [i for source in ('text', 'image') for i in plan['details'][source]['read_ids']]
            assert len(ids) == len(set(ids)) == sum(plan['paid_counts'].values()) <= 30
            checked += 1
    for method, total in summary['coverage'].items():
        assert total == sum(r['outcomes'][method] for r in rows)
    usage = Counter(); receipts = list((OUT / 'calls').glob('*/validated.json'))
    valid_by_stage = Counter(); hashes = 0
    for path in receipts:
        receipt = load(path); request = load(path.parent / 'request.json')
        assert receipt['trace_sha256'] == sha(path.parent / 'stdout.jsonl')
        assert request['model'] == proto['model'] and request['effort'] == proto['effort']
        assert receipt['tools_used'] == 0
        usage.update(receipt['usage'])
        valid_by_stage['feedback' if path.parent.name.startswith('A') else 'initial'] += 1
        hashes += 1
    assert dict(usage) == summary['usage']
    failed = []
    for path in (OUT / 'calls').glob('*/failed.json'):
        assert not (path.parent / 'validated.json').exists()
        events = [json.loads(line) for line in (path.parent / 'stdout.jsonl').read_text().splitlines() if line.strip()]
        assert any(e['type'] == 'turn.failed' for e in events)
        assert not any(e['type'] == 'turn.completed' or
                       (e['type'].startswith('item.') and e['item']['type'] in ('agent_message', 'reasoning')) for e in events)
        failed.append(path.parent.name)
    attempts = len(list((OUT / 'calls').glob('*/started.json')))
    assert attempts == summary['attempts'] == len(receipts) + len(failed) <= 300
    assert len(receipts) == summary['valid_model_calls']
    requests = [load(p) for p in (OUT / 'calls').glob('*/request.json')]
    report = dict(status='pass', all100_retained=True, independent_coverage_and_recall_checks=checked,
                  selection_budget_checks=checked, frozen_method_hash_checks=len(frozen['hashes']),
                  validated_trace_hash_checks=hashes, valid_calls_by_stage=dict(valid_by_stage),
                  valid_model_returns=len(receipts), total_attempts=attempts,
                  failed_no_received_output_attempts=failed,
                  image_attachments_all_attempts=sum(len(r['attachment_order']) for r in requests),
                  image_attachments_valid_returns=summary['native_image_repeat_exposures'],
                  failed_request_server_usage='Unknown; excluded from token totals, included in attempted-call and attachment ledgers.',
                  token_usage=dict(usage), algorithm_changed=False, answer_accuracy_measured=False,
                  audit_code_sha256=sha(Path(__file__)))
    with (OUT / 'independent-audit.json').open('x') as f:
        json.dump(report, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
